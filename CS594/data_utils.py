from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch
import transformers
import os
from collections import defaultdict
from tqdm import tqdm
from dataclasses import dataclass
from typing import Any, List
import random
from PIL import Image
from pathlib import Path
import yaml
from pathlib import Path
from .image_preprocessing import *
from .encode_utils import *
from .nlp_utils import *
from .utils import *
from GIFT import *
from .generation_utils import *

orig_sample = transformers.generation.utils.GenerationMixin._sample
orig_prepare_inputs_for_generation = transformers.generation.utils.GenerationMixin.prepare_inputs_for_generation

def replace_orig_sample():
    transformers.generation.utils.GenerationMixin._sample = orig_sample
    transformers.generation.utils.GenerationMixin.prepare_inputs_for_generation = orig_prepare_inputs_for_generation

def replace_gift_gen_sample():
    transformers.generation.utils.GenerationMixin._sample = orig_sample
    transformers.generation.utils.GenerationMixin.prepare_inputs_for_generation = orig_prepare_inputs_for_generation
    transformers.generation.utils.GenerationMixin._validate_model_kwargs = riab_validate_model_kwargs

class PopeDataset(Dataset):

    def __init__(self, data, images_dir, processor, device='cuda:0', pad_image=True):
        self.data = data
        self.images_dir = images_dir
        self.transform = transforms.ToTensor()
        self.processor = processor
        self.device = device
        self.pad_image = pad_image # we use padding for LLaVA

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        pope_data = self.data[idx]
        if isinstance(pope_data['image'], str):
            image_filename = os.path.join(self.images_dir, pope_data['image'])
            image = load_image(image_filename)
        elif isinstance(pope_data['image'], Image.Image):
            pass

        
        if self.pad_image:
            padded_image, _, _ = expand2square_with_black_tokens_and_bbox(image)
        else:
            padded_image = image

        question = pope_data['text'] if 'text' in pope_data else pope_data['question']
        prompt = f"USER: <image>\n{question} Please answer this question with yes or no. ASSISTANT:"
        inputs = vlm_encode_w_idxs(image=padded_image, 
                                    processor=self.processor,
                                    prompt=prompt)

        output_data = {}
        output_data.update({'encoded_data': inputs})
        output_data.update({'pixel_values': torch.from_numpy(self.processor.image_processor(padded_image)['pixel_values'][0])})

        if 'object_token_indices_bbox' in pope_data.keys():
            output_data.update({'bbox_tokens': pope_data['object_token_indices_bbox']})

        if 'object_token_indices_segmentation' in pope_data.keys():
            output_data.update({'segment_tokens': pope_data['object_token_indices_segmentation']})

        if 'bbox' in pope_data.keys():
            output_data.update({'bbox': pope_data['bbox']})

        output_data.update({'image': image})
        output_data.update({'question': question})
        output_data.update({'label': pope_data['label']})

        return output_data
    


def get_pope_data(dataset, data_idx, categories, annots, processor, model_name, model):

    id_2_cat = {c['id']: c['name'] for c in categories}
    cat_2_id = {c['name']: c['id'] for c in categories}

    data = dataset[data_idx]
    image_file = data['image']
    question = data['text']
    obj_name = extract_object(question)
    obj_id = cat_2_id[obj_name]
    
    image_id = extract_coco_id(image_file)
    data_annots = []
    
    found_flag = False
    for annot in annots['annotations']:
        if annot['image_id'] == image_id:
            data_annots.append(annot)
    
    image_full_filename = os.path.join('data/coco_images/val2014', image_file)
    image = load_image(image_full_filename)
    
    if data['label'] == 'yes': # object exists and there is a segmentation map
        obj_annot = None
        for data_annot in data_annots:
            if data_annot['category_id'] == obj_id:
                obj_annot = data_annot
        assert obj_annot is not None
    
        seg = obj_annot['segmentation']
        seg_tokens, _, _, padded_image = get_visual_tokens_from_coco(image, seg)
        seg_pixels, padded_image = get_seg_pixels_from_coco(image, seg)

    elif data['label'] == 'no': # object does not exist, use GIFT map to extract a map
        
        replace_gift_gen_sample()
        nlp = spacy.load("en_core_web_sm")  # the NLP pipeline
        if model_name == 'llava-1.5-7b':
            config_filename = 'GIFT/configs/llava_1_5_7b.yaml'
        if model_name == 'llava-1.5-13b':
            config_filename = 'GIFT/configs/llava_1_5_13b.yaml'

        prompt = f'{question} Please answer this question with yes or no.'
        padded_image, _, _ = expand2square_with_black_tokens_and_bbox(image)
        gift_inputs = prepare_inputs(prompt, padded_image, processor, 'cuda', model_name)
        configs = configs = load_yaml_config(config_filename)
        nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
        token_indices = get_token_indices(gift_inputs, model_name)
        
        gift_sal_map = compute_visual_saliency_map_single(
            model, gift_inputs, token_indices, prompt, nlp, processor, configs,
        )
        gift_sal_map = gift_sal_map.clone()
        gift_sal_map[gift_sal_map < gift_sal_map.mean() * 3.] = 0
        gift_sal_map = gift_sal_map.view(24, 24)
        gift_sal_map = keep_highest_sum_region_gpu(
            gift_sal_map,
            connectivity=8
        )
        gift_sal_map_flat = gift_sal_map.view(-1)
        seg_tokens = (gift_sal_map_flat > 0).nonzero().view(-1).cpu()
        seg_pixels = visual_tokens_to_pixels(seg_tokens)
        replace_orig_sample()
    original_size = (image.height, image.width)

    aligned_pixels, aligned_mask = align_seg_pixels(
        seg_pixels,
        original_size=original_size,
        image_processor=processor.image_processor,
        coord_order="yx",  # change to "xy" for [x,y] coordinates
    )


    S = padded_image.size[0] if isinstance(padded_image, Image.Image) else padded_image.shape[-1]
    model_size = 24 * 14  # 336

    if data['label'] == 'yes':
        # COCO: [x,y] -> [row,col]; assumed to already be in PADDED space
        seg_pixels = torch.as_tensor(seg_pixels).long().reshape(-1, 2).flip(1)

        # padded space (S x S) -> 336 model space
        aligned_pixels, aligned_mask = align_seg_pixels(
            seg_pixels,
            original_size=(S, S),
            image_processor=processor.image_processor,
            coord_order="yx",
        )
    else:
        # GIFT: [row,col] in 336 space
        aligned_pixels = torch.as_tensor(seg_pixels).long().reshape(-1, 2)
        aligned_mask = torch.zeros(model_size, model_size, dtype=torch.bool)
        aligned_mask[aligned_pixels[:, 0], aligned_pixels[:, 1]] = True

        # 336 space -> padded space (nearest upscaling)
        up = torch.nn.functional.interpolate(
            aligned_mask[None, None].float(), size=(S, S), mode="nearest"
        )[0, 0] > 0.5
        seg_pixels = up.nonzero(as_tuple=False)  # [N,2] [row,col], padded space
    
    return {
        'question': question,
        'image': image,
        'padded_image': padded_image,
        'seg_tokens': seg_tokens,
        'seg_pixels': seg_pixels,
        'aligned_pixels': aligned_pixels,
        'label': data['label']
    }





def split_three_lists(a, b, c, p, t):

    val, test, rest = [], [], []
    for lst in (a, b, c):
        n_sel = round(len(lst) * p)
        n_val = round(n_sel * t)
        selected = lst[:n_sel]
        val.extend(selected[:n_val])
        test.extend(selected[n_val:])
        rest.extend(lst[n_sel:])
    return val, test, rest
