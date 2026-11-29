import torch
import os
from pathlib import Path
import yaml
from generic import *

from dataset_utils import *
from .gift_encode_utils import *
from .gift_attn_utils import *
from .gift_intervention import *
from generation import *

from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd() / "gen_datasets" / "src"))
from vlm_haleval import AMBERBenchmark

from generation.sample_utils import GenerationPatcher

with open('config/config.yaml', 'r') as f:
    config = yaml.safe_load(f)


def gift_pred(inputs, query, model, processor, yaml_file):


    decoder_layers = model.language_model.layers
    for layer in decoder_layers:
        attn = layer.self_attn
        attn.forward = attn.__class__.forward.__get__(attn, attn.__class__)

    configs = load_yaml_config(yaml_file)
    model_name = configs['model_name']
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    token_indices = get_token_indices(inputs, model_name)


    # Process global attention if needed
    visual_saliency_map = None
    if configs["use_gift"]:
        visual_saliency_map = compute_visual_saliency_map(
            model, inputs, token_indices, query, nlp, processor, configs,
        )
    gift_configs = {
        "visual_saliency_map": visual_saliency_map,
        "attention_enhancement_layers": configs["attention_enhancement_layers"]
    }
    
    gift_configs.update(token_indices)

    for layer in decoder_layers:
        if 'llava' in yaml_file.lower():
            layer.self_attn.forward = partial(gift_llava_forward, layer.self_attn, gift_configs=gift_configs)
        elif 'qwen' in yaml_file.lower():

            layer.self_attn.forward = partial(gift_qwenvl_forward, layer.self_attn, gift_configs=gift_configs)
    
    init_time = time.time()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=configs["max_new_tokens"],
            do_sample=False,
            return_dict_in_generate=True,
            output_attentions=False,
            use_cache=True,
            gift_configs=gift_configs
        )
    end_time = time.time()
    gen_time = end_time - init_time

    for layer in decoder_layers:
        attn = layer.self_attn
        attn.forward = attn.__class__.forward.__get__(attn, attn.__class__)
    
    gen_ids_num = len(output["sequences"][0][len(inputs['input_ids'][0]):])

    caption = processor.decode(
        output["sequences"][0][len(inputs['input_ids'][0]):],
        skip_special_tokens=True
    )

    return caption, gen_ids_num, gen_time
    



class Gift:

    def __init__(self, model_name):
        self.model_name = model_name
        self.model, self.processor = load_model(model_name)
        if 'llava-1.5' in model_name:
            self.pad_image = True
        else:
            self.pad_image = False

        self.gen_patcher = GenerationPatcher()
        self.gen_patcher.use_gift_gen()

    def run_chair(self, save_dir='Baseline_Results/GIFT/CHAIR', sample_num=2000, save_on=True):

        if self.model_name == 'llava-1.5-7b':
            config_filename = 'GIFT/configs/llava_1_5_7b.yaml'
        elif self.model_name == 'llava-1.5-13b':
            config_filename = 'GIFT/configs/llava_1_5_13b.yaml'
        elif self.model_name == 'qwenvl-2':
            config_filename = 'GIFT/configs/qwen2_vl.yaml'
        elif self.model_name == 'qwenvl-2.5':
            config_filename = 'GIFT/configs/qwen2_5_vl.yaml'
        elif self.model_name == 'qwenvl-3':
            config_filename = 'GIFT/configs/qwen3_vl.yaml'

        gift_config = load_yaml_config(config_filename)
        model_name = gift_config['model_name']

        gen_total_ids = 0
        total_gen_time = 0

        dataset = get_chair_dataset('test')
        save_res_filename = os.path.join(save_dir, f'{self.model_name}_results.json')
        save_pred_filename = os.path.join(save_dir, f'{self.model_name}_preds.json')
        Path(save_dir).mkdir(parents=True, exist_ok=True)

        preds = {}

        for scene in tqdm(dataset[:sample_num]):
            scene_id = scene['image_id']
            image = load_image(scene['image_filename'])

            if self.pad_image:
                padded_image, padding_vis_toke, _ = expand2square_with_black_tokens_and_bbox(image)
            else:
                padded_image = image
                
            prompt = f"Please help me describe the image in detail."
            device = 'cuda'
            inputs = prepare_inputs(prompt, padded_image, self.processor, device, model_name)
            caption, gen_ids_num, gen_time = gift_pred(inputs, prompt, self.model, self.processor, config_filename)
            preds[scene_id] = caption
            total_gen_time += gen_time
            gen_total_ids += gen_ids_num

        print('tokens per sec', gen_total_ids / total_gen_time)
        if save_on:
            save_json(preds, save_pred_filename)
            c = CHAIR(list(preds.keys()), 'data/coco_annotations')
            output = c.compute_chair(save_pred_filename)
            save_json(output['overall_metrics'], save_res_filename)

    def run_opope(self, save_dir='Baseline_Results/GIFT/OPOPE'):
        
        if self.model_name == 'llava-1.5-7b':
            config_filename = 'GIFT/configs/llava_1_5_7b.yaml'
        elif self.model_name == 'llava-1.5-13b':
            config_filename = 'GIFT/configs/llava_1_5_13b.yaml'
        elif self.model_name == 'qwenvl-2':
            config_filename = 'GIFT/configs/qwen2_vl.yaml'
        elif self.model_name == 'qwenvl-2.5':
            config_filename = 'GIFT/configs/qwen2_5_vl.yaml'
        elif self.model_name == 'qwenvl-3':
            config_filename = 'GIFT/configs/qwen3_vl.yaml'
    
        gift_config = load_yaml_config(config_filename)
        model_name = gift_config['model_name']



        dataset = get_opope_dataset()
        save_res_filename = os.path.join(save_dir, f'{self.model_name}_results.json')
        save_pred_filename = os.path.join(save_dir, f'{self.model_name}_preds.json')
        Path(save_dir).mkdir(parents=True, exist_ok=True)

        opope_dir = Path(f"{save_dir}/{self.model_name}")
        opope_dir.mkdir(parents=True, exist_ok=True)
        opope_dir = str(opope_dir)
        opope_res_dir = (Path(opope_dir) / "results").mkdir(parents=True, exist_ok=True)

        opope_data_dict = {}
        opope_preds = {}
        for data in dataset:
            if data['image_filename'] not in opope_data_dict:
                opope_data_dict[data['image']] = data['image_filename']

        for image_id, image_filename in tqdm(opope_data_dict.items(), total=len(opope_data_dict)):

            image = load_image(image_filename)
            if self.pad_image:
                padded_image, padding_vis_token_idxs, _ = expand2square_with_black_tokens_and_bbox(image)
            else:
                padded_image = image

            prompt = f"Please help me describe the image in detail."
            device = 'cuda'
            inputs = prepare_inputs(prompt, padded_image, self.processor, device, model_name)
            caption = gift_pred(inputs, prompt, self.model, self.processor, config_filename)

            opope_preds[image_id] = caption

        save_json(opope_preds, save_pred_filename)
        opope_calculation(opope_preds, opope_dir)


    def run_amber(self, save_dir='Baseline_Results/GIFT/Amber'):
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        filename = f'amber_results_{self.model_name}.json'
        save_file = os.path.join(save_dir, filename)

        amber = AMBERBenchmark.from_github('VLM_Hallucination/data', download_images=False)
        dataset = amber.get_data(evaluation_type="g")

        if self.model_name == 'llava-1.5-7b':
            config_filename = 'GIFT/configs/llava_1_5_7b.yaml'
        elif self.model_name == 'llava-1.5-13b':
            config_filename = 'GIFT/configs/llava_1_5_13b.yaml'
        elif self.model_name == 'qwenvl-2':
            config_filename = 'GIFT/configs/qwen2_vl.yaml'
        elif self.model_name == 'qwenvl-2.5':
            config_filename = 'GIFT/configs/qwen2_5_vl.yaml'
        elif self.model_name == 'qwenvl-3':
            config_filename = 'GIFT/configs/qwen3_vl.yaml'

        gift_config = load_yaml_config(config_filename)
        model_name = gift_config['model_name']

        preds = {}

        for data in tqdm(dataset, total=len(dataset)):
            image = data['image']
            
            if self.pad_image:
                padded_image, padding_vis_toke, _ = expand2square_with_black_tokens_and_bbox(image)
            else:
                padded_image = image


            processor_name = self.processor.__class__.__name__.lower()
            if 'qwen' in processor_name:
                padded_image.thumbnail((800, 800))
                
            prompt = f"Please help me describe the image in detail."
            device = 'cuda'
            inputs = prepare_inputs(prompt, padded_image, self.processor, device, model_name)
            caption = gift_pred(inputs, prompt, self.model, self.processor, config_filename)
            preds[data['id']] = caption

        result = amber.evaluate(preds, evaluation_type="g")
        print(result.metrics)
        save_json(result.metrics, save_file)


    def run_llavabench(self, data, save_dir='Baseline_Results/GIFT/LLaVABench'):
        pass

    def run_mmhalbench(self, data, save_dir='Baseline_Results/GIFT/MMHalBench'):
        pass

    def run_mme(self, dataset, save_dir='Baseline_Results/GIFT/MME'):
        model_filename = self.model_name.replace('-',  '_').replace('.', '_').lower()
        save_dir = os.path.join(save_dir, model_filename)
        Path(save_dir).mkdir(parents=True, exist_ok=True)

        if self.model_name == 'llava-1.5-7b':
            config_filename = 'GIFT/configs/llava_1_5_7b.yaml'
        elif self.model_name == 'llava-1.5-13b':
            config_filename = 'GIFT/configs/llava_1_5_13b.yaml'
        elif self.model_name == 'qwenvl-2':
            config_filename = 'GIFT/configs/qwen2_vl.yaml'
        elif self.model_name == 'qwenvl-2.5':
            config_filename = 'GIFT/configs/qwen2_5_vl.yaml'
        elif self.model_name == 'qwenvl-3':
            config_filename = 'GIFT/configs/qwen3_vl.yaml'

        gift_config = load_yaml_config(config_filename)
        model_name = gift_config['model_name']

        mme_cats = list(dataset.mme_processed_data.keys())
        for mme_cat in mme_cats:
            print(f'Predicting for {mme_cat} ...')
            res = []
            for data in tqdm(dataset.mme_processed_data[mme_cat]):

                question = data['question']
                image = data['image']
                
                if self.pad_image:
                    padded_image, padding_vis_toke, _ = expand2square_with_black_tokens_and_bbox(image)
                else:
                    padded_image = image
                

                prompt = question
                inputs = prepare_inputs(prompt, padded_image, self.processor, 'cuda', model_name)
            
                answer = gift_pred(inputs, prompt, self.model, self.processor, config_filename)
            
                res.append([data['image_file_prefix'], question, data['label'], answer])
            write_mme_prediction_file(res, f'{save_dir}/{mme_cat}.txt')

        e = eval_mme()
        res_summary = e.process_result(save_dir, {'A': mme_cats})
        save_json(res_summary, f'{save_dir}/res_summary.json')
