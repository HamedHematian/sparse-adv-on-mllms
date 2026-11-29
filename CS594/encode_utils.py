import torch
import re
from transformers import AutoProcessor
from PIL import Image
from qwen_vl_utils import process_vision_info


def vlm_encode(prompt='', prompt_postfix='', image=None, processor=None, device='cuda', add_template=True):


    prompt, image = get_chat_template(prompt, image, processor, 'cuda')
    if prompt_postfix != '': # if prompt postfix is somethin, add it
        prompt += ' ' + prompt_postfix

    if image is None:
        inputs = processor(
                    text=prompt,
                    images=image,
                    return_tensors="pt",
                    padding=True,
                ).to(device)
    else:
        image = [image]
        inputs = processor(
                    text=[prompt] * len(image),
                    images=image,
                    return_tensors="pt",
                    padding=True,
                ).to(device)

    return inputs
    



def vlm_encode_w_idxs(image, 
                prompt='Please describe the image in detail.', 
                prompt_postfix='',
                processor=None):

    # if <image> in prompt, it is already added
    if '<image>' in prompt:
        add_template = False
    else:
        add_template = True


    if image is None:
        inputs = vlm_encode( 
                    prompt=prompt,
                    prompt_postfix=prompt_postfix,
                    processor=processor,
                    )
        return inputs
    inputs = vlm_encode(image=image, 
                        prompt=prompt,
                        prompt_postfix=prompt_postfix,
                        processor=processor,
                        add_template=add_template)


                        
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    image_token_id = processor.image_token_id
    image_token_idxs = torch.unique((input_ids == image_token_id).nonzero()[:, 1])
    image_token_start, image_token_end = image_token_idxs[0], image_token_idxs[-1]
    text_token_start = image_token_idxs[-1] + 1
    gen_token_start = torch.tensor(input_ids.shape[-1]).to(image_token_start.device)
    text_token_end = gen_token_start

    return {
        'inputs': inputs,
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'image_token_start': image_token_start,
        'image_token_end': image_token_end,
        'text_token_start': text_token_start,
        'text_token_end': text_token_end,
        'gen_token_start': gen_token_start
    }








def vlm_encode_no_image(prompt='Please describe the image in detail.', prompt_postfix='', processor=None, device='cuda'):

    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
            ],
        }
    ]

    template = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True
    )

    template += ' ' + prompt_postfix


    inputs = processor(
                text=template,
                return_tensors="pt",
                padding=True,
            ).to(device)

    return inputs





