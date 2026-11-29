import torch
from transformers import (AutoProcessor, 
                            AutoModel,
                            LlavaForConditionalGeneration,
                            LlavaOnevisionForConditionalGeneration,
                            Qwen2VLForConditionalGeneration,
                            Qwen2_5_VLForConditionalGeneration,
                            Qwen3VLForConditionalGeneration,
                            LlavaOnevisionForConditionalGeneration)


def load_model(model_name, device_name='cuda'):

    if model_name in ['llava-1.5-7b', 'llava-1.5-13b']:
        loader_module = LlavaForConditionalGeneration
        if model_name == 'llava-1.5-7b':
            model_id = "llava-hf/llava-1.5-7b-hf"
        elif model_name == 'llava-1.5-13b':
            model_id = "llava-hf/llava-1.5-13b-hf"
        dtype = torch.float16

    elif model_name == 'qwenvl-2':
        loader_module = Qwen2VLForConditionalGeneration
        model_id = 'Qwen/Qwen2-VL-7B-Instruct'
        dtype = torch.bfloat16




    else:
        raise NotImplementedError('the model name does not exists!')

    # loading the model and processor
    processor = AutoProcessor.from_pretrained(model_id)
    model = loader_module.from_pretrained(
        model_id,
        dtype=dtype,
        device_map=device_name,
        low_cpu_mem_usage=True,
    )

    # set attn to eager so we could work with attentions
    model.set_attn_implementation('eager')

    return model, processor