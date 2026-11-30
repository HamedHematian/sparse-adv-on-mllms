
import os
import json
import argparse
import logging
import pickle
import random
import warnings
import yaml
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import spacy
import torch
import torch.backends.cudnn as cudnn
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoModelForVision2Seq
from qwen_vl_utils import process_vision_info

CONTENT_TAGS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"}


def load_yaml_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def parse_configs() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="VLM Inference with GIFT for hallucination mitigation.")

    # Config file
    parser.add_argument("--config", type=str, help="Path to YAML config file", required=True)    
    args = parser.parse_args()
    return load_yaml_config(args.config)

def setup_environment(seed: int = 42) -> torch.device:
    """Setup random seeds and CUDA environment."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device


def extract_and_align(sentence: str, nlp, processor, model_name: str) -> List[int]:
    """Extract and align content words with token indices."""
    doc = nlp(sentence)
    words = [(token.text, token.idx, token.idx + len(token.text), token.pos_)
             for token in doc if token.pos_ in CONTENT_TAGS]
    if "qwen" in model_name:
        encoding = processor(
            text = [sentence],
            return_offsets_mapping=True,
            add_special_tokens=False
        )
    else:
        encoding = processor(
            text=sentence,
            return_offsets_mapping=True,
            add_special_tokens=False
        )        
    offsets = encoding.offset_mapping[0]
    word_to_token_idxs = {}
    
    for word_text, w_start, w_end, pos in words:
        token_idxs = [
            i for i, offset in enumerate(offsets)
            if not (offset[1] <= w_start or offset[0] >= w_end)
        ]
        word_to_token_idxs[word_text + f" ({pos})"] = token_idxs
    
    return [id for word, ids in word_to_token_idxs.items() for id in ids]




def prepare_inputs(query: str, image: Image.Image, processor, device: torch.device, model_name: str) -> Dict:
    """Prepare model inputs based on model type."""
    if "qwen" in model_name:
        return prepare_qwen_inputs(query, image, processor, device)
    elif "llava" in model_name:
        return prepare_llava_inputs(query, image, processor, device)
    else:
        raise ValueError(f"Model name {model_name} not supported")

def prepare_qwen_inputs(query: str, image: Image.Image, processor, device: torch.device) -> Dict:
    """Prepare inputs for Qwen model."""
    max_pixels = 1280 * 28 * 28
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image.convert("RGB"), "max_pixels": max_pixels},
            {"type": "text", "text": query},
        ],
    }]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    
    return processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    ).to(device)

def prepare_llava_inputs(query: str, image: Image.Image, processor, device: torch.device) -> Dict:
    """Prepare inputs for LLaVA model."""
    conversation = [
        {
            "role": "system",
            "content": [{
                "type": "text",
                "text": "A chat between a curious human and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the human's questions."
            }]
        },
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": query},
            ],
        },
    ]
    
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)

    image = image.convert("RGB")
    
    return processor(
        images=image,
        text=prompt,
        return_tensors='pt',
        padding=True
    ).to(device, torch.float16)



def get_token_indices(inputs: Dict, model_name: str) -> Dict:
    """Get token indices for image and query."""
    indices = torch.where(inputs['input_ids'][0] == (151655 if "qwen" in model_name else 32000))
    vision_start_token_index = indices[0][0].item()
    vision_end_token_index = indices[0][-1].item()
    
    if "qwen" in model_name:
        query_start_token_index = vision_end_token_index + 2
        query_end_token_index = len(inputs['input_ids'][0]) - 6
    elif "llava" in model_name:
        query_start_token_index = vision_end_token_index + 3
        query_end_token_index = len(inputs['input_ids'][0]) - 6
    else:
        raise ValueError(f"Model name {model_name} not supported")
    
    return {
        "vision_start_idx": vision_start_token_index,
        "vision_end_idx": vision_end_token_index,
        "query_start_idx": query_start_token_index,
        "query_end_idx": query_end_token_index
    }