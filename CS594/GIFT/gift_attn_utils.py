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

from .gift_encode_utils import *

def process_attention_maps(output: Dict, token_indices: Dict, query: str, processor, nlp, configs) -> torch.Tensor:
    """Process attention maps from model output."""
    # At first decoding step, extract attention from specified layers
    attn = [output["attentions"][0][l] for l in configs["visual_saliency_computation_layers"]]
    # Assume a batch size of 1
    attn = torch.stack(attn).squeeze(1)
    # Extract query-vision attention
    attn = attn[:, :, 
                token_indices["query_start_idx"]:token_indices["query_end_idx"] + 1,
                token_indices["vision_start_idx"]:token_indices["vision_end_idx"] + 1] - \
           attn[:, :,
                token_indices["query_start_idx"] - 1:token_indices["query_end_idx"],
                token_indices["vision_start_idx"]:token_indices["vision_end_idx"] + 1]
    
    attn[attn < 0.0] = 0.0
    
    # Get token indices for content words
    
    if "llava" in configs["model_name"]:
        selected_query_tokens = extract_and_align("\n" + query, nlp, processor, configs["model_name"])
        selected_query_tokens = [token_id - 2 for token_id in selected_query_tokens]
    else:
        selected_query_tokens = extract_and_align(query, nlp, processor, configs["model_name"])
    
    assert selected_query_tokens == [] or selected_query_tokens[0] >= 0
    attn = attn[:, :, selected_query_tokens]

    # Select top attention heads
    k = attn.size(1) // 2
    selected_heads = torch.topk(attn.sum(dim=(2, 3)), k=k, dim=-1).indices
    selected_heads = selected_heads.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, attn.size(-2), attn.size(-1))
    attn = attn.gather(dim=1, index=selected_heads)
    
    return attn

def compute_attention_heatmap(attn: torch.Tensor, scale: float) -> torch.Tensor:
    """Compute attention heatmap from attention tensor."""
    # Average across layers, heads and query tokens
    heatmap = attn.mean((0, 1, 2))
    
    # Normalize using 3-sigma rule
    mean, std = heatmap.mean(), heatmap.std()
    lower, upper = mean - 3 * std, mean + 3 * std
    heatmap = torch.clamp(heatmap, min=lower.item(), max=upper.item())
    
    # Min-max normalization and scaling
    heatmap = ((heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())) * scale
    
    return torch.exp(heatmap)


def compute_attention_heatmap_single(attn: torch.Tensor, scale: float) -> torch.Tensor:
    """Compute attention heatmap from attention tensor."""
    # Average across layers, heads and query tokens
    heatmap = attn
    
    # Normalize using 3-sigma rule
    mean, std = heatmap.mean(), heatmap.std()
    lower, upper = mean - 3 * std, mean + 3 * std
    heatmap = torch.clamp(heatmap, min=lower.item(), max=upper.item())
    
    # Min-max normalization and scaling
    heatmap = ((heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())) * scale
    
    return torch.exp(heatmap)

def compute_visual_saliency_map(model, inputs: Dict, token_indices: Dict, query: str, nlp, processor, configs) -> Optional[torch.Tensor]:
    """Compute visual saliency map using attention allocated from query tokens to visual tokens."""   
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            return_dict_in_generate=True,
            output_attentions=True,
        )
        
        attn = process_attention_maps(output, token_indices, query, processor, nlp, configs)
        return compute_attention_heatmap(attn, configs["alpha"])


def compute_visual_saliency_map_single(model, inputs: Dict, token_indices: Dict, query: str, nlp, processor, configs) -> Optional[torch.Tensor]:
    """Compute visual saliency map using attention allocated from query tokens to visual tokens."""   
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            return_dict_in_generate=True,
            output_attentions=True,
        )
        
        attn = process_attention_maps(output, token_indices, query, processor, nlp, configs)
        heatmap = attn.mean((0, 1, 2))
        return heatmap

def save_results(outputs: List[Dict], configs: Dict):
    """Save inference results to file."""
    final_outputs = {"outputs": outputs}
    final_outputs.update(configs)
    
    output_file = configs["output_path"]
    output_dir = Path(os.path.dirname(output_file))
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        json.dump(final_outputs, f)