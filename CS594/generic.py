import json
import re
from pathlib import Path
import os
import torch
import numpy as np
from IPython.display import display, HTML
import re
import html
import json
import pickle as pk
from typing import List, Tuple, Any, Dict
import pickle
import yaml



def load_jsonl(filename) -> List:
    with open(filename, 'r') as f:
        return [json.loads(line) for line in f]
    
def save_json(data, filename):
    with open(filename, 'w') as f:
        json.dump(data, f)
    
def load_json(filename):
    with open(filename, 'r') as f:
        return json.load(f)


def save_pickle(data, filename):
    with open(filename, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(filename):
    with open(filename, "rb") as f:
        loaded_data = pickle.load(f)
    return loaded_data


def to_numpy(x: torch.Tensor, c_dtype=torch.float16):
    return x.detach().cpu().to(c_dtype).numpy()


def to_cpu(x: torch.Tensor, c_dtype=torch.float16):
    return x.detach().cpu().to(c_dtype)


def load_pope(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]
