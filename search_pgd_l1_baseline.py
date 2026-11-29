# transformers
import transformers
from transformers.cache_utils import Cache
from transformers import AutoProcessor, LlavaForConditionalGeneration
from transformers.models.llava.modeling_llava import LlavaCausalLMOutputWithPast
from typing import Unpack
from transformers.utils import auto_docstring, TransformersKwargs
from transformers.utils.generic import can_return_tuple
from transformers import LogitsProcessor, LogitsProcessorList
from transformers import (AutoProcessor, 
                            LlavaForConditionalGeneration,
                            LlavaOnevisionForConditionalGeneration,
                            Qwen2VLForConditionalGeneration,
                            Qwen2_5_VLForConditionalGeneration,
                            Qwen3VLForConditionalGeneration)

# torch
import torch
import torch.nn.functional as F
import spacy

from CS594 import *
from CS594.GIFT import *


# qwenvl-2
model_name = 'llava-1.5-7b'
model, processor = load_model(model_name)

if 'llava-1.5' in model_name:
    pad_image = True


coco_random = load_pope('data/pope/coco/coco_pope_random.json')
coco_popular = load_pope('data/pope/coco/coco_pope_popular.json')
coco_adv = load_pope('data/pope/coco/coco_pope_adversarial.json')
coco_val, coco_test, _ = split_three_lists(coco_random, coco_popular, coco_adv, .4, .1)
annots = load_json('data/coco_annotations/instances_val2014.json')
categories = annots['categories']


layers = [9, 14] # set according to ClearSight paper
verbose = False
method_name = 'pgd'
steps = 20


# we sweep over epsilons
val_eps = 2/255

feature_coeffs = [0.]
l1_coeffs = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
alphas = np.linspace(0.2, 1., 5) * val_eps

best_settings, all_scores, best_spb = find_best_hps(val_eps, 
                                                    method_name, 
                                                    alphas, 
                                                    l1_coeffs, 
                                                    feature_coeffs, 
                                                    model, 
                                                    model_name, 
                                                    processor, 
                                                    coco_val,
                                                   categories,
                                                   annots, 
                                                    verbose=False,
                                                   max_num_samples=100)


save_pickle(best_settings, f'CS594_LOGS/{method_name}_l1_baseline_best_settings.pk')
save_pickle(all_scores, f'CS594_LOGS/{method_name}_l1_baseline_all_val_scores.pk')
save_pickle(best_spb, f'CS594_LOGS/{method_name}_l1_baseline_best_spb.pk')

region_weights = [.3, .5, 1., 1.5, 2.]
epss = [1/255, 2/255, 4/255, 8/255]

recorded = run_attacks(method_name, 
                       model, 
                       model_name, 
                       processor, 
                       epss, 
                       region_weights, 
                       coco_test, 
                       best_settings,
                       categories,
                       annots,
                      max_num_samples=400,
                      verbose=False)


save_pickle(recorded, f'CS594_LOGS/{method_name}_l1_baseline_recorded_test.pk')