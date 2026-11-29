from .pgd import *
from .data_utils import *
from .eval import * 

def find_best_hps(val_eps, 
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
                  steps=20,
                  layers=[9, 14],
                  max_num_samples=10,
                  verbose=True):



    # we sweep over 
    sbps = []
    orig_answers = []
    attacked_answers = []
    labels = []
    all_scores = {}
    best_asr = 0.
    best_settings = None
    best_spb = 0.
    
    for alpha in alphas:
    
        for l1_coeff in l1_coeffs:

            for feature_coeff in feature_coeffs:
    
                sparse_attack_obj = SparseAttack(model, 
                                                 method=method_name, 
                                                 eps=val_eps, 
                                                 alpha=alpha, 
                                                 steps=steps,
                                                 layers=layers,
                                                 region_weight=1.,
                                                 l1_coef=l1_coeff, 
                                                 feature_coef=feature_coeff)
        
        
                orig_answers = []
                attacked_answers = []
                labels = []
                
                for idx in range(max_num_samples):
                    try:
                        data = get_pope_data(coco_val, idx, categories, annots, processor, model_name, model)
                        prompt = f"{data['question']} Please answer this question with yes or no."
                        inputs = vlm_encode_w_idxs(image=data['padded_image'], 
                                                    processor=processor,
                                                    prompt=prompt)
                        text_span = (inputs['text_token_start'].item(), inputs['text_token_end'].item())
                        orig_pix_values = inputs["inputs"]["pixel_values"]
                        tgt, clean_text, opp = opposite_target(model, processor.tokenizer, inputs["inputs"]) # get the target that we want to chnage
                        adv_pix_values = sparse_attack_obj(inputs['inputs'], tgt, region_pixels=data['aligned_pixels'], text_span=text_span)
                    
                        adv_inp = {**inputs['inputs'], "pixel_values": adv_pix_values}
                        out = model.generate(**adv_inp, max_new_tokens=5, do_sample=False)
                        attacked_answer = processor.decode(out[0, inputs['inputs']["input_ids"].shape[1]:], skip_special_tokens=True)
                        sal_pgd_info = compute_soft_patch_spb(data['aligned_pixels'], orig_pix_values, adv_pix_values, threshold=val_eps/2)
                        if verbose:
                            print("adv:", attacked_answer, 'orig:', data['label'])
                            print(sal_pgd_info['S_PB_soft'])
                            print('---------------------------------')
                        if str(sal_pgd_info['S_PB_soft']) != 'nan':
                            sbps.append(sal_pgd_info['S_PB_soft'])
                            orig_answers.append(clean_text)
                            attacked_answers.append(attacked_answer)
                            labels.append(data['label'])
                            
                    except:
                        if verbose:
                            print('passed')
                        else:
                            pass
                if orig_answers != []:
                    bin_orig_answers = answers_to_binary(orig_answers)
                    bin_attacked_answers = answers_to_binary(attacked_answers)
                    bin_labels = answers_to_binary(labels)
                    scores = compute_attack_metrics(bin_orig_answers, bin_attacked_answers, bin_labels)
                    sbps_avg = sum(sbps) / len(sbps)
                    all_scores[(alpha, l1_coeff, feature_coeff)] = scores
                    print((alpha, l1_coeff), scores['ASR'])
                    if scores['ASR'] > best_asr:
                        best_asr = scores['ASR']
                        best_settings = (alpha, l1_coeff, feature_coeff)
                        best_spb = sbps_avg
    
    return best_settings, all_scores, best_spb





def run_attacks(method_name, 
          model,
          model_name,
          processor,
          epss,
          region_weights,
          coco_test,
          best_settings,
          categories,
          annots,
          layers = [9, 14],
          steps=20,
          max_num_samples=10,
          verbose=True):


    

    # we sweep over 
    sbps = []
    orig_answers = []
    attacked_answers = []
    labels = []
    all_scores = {}
    recorded = {}

    alpha, l1_coeff, feature_coeff = best_settings
    
    for eps in epss:
        for region_weight in region_weights:
    
                sparse_attack_obj = SparseAttack(model, 
                                                 method=method_name, 
                                                 eps=eps, 
                                                 alpha=alpha, 
                                                 steps=steps,
                                                 layers=layers,
                                                 region_weight=region_weight,
                                                 l1_coef=l1_coeff, 
                                                 feature_coef=feature_coeff)
        
        
                orig_answers = []
                attacked_answers = []
                labels = []
                
                for idx in range(max_num_samples):
                    try:
                        data = get_pope_data(coco_test, idx, categories, annots, processor, model_name, model)
                        prompt = f"{data['question']} Please answer this question with yes or no."
                        inputs = vlm_encode_w_idxs(image=data['padded_image'], 
                                                    processor=processor,
                                                    prompt=prompt)
                        text_span = (inputs['text_token_start'].item(), inputs['text_token_end'].item())
                        orig_pix_values = inputs["inputs"]["pixel_values"]
                        tgt, clean_text, opp = opposite_target(model, processor.tokenizer, inputs["inputs"]) # get the target that we want to chnage
                        adv_pix_values = sparse_attack_obj(inputs['inputs'], tgt, region_pixels=data['aligned_pixels'], text_span=text_span)
                    
                        adv_inp = {**inputs['inputs'], "pixel_values": adv_pix_values}
                        out = model.generate(**adv_inp, max_new_tokens=5, do_sample=False)
                        attacked_answer = processor.decode(out[0, inputs['inputs']["input_ids"].shape[1]:], skip_special_tokens=True)
                        sal_pgd_info = compute_soft_patch_spb(data['aligned_pixels'], orig_pix_values, adv_pix_values, threshold=eps/2)
                        if verbose:
                            print("adv:", attacked_answer, 'orig:', data['label'])
                            print(sal_pgd_info['S_PB_soft'])
                            print('---------------------------------')
                        if str(sal_pgd_info['S_PB_soft']) != 'nan':
                            sbps.append(sal_pgd_info['S_PB_soft'])
                            orig_answers.append(clean_text)
                            attacked_answers.append(attacked_answer)
                            labels.append(data['label'])
                            
                    except:
                        if verbose:
                            print('passed')
                        else:
                            pass
                if orig_answers != []:
                    bin_orig_answers = answers_to_binary(orig_answers)
                    bin_attacked_answers = answers_to_binary(attacked_answers)
                    bin_labels = answers_to_binary(labels)
                    scores = compute_attack_metrics(bin_orig_answers, bin_attacked_answers, bin_labels)
                    sbps_avg = sum(sbps) / len(sbps)
                    recorded[(eps, region_weight)] = {'scores' :scores,
                                                    'spb': sbps_avg}
                    print(eps, region_weight, scores['ASR'])
        
    
    return recorded