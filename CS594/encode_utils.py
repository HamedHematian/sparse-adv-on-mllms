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






from typing import List, Dict, Any, Tuple


def encode_disc_question_llava(
    object_names,
    image,
    processor,
    prompt_template="USER: <image>\nIs there a {objects} in the image? ASSISTANT:",
    return_tensors="pt",
    device='cuda'
):

    if not object_names:
        raise ValueError("object_names must be non-empty")

    if isinstance(object_names, str):
        object_names = [object_names]
    object_names = list(object_names)

    if len(object_names) == 1:
        objects_text = object_names[0]
    elif len(object_names) == 2:
        objects_text = f"{object_names[0]} or {object_names[1]}"
    else:
        objects_text = ", ".join(object_names[:-1]) + f", or {object_names[-1]}"

    prompt = prompt_template.format(objects=objects_text)

    inputs = processor(
        images=image,
        text=prompt,
        return_tensors=return_tensors,
        padding=False,
    ).to(device)


    ids = inputs["input_ids"][0]

    image_token_id = getattr(processor, "image_token_id", None)
    if image_token_id is None:
        image_token_id = model.config.image_token_index

    image_positions = (ids == image_token_id).nonzero(as_tuple=True)[0]


    output = {}

    input_ids = inputs["input_ids"][0].tolist()

    image_token_id = getattr(processor, "image_token_id", None)
    if image_token_id is None:
        image_token = getattr(processor, "image_token", "<image>")
        image_token_id = processor.tokenizer.convert_tokens_to_ids(image_token)




    def find_subsequence_spans(sequence, pattern):
        spans = []
        n, m = len(sequence), len(pattern)
        if m == 0 or m > n:
            return spans
        for i in range(n - m + 1):
            if sequence[i:i + m] == pattern:
                spans.append((i, i + m))
        return spans

    object_to_token_map = {}
    object_last_token_pos = {}

    image_indices = [i for i, tid in enumerate(input_ids) if tid == image_token_id]
    image_spans = []
    if image_indices:
        start = image_indices[0]
        prev = image_indices[0]
        for idx in image_indices[1:]:
            if idx == prev + 1:
                prev = idx
            else:
                image_spans.append((start, prev + 1))
                start = idx
                prev = idx
        image_spans.append((start, prev + 1))


    claimed = [False] * len(input_ids)
    for i in image_indices:
        claimed[i] = True

    tokenized_objects = []
    for obj in object_names:
        obj_ids = processor.tokenizer.encode(obj, add_special_tokens=False)
        tokenized_objects.append((obj, obj_ids))

    tokenized_objects.sort(key=lambda x: (-len(x[1]), x[0]))

    for obj, obj_ids in tokenized_objects:
        candidate_spans = find_subsequence_spans(input_ids, obj_ids)

        kept_spans = []
        for s, e in candidate_spans:
            if any(claimed[i] for i in range(s, e)):
                continue
            kept_spans.append((s, e))
            for i in range(s, e):
                claimed[i] = True

        indices = [i for s, e in kept_spans for i in range(s, e)]

        object_to_token_map[obj] = {
            "token_ids": obj_ids,
            "indices": indices,
            "spans": kept_spans,
        }

        object_last_token_pos[obj] = indices[-1]


    input_ids = inputs['input_ids'][0]
    image_range = (input_ids == processor.image_token_id).nonzero().view(-1)
    image_token_start, image_token_end = image_range[0], image_range[-1] + 1

    output['inputs'] = inputs
    output["prompt"] = prompt
    output['image_token_start'] = image_token_start
    output['image_token_end'] = image_token_end
    output["object_to_token_map"] = object_to_token_map
    output["object_last_token_pos"] = object_last_token_pos

    return output







def encode_pope_mme_question(
    image,
    prompt,
    processor,
    return_tensors="pt",
    device='cuda'
):

    import re

    # ── 1. Extract the object phrase from the prompt ──────────────────────────
    match = re.search(
        r'Is there (?:a|an) (.+?) in the image',
        prompt,
        re.IGNORECASE
    )
    if not match:
        raise ValueError(
            "Could not extract an object phrase from the prompt. "
            "Expected a pattern like 'Is there a/an <object> in the image'."
        )
    object_phrase = match.group(1).strip()

    # ── 2. Tokenise ──────────────────────────────────────────────────────────
    inputs = processor(
        images=image,
        text=prompt,
        return_tensors=return_tensors,
        padding=False,
    ).to(device)


    input_ids = inputs["input_ids"][0].tolist()

    # ── 3. Resolve image token id ─────────────────────────────────────────────
    image_token_id = getattr(processor, "image_token_id", None)
    if image_token_id is None:
        image_token = getattr(processor, "image_token", "<image>")
        image_token_id = processor.tokenizer.convert_tokens_to_ids(image_token)

    # ── 4. Mark image token positions as claimed ──────────────────────────────
    claimed = [False] * len(input_ids)
    for i, tid in enumerate(input_ids):
        if tid == image_token_id:
            claimed[i] = True

    # ── 5. Subsequence search helper ──────────────────────────────────────────
    def find_subsequence_spans(sequence, pattern):
        spans = []
        n, m = len(sequence), len(pattern)
        if m == 0 or m > n:
            return spans
        for i in range(n - m + 1):
            if sequence[i : i + m] == pattern:
                spans.append((i, i + m))
        return spans

    # ── 6. Tokenise the object phrase and locate it ───────────────────────────
    obj_ids = processor.tokenizer.encode(object_phrase, add_special_tokens=False)

    candidate_spans = find_subsequence_spans(input_ids, obj_ids)

    kept_spans = []
    for s, e in candidate_spans:
        if any(claimed[i] for i in range(s, e)):
            continue
        kept_spans.append((s, e))
        for i in range(s, e):
            claimed[i] = True

    if not kept_spans:
        raise ValueError(
            f"Object phrase '{object_phrase}' (token ids {obj_ids}) "
            "was not found in the tokenised prompt. "
            "Check that the processor tokenises the phrase the same way "
            "it appears inside the full prompt."
        )

    indices = [i for s, e in kept_spans for i in range(s, e)]

    object_to_token_map = {
        object_phrase: {
            "token_ids": obj_ids,
            "indices":   indices,
            "spans":     kept_spans,
        }
    }
    object_last_token_pos = {object_phrase: indices[-1]}


    input_ids = inputs['input_ids'][0]
    image_range = (input_ids == processor.image_token_id).nonzero().view(-1)
    image_token_start, image_token_end = image_range[0], image_range[-1] + 1

    gen_token_start = torch.tensor(input_ids.shape[-1]).to(image_token_start.device)

    text_token_start = image_range[-1] + 1
    text_token_end = gen_token_start

    return {
        "inputs":               inputs,
        "prompt":               prompt,
        "object_phrase":        object_phrase,
        "object_to_token_map":  object_to_token_map,
        "object_last_token_pos": object_last_token_pos,
        "image_token_start": image_token_start,
        "image_token_end": image_token_end,
        "text_token_start": text_token_start,
        "text_token_end": text_token_end,
        "gen_token_start": gen_token_start
    }











def encode_disc_question_qwen2_vl(
    object_names,
    image,
    processor,
    return_tensors="pt",
    device="cuda",
    system_prompt="You are a helpful assistant.",
    question_template="Is there a {objects} in the image?",
):
    import torch

    if not object_names:
        raise ValueError("object_names must be non-empty")

    if isinstance(object_names, str):
        object_names = [object_names]
    object_names = list(object_names)

    if len(object_names) == 1:
        objects_text = object_names[0]
    elif len(object_names) == 2:
        objects_text = f"{object_names[0]} or {object_names[1]}"
    else:
        objects_text = ", ".join(object_names[:-1]) + f", or {object_names[-1]}"

    question = question_template.format(objects=objects_text)

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": question},
            ],
        },
    ]

    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = processor(
        text=[prompt],
        images=[image],
        padding=True,
        return_tensors=return_tensors,
    ).to(device)

    tokenizer = processor.tokenizer
    proc_ids = inputs["input_ids"][0].tolist()

    text_enc = tokenizer(
        prompt,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    tok_ids = text_enc["input_ids"]
    offsets = text_enc["offset_mapping"]

    image_token_id = getattr(processor, "image_token_id", None)
    if image_token_id is None:
        image_token_id = getattr(tokenizer, "image_token_id", None)
    if image_token_id is None:
        image_token_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")

    vision_start_token_id = getattr(processor, "vision_start_token_id", None)
    if vision_start_token_id is None:
        vision_start_token_id = getattr(tokenizer, "vision_start_token_id", None)
    if vision_start_token_id is None:
        vision_start_token_id = tokenizer.convert_tokens_to_ids("<|vision_start|>")

    vision_end_token_id = getattr(processor, "vision_end_token_id", None)
    if vision_end_token_id is None:
        vision_end_token_id = getattr(tokenizer, "vision_end_token_id", None)
    if vision_end_token_id is None:
        vision_end_token_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")

    def build_tok_to_proc_map(tok_ids, proc_ids, image_token_id):
        mapping = {}
        i = 0  # tokenizer side
        j = 0  # processor side

        while i < len(tok_ids) and j < len(proc_ids):
            if tok_ids[i] == image_token_id:
                if proc_ids[j] != image_token_id:
                    raise ValueError(
                        f"Alignment failed: tokenizer has image token at {i}, "
                        f"but processor token at {j} is {proc_ids[j]}"
                    )
                start = j
                while j < len(proc_ids) and proc_ids[j] == image_token_id:
                    j += 1
                mapping[i] = list(range(start, j))
                i += 1
            else:
                if tok_ids[i] != proc_ids[j]:
                    raise ValueError(
                        f"Alignment failed at tokenizer idx {i} and processor idx {j}: "
                        f"{tok_ids[i]} != {proc_ids[j]}"
                    )
                mapping[i] = [j]
                i += 1
                j += 1

        if i != len(tok_ids) or j != len(proc_ids):
            raise ValueError(
                f"Alignment incomplete: tokenizer consumed {i}/{len(tok_ids)}, "
                f"processor consumed {j}/{len(proc_ids)}"
            )

        return mapping

    tok_to_proc = build_tok_to_proc_map(tok_ids, proc_ids, image_token_id)

    image_positions = [k for k, tid in enumerate(proc_ids) if tid == image_token_id]
    if not image_positions:
        raise ValueError("Could not find image placeholder/image-token run in processor input_ids.")

    image_token_start = image_positions[0]
    image_token_end = image_positions[-1] + 1

    def find_all_substring_spans(text, subtext):
        spans = []
        start = 0
        while True:
            idx = text.find(subtext, start)
            if idx == -1:
                break
            spans.append((idx, idx + len(subtext)))
            start = idx + 1
        return spans

    def char_span_to_tok_idxs(offset_mapping, char_start, char_end):
        out = []
        for idx, (s, e) in enumerate(offset_mapping):
            if e <= s:
                continue
            if not (e <= char_start or s >= char_end):
                out.append(idx)
        return out

    claimed = [False] * len(proc_ids)

    vision_starts = [i for i, tid in enumerate(proc_ids) if tid == vision_start_token_id]
    vision_ends = [i for i, tid in enumerate(proc_ids) if tid == vision_end_token_id]

    if len(vision_starts) == len(vision_ends):
        for s, e in zip(vision_starts, vision_ends):
            if s < e:
                for k in range(s, e + 1):
                    claimed[k] = True
    else:
        for k in image_positions:
            claimed[k] = True

    object_to_token_map = {}
    object_last_token_pos = {}

    for obj in sorted(object_names, key=len, reverse=True):
        char_spans = find_all_substring_spans(prompt, obj)
        if not char_spans:
            raise ValueError(f"Object string '{obj}' not found in rendered prompt.")

        kept_proc_spans = []

        for char_start, char_end in char_spans:
            tok_idxs = char_span_to_tok_idxs(offsets, char_start, char_end)
            if not tok_idxs:
                continue

            proc_token_idxs = []
            for t_idx in tok_idxs:
                proc_token_idxs.extend(tok_to_proc[t_idx])

            proc_token_idxs = sorted(set(proc_token_idxs))
            s, e = proc_token_idxs[0], proc_token_idxs[-1] + 1

            if any(claimed[k] for k in range(s, e)):
                continue

            kept_proc_spans.append((s, e))
            for k in range(s, e):
                claimed[k] = True

        if not kept_proc_spans:
            raise ValueError(
                f"Object '{obj}' was found in prompt text but could not be mapped to unclaimed processor token spans."
            )

        indices = [k for s, e in kept_proc_spans for k in range(s, e)]
        token_ids = [proc_ids[k] for k in indices]

        object_to_token_map[obj] = {
            "token_ids": token_ids,
            "indices": indices,
            "spans": kept_proc_spans,
        }
        object_last_token_pos[obj] = indices[-1]

    text_token_start = image_token_end
    gen_token_start = torch.tensor(len(proc_ids), device=inputs["input_ids"].device)

    return {
        "inputs": inputs,
        "prompt": prompt,
        "question": question,
        "object_to_token_map": object_to_token_map,
        "object_last_token_pos": object_last_token_pos,
        "image_token_start": torch.tensor(image_token_start, device=inputs["input_ids"].device),
        "image_token_end": torch.tensor(image_token_end, device=inputs["input_ids"].device),
        "text_token_start": torch.tensor(text_token_start, device=inputs["input_ids"].device),
        "gen_token_start": gen_token_start,
    }



from PIL import Image

def pad_qwen_image_for_llm_tokens(
    pil_img,
    processor,
    d,
    s=0,
    background_color=(0, 0, 0),
    return_coords=False,
    return_meta=False,
):
    """
    Pad a raw image for Qwen and return padding indices in merged LLM-token space.

    Args:
        pil_img: raw PIL image
        processor: Qwen processor
        d: number of LLM-token rows to add on top and bottom
        s: number of LLM-token cols to add on left and right
        background_color: padding color
        return_coords: if True, also return padding token (row, col)
        return_meta: if True, also return metadata

    Returns:
        padded_img
        padding_token_indices
        padding_token_coords (optional)
        meta (optional)
    """
    if d < 0 or s < 0:
        raise ValueError("d and s must be non-negative")

    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")

    image_processor = processor.image_processor
    patch_size = image_processor.patch_size
    merge_size = image_processor.merge_size

    proc = image_processor.preprocess(pil_img, return_tensors="pt")
    t, h_tokens, w_tokens = proc["image_grid_thw"][0].tolist()

    if t != 1:
        raise ValueError(f"Expected single image with t=1, got t={t}")

    if h_tokens % merge_size != 0 or w_tokens % merge_size != 0:
        raise ValueError(
            f"image_grid_thw dims must be divisible by merge_size={merge_size}, "
            f"got h={h_tokens}, w={w_tokens}"
        )

    resized_w = w_tokens * patch_size
    resized_h = h_tokens * patch_size
    resized_img = pil_img.resize((resized_w, resized_h), Image.Resampling.BICUBIC)

    h_llm = h_tokens // merge_size
    w_llm = w_tokens // merge_size

    new_h_llm = h_llm + 2 * d
    new_w_llm = w_llm + 2 * s

    llm_token_px = merge_size * patch_size
    pad_top_px = d * llm_token_px
    pad_bottom_px = d * llm_token_px
    pad_left_px = s * llm_token_px
    pad_right_px = s * llm_token_px

    padded_w = resized_w + pad_left_px + pad_right_px
    padded_h = resized_h + pad_top_px + pad_bottom_px

    canvas = Image.new(resized_img.mode, (padded_w, padded_h), background_color)
    canvas.paste(resized_img, (pad_left_px, pad_top_px))

    padding_token_indices = []
    padding_token_coords = []

    for r in range(new_h_llm):
        for c in range(new_w_llm):
            is_padding = (
                r < d or
                r >= new_h_llm - d or
                c < s or
                c >= new_w_llm - s
            )
            if is_padding:
                idx = r * new_w_llm + c
                padding_token_indices.append(idx)
                if return_coords:
                    padding_token_coords.append((r, c))

    outputs = [canvas, padding_token_indices]

    if return_coords:
        outputs.append(padding_token_coords)

    if return_meta:
        outputs.append(
            {
                "original_image_grid_thw": (t, h_tokens, w_tokens),
                "original_llm_grid_thw": (t, h_llm, w_llm),
                "padded_llm_grid_thw": (t, new_h_llm, new_w_llm),
                "resized_size": (resized_w, resized_h),
                "padded_size": (padded_w, padded_h),
                "patch_size": patch_size,
                "merge_size": merge_size,
                "llm_token_px": llm_token_px,
                "pad_top_bottom_px_each": pad_top_px,
                "pad_left_right_px_each": pad_left_px,
                "image_box": (
                    pad_left_px,
                    pad_top_px,
                    pad_left_px + resized_w,
                    pad_top_px + resized_h,
                ),
            }
        )

    return tuple(outputs)










import torch


class CachedLlavaDiscEncoder:


    def __init__(
        self,
        image,
        processor,
        first_object_names,
        prompt_template="USER: <image>\nIs there a {objects} in the image? ASSISTANT:",
        return_tensors="pt",
        device="cuda",
    ):
        if prompt_template.count("{objects}") != 1:
            raise ValueError(
                'prompt_template must contain exactly one "{objects}" placeholder.'
            )

        if return_tensors != "pt":
            raise ValueError('This class currently supports return_tensors="pt" only.')

        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.prompt_template = prompt_template
        self.device = torch.device(device)
        self.object_token_cache = {}

        # Build one complete initial example. This is the only call that does
        # image preprocessing and moves pixel_values to GPU.
        first_objects_text = self._format_objects(first_object_names)
        first_prompt = prompt_template.format(objects=first_objects_text)

        first_inputs = processor(
            images=image,
            text=first_prompt,
            return_tensors="pt",
            padding=False,
        ).to(self.device)

        first_input_ids = first_inputs["input_ids"]

        if first_input_ids.ndim != 2 or first_input_ids.shape[0] != 1:
            raise ValueError(
                "CachedLlavaDiscEncoder supports batch size 1 only."
            )

        # Locate all image-placeholder tokens once.
        self.image_token_id = self._get_image_token_id()

        image_positions = (
            first_input_ids[0] == self.image_token_id
        ).nonzero(as_tuple=True)[0]

        if image_positions.numel() == 0:
            raise RuntimeError(
                f"Image token id {self.image_token_id} was not found in input_ids. "
                "Check the processor, prompt template, and image-token configuration."
            )

        # These are tensors on the GPU. end is exclusive, so slice with:
        # x[..., image_token_start:image_token_end]
        self.image_token_start = image_positions[0]
        self.image_token_end = image_positions[-1] + 1

        # Find where the initial object phrase resides in the fully processed IDs.
        object_start, object_end = self._find_object_span(
            input_ids=first_input_ids[0],
            objects_text=first_objects_text,
        )

        # Cache prompt portions that never change.
        self.prefix_ids = first_input_ids[:, :object_start]
        self.suffix_ids = first_input_ids[:, object_end:]

        self.object_token_start = torch.tensor(
            self.prefix_ids.shape[1],
            device=self.prefix_ids.device,
            dtype=torch.long,
        )

        if "attention_mask" in first_inputs:
            first_mask = first_inputs["attention_mask"]
            self.prefix_attention_mask = first_mask[:, :object_start]
            self.suffix_attention_mask = first_mask[:, object_end:]
        else:
            self.prefix_attention_mask = None
            self.suffix_attention_mask = None

        # Keep references to already-GPU-resident image-related tensors, e.g.:
        # pixel_values, image_sizes, pixel_mask, aspect_ratio_ids, ...
        #
        # No tensor here is cloned or copied on later encode() calls.
        self.static_inputs = {
            key: value
            for key, value in first_inputs.items()
            if key not in ("input_ids", "attention_mask")
        }

        # The phrase from initialization is already known, so cache it too.
        self.object_token_cache[first_objects_text] = first_input_ids[
            :, object_start:object_end
        ]

    def _get_image_token_id(self):
        """
        Resolve the placeholder ID robustly across processor variants.
        """
        image_token_id = getattr(self.processor, "image_token_id", None)

        if image_token_id is None:
            image_token_id = getattr(
                self.processor,
                "image_token_index",
                None,
            )

        if image_token_id is None:
            image_token = getattr(self.processor, "image_token", "<image>")
            image_token_id = self.tokenizer.convert_tokens_to_ids(image_token)

        if image_token_id is None:
            raise RuntimeError("Could not determine the processor image token ID.")

        return int(image_token_id)

    @staticmethod
    def _format_objects(object_names):
        """
        Convert:
          'cat'              -> 'cat'
          ['cat', 'dog']     -> 'cat or dog'
          ['cat','dog','bus']-> 'cat, dog, or bus'
        """
        if isinstance(object_names, str):
            object_names = [object_names]

        object_names = list(object_names)

        if not object_names:
            raise ValueError("object_names must be non-empty.")

        if not all(isinstance(obj, str) and obj for obj in object_names):
            raise ValueError(
                "Every item in object_names must be a non-empty string."
            )

        if len(object_names) == 1:
            return object_names[0]

        if len(object_names) == 2:
            return f"{object_names[0]} or {object_names[1]}"

        return ", ".join(object_names[:-1]) + f", or {object_names[-1]}"

    @staticmethod
    def _find_subsequence(sequence, pattern):
        """
        Return (start, end) for the first exact pattern occurrence, else None.
        end is exclusive.
        """
        n = len(sequence)
        m = len(pattern)

        if m == 0 or m > n:
            return None

        for start in range(n - m + 1):
            if sequence[start:start + m] == pattern:
                return start, start + m

        return None

    def _find_object_span(self, input_ids, objects_text):

        input_ids_list = input_ids.tolist()

        candidate_patterns = [
            self.tokenizer.encode(
                " " + objects_text,
                add_special_tokens=False,
            ),
            self.tokenizer.encode(
                objects_text,
                add_special_tokens=False,
            ),
        ]

        checked_patterns = set()

        for pattern in candidate_patterns:
            pattern = tuple(pattern)

            if not pattern or pattern in checked_patterns:
                continue

            checked_patterns.add(pattern)

            span = self._find_subsequence(
                input_ids_list,
                list(pattern),
            )

            if span is not None:
                return span

        raise RuntimeError(
            f"Could not find object phrase {objects_text!r} inside initial "
            "input_ids. Ensure the placeholder appears as '... a {objects} ...' "
            "and that the prompt has not been altered by a chat template."
        )

    def _get_object_ids(self, objects_text):
        """
        Return shape [1, object_token_count] on the same device as input IDs.
        """
        object_ids = self.object_token_cache.get(objects_text)

        if object_ids is not None:
            return object_ids

        # Match the left context in "... a {objects}".
        token_ids = self.tokenizer.encode(
            " " + objects_text,
            add_special_tokens=False,
        )

        if not token_ids:
            raise ValueError(
                f"Object phrase tokenized to zero tokens: {objects_text!r}"
            )

        object_ids = torch.tensor(
            token_ids,
            dtype=self.prefix_ids.dtype,
            device=self.prefix_ids.device,
        ).unsqueeze(0)

        self.object_token_cache[objects_text] = object_ids
        return object_ids

    def encode(self, object_names):

        objects_text = self._format_objects(object_names)
        object_ids = self._get_object_ids(objects_text)

        # This allocation is small: only token IDs for one text prompt.
        input_ids = torch.cat(
            (self.prefix_ids, object_ids, self.suffix_ids),
            dim=1,
        )

        # Shallow copy: tensors, especially pixel_values, are reused by reference.
        inputs = self.static_inputs.copy()
        inputs["input_ids"] = input_ids

        if self.prefix_attention_mask is not None:
            object_mask = torch.ones(
                (1, object_ids.shape[1]),
                dtype=self.prefix_attention_mask.dtype,
                device=self.prefix_attention_mask.device,
            )

            inputs["attention_mask"] = torch.cat(
                (
                    self.prefix_attention_mask,
                    object_mask,
                    self.suffix_attention_mask,
                ),
                dim=1,
            )

        return {
            "inputs": inputs,
            "image_token_start": self.image_token_start,
            "image_token_end": self.image_token_end,
            "object_token_start": self.object_token_start
        }

    __call__ = encode











def get_chat_template(query: str, image: Image.Image, processor, device: torch.device = 'cuda') -> Dict:
    """Prepare model inputs based on model type."""

    processor_class_name = processor.__class__.__name__.lower()

    if "qwen" in processor_class_name:
        return get_qwen_template(query, image, processor, device)
    elif "llava" in processor_class_name:
        return get_llava_template(query, image, processor, device)
    else:
        raise ValueError(f"Model name {model_name} not supported")

def get_qwen_template(query: str, image: Image.Image, processor, device: torch.device) -> Dict:
    """Prepare inputs for Qwen model."""
    # max_pixels = 1280 * 28 * 28
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image.convert("RGB")},
            {"type": "text", "text": query},
        ],
    }]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    if 'qwen2' in processor.__class__.__name__.lower():
        image_inputs, video_inputs = process_vision_info(messages)
    elif 'qwen3' in processor.__class__.__name__.lower():
        image_inputs, video_inputs, _ = process_vision_info(
        messages, image_patch_size=16, return_video_kwargs=True
        )
    return text, image_inputs

def get_llava_template(query: str, image: Image.Image, processor, device: torch.device) -> Dict:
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
    
    return prompt, image




import re
import torch


DEFAULT_COLORS = {
    "red", "blue", "green", "yellow", "orange", "purple", "pink",
    "brown", "black", "white", "gray", "grey", "silver", "gold",
    "beige", "tan", "maroon", "cyan", "magenta", "violet",
}


def encode_disc_question_for_llava(
    image,
    prompt,
    processor,
    nlp,
    return_tensors="pt",
    device="cuda",
    colors=DEFAULT_COLORS,
    excluded_object_words=None,
):

    if excluded_object_words is None:
        excluded_object_words = {
            # Context/template words
            "image",
            "picture",
            "photo",
            "photograph",
            "scene",
            "view",
            "frame",
            "background",

            # Attribute/question words
            "color",
            "colour",
            "number",
            "count",
            "amount",
            "quantity",
            "position",
            "location",
            "place",
            "side",
            "direction",
            "kind",
            "type",
            "size",
            "shape",

            # Directional words
            "left",
            "right",
            "top",
            "bottom",
            "front",
            "back",
            "middle",
            "center",
            "centre",
        }

    colors = {color.lower() for color in colors}
    excluded_object_words = {
        word.lower() for word in excluded_object_words
    }

    tokenizer = processor.tokenizer

    if not getattr(tokenizer, "is_fast", False):
        raise ValueError(
            "This function requires a HuggingFace fast tokenizer because "
            "return_offsets_mapping=True is needed for token alignment."
        )

    # -------------------------------------------------------------------------
    # 1. Extract the question from the chat-formatted prompt
    # -------------------------------------------------------------------------
    image_matches = list(
        re.finditer(r"<image>", prompt, flags=re.IGNORECASE)
    )

    if not image_matches:
        raise ValueError(
            "Could not find '<image>' in the supplied chat-templated prompt."
        )

    image_match = image_matches[-1]
    image_end = image_match.end()

    assistant_matches = list(
        re.finditer(r"\bASSISTANT\s*:", prompt, flags=re.IGNORECASE)
    )

    assistant_match = next(
        (
            match
            for match in assistant_matches
            if match.start() > image_end
        ),
        None,
    )

    if assistant_match is None:
        raise ValueError(
            "Could not find an 'ASSISTANT:' marker after '<image>'."
        )

    question_region_start = image_end
    question_region_end = assistant_match.start()

    question_region = prompt[
        question_region_start:question_region_end
    ]

    leading_ws = len(question_region) - len(question_region.lstrip())
    question_start_in_prompt = question_region_start + leading_ws

    question = question_region.strip()

    if not question:
        raise ValueError(
            "No question was found between '<image>' and 'ASSISTANT:'."
        )

    # -------------------------------------------------------------------------
    # 2. Encode full multimodal prompt
    # -------------------------------------------------------------------------
    inputs = processor(
        images=image,
        text=prompt,
        return_tensors=return_tensors,
        padding=False,
    ).to(device)

    full_input_ids = inputs["input_ids"][0]
    full_ids_list = full_input_ids.tolist()

    # -------------------------------------------------------------------------
    # 3. Extract objects and colors from only the user question
    # -------------------------------------------------------------------------
    doc = nlp(question)
    mentions = []

    for chunk in doc.noun_chunks:
        head = chunk.root
        head_lemma = head.lemma_.lower()

        # Reject WH-pronouns such as "What" and other non-nominal chunks.
        if head.pos_ not in {"NOUN", "PROPN"}:
            continue

        # Reject non-object context, attribute, and directional terms.
        if head_lemma in excluded_object_words:
            continue

        # Retain noun head plus compound modifiers:
        #
        # "blue car"       -> "car"
        # "fire hydrant"   -> "fire hydrant"
        # "traffic light"  -> "traffic light"
        object_tokens = [
            token
            for token in chunk
            if token == head or token.dep_ == "compound"
        ]

        if not object_tokens:
            continue

        object_tokens = sorted(
            object_tokens,
            key=lambda token: token.idx,
        )

        local_start = object_tokens[0].idx
        local_end = (
            object_tokens[-1].idx + len(object_tokens[-1])
        )

        full_start = question_start_in_prompt + local_start
        full_end = question_start_in_prompt + local_end

        is_plural_object = (
            head.tag_ in {"NNS", "NNPS"}
            or "Plur" in head.morph.get("Number")
        )

        mentions.append({
            "text": prompt[full_start:full_end],
            "type": "object",
            "char_start": full_start,
            "char_end": full_end,
            "is_plural_object": is_plural_object,
        })

    # Extract recognized colors separately.
    for token in doc:
        if token.text.lower() not in colors:
            continue

        full_start = question_start_in_prompt + token.idx
        full_end = full_start + len(token.text)

        mentions.append({
            "text": prompt[full_start:full_end],
            "type": "color",
            "char_start": full_start,
            "char_end": full_end,
            "is_plural_object": False,
        })

    # Remove duplicate parser outputs, while preserving repeated words at
    # different positions in the question.
    unique_mentions = []
    seen = set()

    for mention in mentions:
        key = (
            mention["text"].lower(),
            mention["type"],
            mention["char_start"],
            mention["char_end"],
        )

        if key not in seen:
            seen.add(key)
            unique_mentions.append(mention)

    mentions = sorted(
        unique_mentions,
        key=lambda mention: (
            mention["char_start"],
            mention["char_end"],
            mention["type"],
        ),
    )

    # -------------------------------------------------------------------------
    # 4. Tokenize text after <image>
    #
    # <image> may be expanded by the multimodal processor, so matching the
    # raw full template against inputs["input_ids"] can fail. Text after the
    # image placeholder remains contiguous.
    # -------------------------------------------------------------------------
    suffix_start_in_prompt = image_end
    suffix = prompt[suffix_start_in_prompt:]

    suffix_encoding = tokenizer(
        suffix,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )

    suffix_ids = suffix_encoding["input_ids"]
    suffix_offsets = suffix_encoding["offset_mapping"]

    # -------------------------------------------------------------------------
    # 5. Find suffix positions inside actual multimodal input_ids
    # -------------------------------------------------------------------------
    def find_subsequence(sequence, pattern):
        if not pattern or len(pattern) > len(sequence):
            return None

        for start in range(len(sequence) - len(pattern) + 1):
            if sequence[start:start + len(pattern)] == pattern:
                return start

        return None

    suffix_start_in_input_ids = find_subsequence(
        sequence=full_ids_list,
        pattern=suffix_ids,
    )

    if suffix_start_in_input_ids is None:
        raise ValueError(
            "Could not locate the text suffix after '<image>' inside "
            "inputs['input_ids']. The processor may be applying an "
            "additional chat template."
        )

    # -------------------------------------------------------------------------
    # 6. Map every entity to full token IDs and adjusted final token position
    # -------------------------------------------------------------------------
    def normalize_token_piece(token_piece):
        """Remove common BPE, SentencePiece, and WordPiece markers."""
        return (
            token_piece
            .replace("Ġ", "")
            .replace("▁", "")
            .replace("Ċ", "")
            .replace("##", "")
            .strip()
            .lower()
        )

    object_to_token_map = {}
    object_to_token_ids = {}
    entity_records = []

    for mention in mentions:
        mention_start_in_suffix = (
            mention["char_start"] - suffix_start_in_prompt
        )
        mention_end_in_suffix = (
            mention["char_end"] - suffix_start_in_prompt
        )

        suffix_token_indices = [
            token_idx
            for token_idx, (token_start, token_end)
            in enumerate(suffix_offsets)
            if (
                token_end > mention_start_in_suffix
                and token_start < mention_end_in_suffix
            )
        ]

        if not suffix_token_indices:
            raise ValueError(
                f"Could not align entity {mention['text']!r} to token IDs."
            )

        # Exact locations of every token that belongs to this object/color
        # inside inputs["input_ids"][0].
        input_ids_positions = [
            suffix_start_in_input_ids + token_idx
            for token_idx in suffix_token_indices
        ]

        # Full encoded IDs for the complete entity span.
        #
        # Important: this preserves plural suffix IDs if the tokenizer emitted
        # them as separate pieces.
        full_entity_token_ids = [
            full_ids_list[position]
            for position in input_ids_positions
        ]

        # Default: final encoded token position.
        last_token_pos = input_ids_positions[-1]

        # For plural objects only, ignore an independently tokenized final
        # plural suffix "s" or "es".
        #
        # Example:
        # dogs -> ["dog", "s"]
        #
        # `full_entity_token_ids` still includes both IDs, but last_token_pos
        # points to "dog", not "s".
        if (
            mention["type"] == "object"
            and mention["is_plural_object"]
            and len(input_ids_positions) > 1
        ):
            final_token_id = full_entity_token_ids[-1]

            final_token_piece = tokenizer.convert_ids_to_tokens(
                [final_token_id]
            )[0]

            normalized_final_piece = normalize_token_piece(
                final_token_piece
            )

            if normalized_final_piece in {"s", "es"}:
                last_token_pos = input_ids_positions[-2]

        record = {
            "text": mention["text"],
            "type": mention["type"],
            "char_span": (
                mention["char_start"],
                mention["char_end"],
            ),

            # Full token IDs representing the complete entity phrase.
            "token_ids": full_entity_token_ids,

            # Full positions representing the complete entity phrase.
            "token_positions": input_ids_positions,

            # Adjusted final position for object-attention analyses.
            "last_token_pos": last_token_pos,

            "is_plural_object": mention["is_plural_object"],
        }

        entity_records.append(record)

        # Entity -> adjusted last input_ids position(s).
        object_to_token_map.setdefault(
            mention["text"],
            [],
        ).append(last_token_pos)

        # Entity -> complete encoded token ID sequence(s).
        object_to_token_ids.setdefault(
            mention["text"],
            [],
        ).append(full_entity_token_ids)

    # -------------------------------------------------------------------------
    # 7. Locate image/text/generation regions
    # -------------------------------------------------------------------------
    image_token_id = getattr(processor, "image_token_id", None)

    if image_token_id is None:
        image_token = getattr(processor, "image_token", "<image>")
        image_token_id = tokenizer.convert_tokens_to_ids(image_token)

    image_range = (
        full_input_ids == image_token_id
    ).nonzero(as_tuple=False).flatten()

    gen_token_start = torch.tensor(
        full_input_ids.shape[-1],
        device=full_input_ids.device,
    )

    if len(image_range) > 0:
        image_token_start = image_range[0]
        image_token_end = image_range[-1] + 1
        text_token_start = image_token_end
    else:
        image_token_start = None
        image_token_end = None
        text_token_start = torch.tensor(
            0,
            device=full_input_ids.device,
        )

    text_token_end = gen_token_start

    return {
        "inputs": inputs,
        "prompt": prompt,
        "question": question,

        # Entity -> adjusted final input_ids position(s).
        "object_to_token_map": object_to_token_map,

        # Entity -> full encoded token-ID sequence(s).
        "object_to_token_ids": object_to_token_ids,

        # Full per-entity records.
        "entities": entity_records,

        "image_token_start": image_token_start,
        "image_token_end": image_token_end,
        "text_token_start": text_token_start,
        "text_token_end": text_token_end,
        "gen_token_start": gen_token_start,
    }

import re
from collections.abc import Sequence

import torch


def _as_list(gen_ids):
    if isinstance(gen_ids, torch.Tensor):
        if gen_ids.ndim != 1:
            raise ValueError(
                f"`gen_ids` must be 1-D, but got shape {tuple(gen_ids.shape)}."
            )
        return gen_ids.detach().cpu().tolist()

    return list(gen_ids)


def _decode(tokenizer, ids):
    return tokenizer.decode(
        ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )


def _first_full_word_span(text: str, obj: str, case_sensitive: bool):
    """
    Return the character span of the first whole-object match.

    Examples:
      obj="ox", text="pizza box"   -> None
      obj="box", text="pizza box"  -> span for "box"
      obj="baseball glove"         -> span for the full phrase
    """
    flags = 0 if case_sensitive else re.IGNORECASE

    # Unicode-aware full-word/phrase boundaries:
    # Do not allow letters, digits, or underscore immediately adjacent.
    pattern = re.compile(
        rf"(?<![\w]){re.escape(obj)}(?![\w])",
        flags=flags,
    )

    match = pattern.search(text)
    return match.span() if match else None


def _prefix_char_ends(tokenizer, ids):
    """
    For each token position i, return the character length after decoding
    ids[:i+1].

    Crucially, every prefix is decoded as a full sequence. This handles:
      - LLaVA/LLaMA SentencePiece leading-space behavior,
      - Qwen byte-level BPE merges,
      - multi-token phrases such as 'baseball glove'.

    Complexity is O(T^2) in generated-token count, which is usually fine for
    captions. Use the cached variant below for many calls on the same gen_ids.
    """
    return [len(_decode(tokenizer, ids[:i + 1])) for i in range(len(ids))]


from typing import Sequence


IRREGULAR_PLURAL_TO_SINGULAR = {
    "people": "person", "children": "child", "men": "man", "women": "woman",
    "mice": "mouse", "geese": "goose", "feet": "foot", "teeth": "tooth",
    "oxen": "ox", "cacti": "cactus", "foci": "focus", "fungi": "fungus",
    "nuclei": "nucleus", "syllabi": "syllabus", "radii": "radius",
    "alumni": "alumnus", "criteria": "criterion", "phenomena": "phenomenon",
    "wolves": "wolf", "knives": "knife", "lives": "life", "wives": "wife",
    "leaves": "leaf", "loaves": "loaf", "thieves": "thief", "shelves": "shelf",
    "elves": "elf", "calves": "calf", "halves": "half", "selves": "self",
    "scarves": "scarf", "hooves": "hoof",
    "analyses": "analysis", "crises": "crisis", "bases": "basis",
    "axes": "axis", "theses": "thesis", "oases": "oasis", "diagnoses": "diagnosis",
    "series": "series", "species": "species", "sheep": "sheep", "deer": "deer",
    "fish": "fish", "aircraft": "aircraft", "means": "means",
}
IRREGULAR_SINGULAR_TO_PLURAL = {v: k for k, v in IRREGULAR_PLURAL_TO_SINGULAR.items()}

# Words that already end in "s" but are singular on their own; do NOT strip
# a trailing "s" off these when singularizing.
INVARIANT_SINGULARS_ENDING_IN_S = {
    "bus", "gas", "atlas", "virus", "campus", "bonus", "chorus", "iris",
    "tennis", "chess", "canvas", "corpus", "cactus", "focus", "octopus",
    "walrus", "hippopotamus", "census", "bias", "plus", "minus", "kudos",
    "asbestos", "cannabis", "molasses", "news", "physics", "mathematics",
    "statistics", "economics", "aerobics", "ethics", "politics", "glass",
}


def _split_head(phrase: str):
    parts = phrase.split(" ")
    return parts[:-1], parts[-1]


def _to_singular(word: str) -> str:
    """Best-effort singular form of a noun/phrase (last word only)."""
    parts, head = _split_head(word)
    lower = head.lower()

    if lower in IRREGULAR_PLURAL_TO_SINGULAR:
        sing = IRREGULAR_PLURAL_TO_SINGULAR[lower]
    elif lower in INVARIANT_SINGULARS_ENDING_IN_S:
        sing = head
    elif lower.endswith("ies") and len(lower) > 3:
        sing = head[:-3] + "y"
    elif lower.endswith(("xes", "ses", "zes", "ches", "shes")) and len(lower) > 3:
        sing = head[:-2]
    elif lower.endswith("s") and not lower.endswith("ss") and len(lower) > 1:
        sing = head[:-1]
    else:
        sing = head

    return " ".join(parts + [sing])


def _to_plural(word: str) -> str:
    """Best-effort plural form of a noun/phrase (last word only)."""
    parts, head = _split_head(word)
    lower = head.lower()

    if lower in IRREGULAR_SINGULAR_TO_PLURAL:
        plur = IRREGULAR_SINGULAR_TO_PLURAL[lower]
    elif lower.endswith("y") and len(lower) > 1 and lower[-2] not in "aeiou":
        plur = head[:-1] + "ies"
    elif lower.endswith(("s", "x", "z", "ch", "sh")):
        plur = head + "es"
    elif lower.endswith("fe"):
        plur = head[:-2] + "ves"
    elif lower.endswith("f") and lower not in ("roof", "belief", "chef", "chief"):
        plur = head[:-1] + "ves"
    else:
        plur = head + "s"

    return " ".join(parts + [plur])


def _object_variants(obj: str) -> list[str]:
    """All forms of `obj` worth searching for in gen_ids text, original first."""
    seen = [obj]
    for cand in (_to_plural(obj), _to_singular(obj)):
        if cand and cand not in seen:
            seen.append(cand)
    return seen


def find_object_token_spans(
    objects: Sequence[str],
    processor,
    gen_ids,
    case_sensitive: bool = False,
    drop_missing: bool = False,
):

    tokenizer = getattr(processor, "tokenizer", processor)
    ids = _as_list(gen_ids)

    full_text = _decode(tokenizer, ids)
    prefix_ends = _prefix_char_ends(tokenizer, ids)

    results = {}
    positions = {}
    singulars = {}

    for obj in objects:
        obj = obj.strip()

        if not obj:
            results[obj] = None
            positions[obj] = None
            continue

        best_span = None
        best_variant = None
        for variant in _object_variants(obj):
            span = _first_full_word_span(
                text=full_text,
                obj=variant,
                case_sensitive=case_sensitive,
            )
            if span is None:
                continue
            if best_span is None or span[0] < best_span[0]:
                best_span = span
                best_variant = variant

        if best_span is None:
            results[obj] = None
            positions[obj] = None
            continue

        char_start, char_end = best_span

        token_start = next(
            (i for i, end in enumerate(prefix_ends) if end > char_start),
            None,
        )
        token_end = next(
            (i for i, end in enumerate(prefix_ends) if end >= char_end),
            None,
        )

        if token_start is None or token_end is None:
            results[obj] = None
            positions[obj] = None
        else:
            results[obj] = ids[token_start : token_end + 1]
            positions[obj] = token_start
            singulars[best_variant] = _to_singular(best_variant)

    if drop_missing:
        results = {obj: v for obj, v in results.items() if v is not None}
        positions = {obj: v for obj, v in positions.items() if v is not None}

    return results, positions, singulars
