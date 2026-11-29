from __future__ import annotations
from PIL import Image
import numpy as np
from io import BytesIO
import requests
import os
import gc
import torch
import torch.nn as nn
from nltk.corpus import wordnet
import matplotlib.pyplot as plt
from nltk import word_tokenize, pos_tag, RegexpParser, sent_tokenize
from scipy.ndimage import filters
from skimage import transform as skimage_transform
from scipy.ndimage import label as cc_label, find_objects
import warnings
from math import floor, ceil
import math
from typing import Any
import numpy as np
from PIL import Image
import torch.nn.functional as F
from torchvision import transforms as T
from torchvision.transforms.functional import InterpolationMode
from pycocotools.coco import COCO
from pycocotools import mask as maskUtils
from scipy.ndimage import label as Label, find_objects
from skimage.transform import resize
from scipy.ndimage import label as cc_label, find_objects
from math import ceil
from PIL import Image
import numpy as np
from PIL import Image
import matplotlib as mpl
import numpy as np
import torch
from PIL import Image




def load_image(image_path: str) -> Image.Image: # load an image from a file or the internet
    if any([image_path.startswith(prefix) for prefix in ['http', 'https']]):
        req = requests.get(image_path, timeout=10)
        req.raise_for_status()
        image = Image.open(BytesIO(req.content)).convert('RGB')
        return image
    else:
        if os.path.exists(image_path):
            return Image.open(image_path).convert('RGB')       
        else:
            raise FileNotFoundError(f'Image not found at {image_path}')




def _transform_bbox_xyxy(bbox, scale, offset_x, offset_y, round_output=False):
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    nx1, ny1 = x1 * scale + offset_x, y1 * scale + offset_y
    nx2, ny2 = x2 * scale + offset_x, y2 * scale + offset_y
    if round_output:
        return (int(nx1), int(ny1), ceil(nx2), ceil(ny2))
    return (nx1, ny1, nx2, ny2)


def _fully_black_token_indices(side, img_box, grid_size):
    cell = side / grid_size
    x1, y1, x2, y2 = img_box
    black = []
    for r in range(grid_size):
        cy1, cy2 = r * cell, (r + 1) * cell
        for c in range(grid_size):
            cx1, cx2 = c * cell, (c + 1) * cell
            overlap = not (cx2 <= x1 or cx1 >= x2 or cy2 <= y1 or cy1 >= y2)
            if not overlap:
                black.append(r * grid_size + c)
    return black


def expand2square_with_black_tokens_and_bbox(
    pil_img,
    bbox=None,
    background_color=(0, 0, 0),
    grid_size=24,
    near_square_ratio=None,
    return_coords=False,
    round_bbox=False,
):
    if near_square_ratio is None:
        near_square_ratio = (grid_size - 2) / (grid_size - 1)

    w, h = pil_img.size
    ratio = min(w, h) / max(w, h)

    if ratio >= near_square_ratio:
        cell_size = ceil(max(w, h) / (grid_size - 1))
        side = cell_size * grid_size
        target_long = (grid_size - 1) * cell_size
        scale = target_long / max(w, h)

        if w >= h:
            new_w = target_long
            new_h = max(1, min(target_long, int(round(h * scale))))
        else:
            new_h = target_long
            new_w = max(1, min(target_long, int(round(w * scale))))

        resized = pil_img.resize((new_w, new_h), Image.Resampling.BICUBIC)
        canvas = Image.new(pil_img.mode, (side, side), background_color)

        x0 = 0
        y0 = side - new_h
        canvas.paste(resized, (x0, y0))

        img_box = (x0, y0, x0 + new_w, y0 + new_h)
        new_bbox = _transform_bbox_xyxy(
            bbox, scale=scale, offset_x=x0, offset_y=y0, round_output=round_bbox
        )

    else:
        side = max(w, h)
        canvas = Image.new(pil_img.mode, (side, side), background_color)

        x0 = (side - w) // 2
        y0 = (side - h) // 2
        canvas.paste(pil_img, (x0, y0))

        img_box = (x0, y0, x0 + w, y0 + h)
        new_bbox = _transform_bbox_xyxy(
            bbox, scale=1.0, offset_x=x0, offset_y=y0, round_output=round_bbox
        )

    black_token_indices = _fully_black_token_indices(side, img_box, grid_size=grid_size)

    if return_coords:
        black_token_coords = [
            (idx // grid_size, idx % grid_size) for idx in black_token_indices
        ]
        return canvas, black_token_indices, new_bbox, black_token_coords

    return canvas, black_token_indices, new_bbox





def get_seg_pixels_from_coco(image: Image.Image, segmentation):
    """Return (padded_image, seg_pixels_xy) with coordinates shaped (N, 2)."""
    w, h = image.size
    side = max(w, h)
    pad_left = (side - w) // 2
    pad_top = (side - h) // 2

    padded_image = Image.new(image.mode, (side, side), color=0)
    padded_image.paste(image, (pad_left, pad_top))

    if not segmentation:
        return padded_image, torch.empty((0, 2), dtype=torch.long)

    if isinstance(segmentation, dict):
        rle = segmentation
        if isinstance(rle["counts"], list):
            rle = maskUtils.frPyObjects(rle, h, w)
    else:
        rles = maskUtils.frPyObjects(segmentation, h, w)
        rle = maskUtils.merge(rles)

    ys, xs = np.nonzero(maskUtils.decode(rle))
    pixels_xy = np.stack((xs + pad_left, ys + pad_top), axis=1)

    return torch.from_numpy(pixels_xy).long(), padded_image




def pixel_diff_stats(clean_pv, adv_pv, mean=(0.4815, 0.4578, 0.4082),
                     std=(0.2686, 0.2613, 0.2758), thr=1/255, pad_mask=None):
    dev, dt = clean_pv.device, torch.float32
    m = torch.tensor(mean, device=dev, dtype=dt).view(1,3,1,1)
    s = torch.tensor(std,  device=dev, dtype=dt).view(1,3,1,1)
    x0 = clean_pv.float() * s + m
    x1 = adv_pv.float()  * s + m
    d = (x1 - x0).abs()                       # [B,3,H,W]

    pix_d = d.amax(1)                         # per-pixel max over channels [B,H,W]
    valid = torch.ones_like(pix_d, dtype=torch.bool) if pad_mask is None else pad_mask
    changed = (pix_d > thr) & valid
    n_valid = valid.sum().item()

    return {
        "n_changed_pixels": changed.sum().item(),
        "n_valid_pixels": n_valid,
        "frac_changed": changed.sum().item() / n_valid,
        "n_changed_values": ((d > thr) & valid.unsqueeze(1)).sum().item(),  # per-channel
        "linf": d.max().item(),
        "l2": d.flatten(1).norm(dim=1).item(),
        "mean_abs": d[valid.unsqueeze(1).expand_as(d)].mean().item(),
        "mask": changed,                      # [B,H,W] bool, for visualization
    }




# Explicitly for LLaVA
def get_visual_tokens_from_coco(image: Image.Image, segmentation, grid_size: int = 24):

    # 1) Decode COCO segmentation mask in original HxW
    w, h = image.size
    rles = maskUtils.frPyObjects(segmentation, h, w)     # polygons → RLE(s) [web:32]
    rle = maskUtils.merge(rles)                           # union if multiple polygons [web:32]
    mask = maskUtils.decode(rle).astype(np.uint8)         # HxW {0,1} [web:32]

    # 2) Square-pad image and mask consistently
    if w >= h:
        S = w
        pad_top = (w - h) // 2
        pad_bottom = w - h - pad_top
        pad_left = pad_right = 0
        padded_image = Image.new(image.mode, (S, S), (0, 0, 0))  # background color [web:19]
        padded_image.paste(image, (0, pad_top))                  # center vertically [web:19]
        padded_mask = np.pad(mask, ((pad_top, pad_bottom), (0, 0)), constant_values=0)
    else:
        S = h
        pad_left = (h - w) // 2
        pad_right = h - w - pad_left
        pad_top = pad_bottom = 0
        padded_image = Image.new(image.mode, (S, S), (0, 0, 0))  # background color [web:19]
        padded_image.paste(image, (pad_left, 0))                 # center horizontally [web:19]
        padded_mask = np.pad(mask, ((0, 0), (pad_left, pad_right)), constant_values=0)

    # 3) Select tokens by any positive pixel within each grid cell
    G = grid_size  # 24 for ViT-L/14@336 input [web:4]
    selected = []
    for r in range(G):
        y0 = math.floor(r * S / G)
        y1 = math.floor((r + 1) * S / G)
        for c in range(G):
            x0 = math.floor(c * S / G)
            x1 = math.floor((c + 1) * S / G)
            if (padded_mask[y0:y1, x0:x1] > 0).any():
                selected.append(r * G + c)

    token_indices = torch.tensor(selected, dtype=torch.long)

    # 4) Build tight bbox in token space and corresponding pixel bbox
    if len(token_indices) == 0:
        token_bbox_indices = torch.tensor([], dtype=torch.long)
        pixel_bbox_xyxy = (0, 0, 0, 0)
        return token_indices, token_bbox_indices, pixel_bbox_xyxy, padded_image  # no tokens [web:19]

    rows = token_indices // G
    cols = token_indices % G
    rmin, rmax = int(rows.min()), int(rows.max())
    cmin, cmax = int(cols.min()), int(cols.max())

    # Enumerate all tokens in the AABB
    bbox_tokens = []
    for r in range(rmin, rmax + 1):
        for c in range(cmin, cmax + 1):
            bbox_tokens.append(r * G + c)
    token_bbox_indices = torch.tensor(bbox_tokens, dtype=torch.long)

    # Pixel bbox on padded image (xyxy)
    x0 = math.floor(cmin * S / G)
    y0 = math.floor(rmin * S / G)
    x1 = math.floor((cmax + 1) * S / G)
    y1 = math.floor((rmax + 1) * S / G)
    pixel_bbox_xyxy = (x0, y0, x1, y1)

    return token_indices, token_bbox_indices, pixel_bbox_xyxy, padded_image



def highlight_seg_pixels(
    padded_image,
    seg_pixels,
    coord_order="yx",
    color=(255, 0, 0),
    alpha=0.5,
    save_path=None,
):
    if coord_order not in ("yx", "xy"):
        raise ValueError("coord_order must be 'yx' or 'xy'.")

    if isinstance(padded_image, Image.Image):
        img = np.asarray(padded_image.convert("RGB")).copy()
    else:
        arr = padded_image
        if isinstance(arr, torch.Tensor):
            arr = arr.detach().cpu().float().numpy()
            if arr.ndim == 3 and arr.shape[0] in (1, 3):
                arr = arr.transpose(1, 2, 0)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        if arr.max() <= 1.0:
            arr = arr * 255.0
        img = np.clip(arr, 0, 255).astype(np.uint8)

    h, w = img.shape[:2]

    coords = torch.as_tensor(seg_pixels).detach().cpu().reshape(-1, 2).long()
    if coord_order == "yx":
        ys, xs = coords[:, 0], coords[:, 1]
    else:
        xs, ys = coords[:, 0], coords[:, 1]

    valid = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)
    if not valid.all():
        raise ValueError(
            f"{int((~valid).sum())} coordinates fall outside the "
            f"{h}x{w} image. Align seg_pixels to this image first."
        )

    ys, xs = ys.numpy(), xs.numpy()
    overlay = img.astype(np.float32)
    overlay[ys, xs] = (
        (1 - alpha) * overlay[ys, xs]
        + alpha * np.array(color, dtype=np.float32)
    )

    out = Image.fromarray(overlay.round().astype(np.uint8))
    if save_path is not None:
        out.save(save_path)
    return out



def overlay_attn_map_on_image_viridis(
    image,
    txt_array,
    alpha=0.6,
    threshold=0.03,
    gamma=0.5,
    resize_method="nearest",
):

    alpha = float(np.clip(alpha, 0.0, 1.0))
    gamma = float(gamma)

    image = np.asarray(image)
    txt_array = np.asarray(txt_array, dtype=np.float32)

    if txt_array.ndim != 2:
        raise ValueError("txt_array must be 2D")

    if image.ndim == 2:
        base = np.stack([image] * 3, axis=-1)
    elif image.ndim == 3 and image.shape[2] == 3:
        base = image
    elif image.ndim == 3 and image.shape[2] == 4:
        base = image[..., :3]
    else:
        raise ValueError("image must have shape (H,W), (H,W,3), or (H,W,4)")

    base = base.astype(np.float32)
    if base.max() <= 1.0:
        base *= 255.0
    base = np.clip(base, 0, 255).astype(np.uint8)

    h, w = base.shape[:2]

    mn, mx = np.min(txt_array), np.max(txt_array)
    if mx > mn:
        txt_norm = (txt_array - mn) / (mx - mn)
    else:
        txt_norm = np.zeros_like(txt_array, dtype=np.float32)

    pil_resample = Image.BILINEAR if resize_method == "bilinear" else Image.NEAREST
    txt_img = Image.fromarray((txt_norm * 255).astype(np.uint8))
    txt_resized = txt_img.resize((w, h), resample=pil_resample)
    txt_resized = np.asarray(txt_resized).astype(np.float32) / 255.0

    mask = txt_resized > threshold

    txt_vis = np.power(txt_resized, gamma)  # gamma < 1 boosts weaker values
    cmap = mpl.colormaps["viridis"]
    overlay_rgb = cmap(txt_vis)[..., :3]

    alpha_map = np.zeros((h, w, 1), dtype=np.float32)
    alpha_map[mask] = alpha

    base_f = base.astype(np.float32) / 255.0
    blended = base_f * (1.0 - alpha_map) + overlay_rgb * alpha_map

    return Image.fromarray(np.clip(blended * 255, 0, 255).astype(np.uint8))






import numpy as np
import torch
from PIL import Image


def align_seg_pixels(
    seg_pixels,
    original_size,
    image_processor,
    coord_order="yx",
    preprocess_kwargs=None,
):

    height, width = original_size

    if coord_order not in ("yx", "xy"):
        raise ValueError("coord_order must be 'yx' or 'xy'.")

    coords = torch.as_tensor(seg_pixels).detach().cpu()

    if coords.numel() == 0:
        coords = torch.empty((0, 2), dtype=torch.long)

    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("seg_pixels must have shape [N,2].")

    if coords.is_floating_point():
        if not torch.isfinite(coords).all() or not (coords == coords.round()).all():
            raise ValueError("Coordinates must be finite integers.")

    coords = coords.long()

    if coord_order == "yx":
        ys, xs = coords[:, 0], coords[:, 1]
    else:
        xs, ys = coords[:, 0], coords[:, 1]

    valid = (
        (ys >= 0) & (ys < height)
        & (xs >= 0) & (xs < width)
    )
    if not valid.all():
        raise ValueError("Coordinates exceed ORIGINAL image bounds.")

    mask = np.zeros((height, width), dtype=np.uint8)
    mask[ys.numpy(), xs.numpy()] = 255

    # RGB input keeps the same image-processing path as the real image.
    mask_rgb = Image.fromarray(
        np.repeat(mask[..., None], 3, axis=-1)
    )

    kwargs = dict(preprocess_kwargs or {})
    kwargs.update(
        resample=Image.Resampling.NEAREST,
        do_rescale=False,
        do_normalize=False,
        return_tensors="pt",
    )

    processed = image_processor(
        images=mask_rgb,
        **kwargs,
    )["pixel_values"]

    if processed.ndim != 4 or processed.shape[:2] != (1, 3):
        raise ValueError(
            "Expected one processed RGB image. "
            "Multi-crop/any-resolution preprocessing needs per-crop alignment."
        )

    # A mask foreground pixel is white in all three channels.
    # This also rejects ordinary nonwhite image-padding colors.
    aligned_mask = processed[0].float().amin(dim=0) > 127.5
    aligned_pixels = aligned_mask.nonzero(as_tuple=False)

    return aligned_pixels, aligned_mask






import torch


def visual_tokens_to_pixels(token_indices, h=24, w=24, patch_size=14):
    
    if any(
        not isinstance(v, int) or v <= 0
        for v in (h, w, patch_size)
    ):
        raise ValueError("h, w, and patch_size must be positive integers.")

    indices = torch.as_tensor(token_indices).detach().cpu().reshape(-1)

    if indices.numel() == 0:
        return []

    if indices.is_complex():
        raise ValueError("Token indices must be real integers.")

    if indices.is_floating_point():
        if (
            not torch.isfinite(indices).all()
            or not (indices == indices.round()).all()
        ):
            raise ValueError("Token indices must be finite integers.")

    indices = indices.long().unique(sorted=True)

    if ((indices < 0) | (indices >= h * w)).any():
        raise ValueError(f"Token indices must be in [0, {h * w - 1}].")

    token_rows = indices // w
    token_cols = indices % w

    offsets = torch.arange(patch_size)
    dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")

    rows = token_rows[:, None] * patch_size + dy.reshape(1, -1)
    cols = token_cols[:, None] * patch_size + dx.reshape(1, -1)

    return torch.stack([rows, cols], dim=-1).reshape(-1, 2).tolist()