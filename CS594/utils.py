import numpy as np
import torch
from PIL import Image
from pycocotools import mask as maskUtils
import torch
import torch.nn.functional as F
import re
from pathlib import Path
import re



import torch
import torch.nn.functional as F

@torch.no_grad()
def keep_highest_sum_region_gpu(
    x: torch.Tensor,
    connectivity: int = 8,
    max_iters: int | None = None,
) -> torch.Tensor:

    if x.ndim != 2:
        raise ValueError("x must be 2D")

    h, w = x.shape

    mask = x != 0

    labels = (
        torch.arange(
            1,
            h * w + 1,
            device=x.device,
            dtype=torch.float32,
        )
        .reshape(h, w)
        * mask
    )

    if max_iters is None:
        if connectivity == 8:
            max_iters = max(h, w) - 1
        else:
            max_iters = h + w - 2

    if connectivity == 8:

        for _ in range(max_iters):
            labels = F.max_pool2d(
                labels[None, None],
                kernel_size=3,
                stride=1,
                padding=1,
            )[0, 0]

            labels.mul_(mask)

    else:

        for _ in range(max_iters):

            p = F.pad(
                labels,
                (1, 1, 1, 1),
                value=0
            )

            labels = torch.stack(
                (
                    labels,
                    p[:-2, 1:-1],
                    p[2:, 1:-1],
                    p[1:-1, :-2],
                    p[1:-1, 2:],
                ),
                dim=0
            ).amax(dim=0)

            labels.mul_(mask)

    labels = labels.long()

    flat_labels = labels.reshape(-1)
    flat_x = x.reshape(-1)

    component_sums = torch.zeros(
        h * w + 1,
        device=x.device,
        dtype=x.dtype,
    )

    component_sums.scatter_add_(
        0,
        flat_labels,
        flat_x
    )

    best_label = (
        component_sums[1:].argmax() + 1
    )

    return x * (labels == best_label)

def opposite_target(model, tokenizer, inp):
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=5, do_sample=False)
    text = tokenizer.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    word = text.lower().split()[0].strip(".,!") if text else ""
    flip = {"yes": "Yes", "no": "No"}
    assert word in flip, f"Clean answer is not yes/no: {text!r}"
    opp = "No" if word == "yes" else "Yes"
    base = tokenizer("ASSISTANT:", add_special_tokens=False).input_ids
    ids = tokenizer("ASSISTANT: " + opp, add_special_tokens=False).input_ids[len(base):]
    return torch.tensor([ids]), text, opp



def extract_coco_id(filename: str) -> int:
    coco_id = re.search(r'_(\d+)\.\w+$', Path(filename).name)
    return int(coco_id.group(1))


@torch.no_grad()
def compute_soft_patch_spb(
    seg_pixels,
    orig_pixel_values,
    adv_pixel_values,
    threshold=1/255,
    patch_size=14,
    coord_order="yx",
    normalized=True,
    std=(0.2686, 0.2613, 0.2758),
):
    orig = orig_pixel_values.detach().float()
    adv = adv_pixel_values.detach().to(
        device=orig.device, dtype=torch.float32
    )

    if orig.ndim == 4 and orig.shape[0] == 1:
        orig = orig[0]
    if adv.ndim == 4 and adv.shape[0] == 1:
        adv = adv[0]

    _, height, width = orig.shape
    if height % patch_size or width % patch_size:
        raise ValueError("Image dimensions must be divisible by patch_size.")

    coords = torch.as_tensor(seg_pixels, device=orig.device)

    if coords.numel() == 0:
        coords = torch.empty((0, 2), device=orig.device, dtype=torch.long)

    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("seg_pixels must have shape [N,2].")

    if coords.is_floating_point():
        if (
            not torch.isfinite(coords).all()
            or not (coords == coords.round()).all()
        ):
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

    object_mask = torch.zeros(
        (height, width), device=orig.device, dtype=torch.float32
    )
    object_mask[ys, xs] = 1.0

    diff = (adv - orig).abs()
    if normalized:
        channel_std = torch.as_tensor(
            std, device=orig.device, dtype=torch.float32
        ).view(3, 1, 1)
        diff = diff * channel_std

    pixel_diff = diff.amax(dim=0)
    changed = (pixel_diff > threshold).float()

    def pool(values):
        return F.avg_pool2d(
            values[None, None],
            kernel_size=patch_size,
            stride=patch_size,
        )[0, 0]

   
    coverage = pool(object_mask).double()
    density = pool(changed).double()

    salient_weight = coverage.sum().item()
    background_weight = (1 - coverage).sum().item()

    sp = (
        (coverage * density).sum().item() / salient_weight
        if salient_weight > 0 else float("nan")
    )
    sb = (
        ((1 - coverage) * density).sum().item() / background_weight
        if background_weight > 0 else float("nan")
    )

    if salient_weight == 0 or background_weight == 0:
        ratio = float("nan")
    elif sb == 0:
        ratio = float("inf") if sp > 0 else float("nan")
    else:
        ratio = sp / sb

    return {
        "S_P_soft": sp,
        "S_B_soft": sb,
        "S_PB_soft": ratio,
        "n_changed_pixels": int(changed.sum().item()),
        "object_coverage": coverage.float().cpu(),
        "change_density": density.float().cpu(),
    }