import numpy as np, torch, matplotlib.pyplot as plt
import torch.nn.functional as F

def plot_sparse_pixels(clean_pv, adv_pv, thr=2/255, patch=14, marker_size=25,
                       mean=(0.4815, 0.4578, 0.4082), std=(0.2686, 0.2613, 0.2758),
                       save_path=None):
    m = torch.tensor(mean).view(1,3,1,1).to(clean_pv.device)
    s = torch.tensor(std).view(1,3,1,1).to(clean_pv.device)
    clean = (clean_pv.float() * s + m).clamp(0, 1)
    adv   = (adv_pv.float()  * s + m).clamp(0, 1)
    d = (adv - clean).abs().amax(1)[0]                       # [H,W]
    ys, xs = torch.nonzero(d > thr, as_tuple=True)
    vals = d[ys, xs].cpu().numpy(); ys, xs = ys.cpu().numpy(), xs.cpu().numpy()

    H, W = d.shape
    counts = F.avg_pool2d((d > thr).float()[None, None], patch)[0, 0] * patch**2
    counts = counts.cpu().numpy()                            # changed pixels per patch

    img = clean[0].permute(1,2,0).cpu().numpy()
    adv_img = adv[0].permute(1,2,0).cpu().numpy()

    fig, ax = plt.subplots(1, 4, figsize=(22, 5.5))
    ax[0].imshow(img); ax[0].set_title("Clean")
    ax[1].imshow(adv_img); ax[1].set_title("Adversarial")

    ax[2].imshow(img)
    sc = ax[2].scatter(xs, ys, c=vals, cmap="autumn_r", s=marker_size,
                       edgecolors="cyan", linewidths=0.6)
    ax[2].set_title(f"Changed pixels: {len(xs)} ({100*len(xs)/(H*W):.3f}%)")
    plt.colorbar(sc, ax=ax[2], fraction=0.046, label="|diff|")

    im = ax[3].imshow(counts, cmap="magma")
    ax[3].set_title(f"Changed pixels per {patch}x{patch} patch")
    plt.colorbar(im, ax=ax[3], fraction=0.046)

    for a in ax: a.axis("off")
    plt.tight_layout()
    if save_path: plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    return dict(xs=xs, ys=ys, vals=vals, patch_counts=counts)