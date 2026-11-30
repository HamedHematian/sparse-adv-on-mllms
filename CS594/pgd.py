import time
import torch
import torch.nn.functional as F
import math
import torch


class SparseAttack:
    def __init__(self, model, method="pgd", eps=2/255, alpha=0.5/255, steps=10,
                 l1_coef=0.0, l2_coef=0.0, feature_coef=0.0, layers=None,
                 region_weight=None, targeted=True,
                 mean=(0.4815, 0.4578, 0.4082), std=(0.2686, 0.2613, 0.2758),
                 thr=1/255):
        self.model, self.method = model, method
        self.eps, self.alpha, self.steps = eps, alpha, steps
        self.l1 = l1_coef
        self.l2 = l2_coef
        self.fc = feature_coef
        self.layers = layers         
        self.rw, self.targeted = region_weight, targeted
        self.mean, self.std, self.thr = mean, std, thr

    def _forward(self, pv, ids, mask, labels, extra, hidden):
        return self.model(**extra, input_ids=ids, attention_mask=mask, pixel_values=pv,
                          labels=labels, output_hidden_states=hidden, use_cache=False)

    def __call__(self, inputs, target_ids=None, region_pixels=None, text_span=None):
        m = self.model
        was_training = m.training
        params = list(m.parameters())
        old_flags = [p.requires_grad for p in params]
        for p in params:
            p.requires_grad_(False)
        m.eval()
        try:
            return self.attack(inputs, target_ids, region_pixels, text_span)
        finally:
            for p, flag in zip(params, old_flags):
                p.requires_grad_(flag)
            m.train(was_training)

    def attack(self, inputs, target_ids, region_pixels, text_span):
        m = self.model
        dev = inputs["pixel_values"].device
        dtype = inputs["pixel_values"].dtype
        mean = torch.tensor(self.mean, device=dev).view(1, 3, 1, 1)
        std = torch.tensor(self.std, device=dev).view(1, 3, 1, 1)
        x0 = inputs["pixel_values"].float() * std + mean
        H, W = x0.shape[-2:]

        w = torch.ones(1, 1, H, W, device=dev)
        if region_pixels is not None and self.rw is not None:
            rc = torch.as_tensor(region_pixels, device=dev).long()
            w[0, 0, rc[:, 0], rc[:, 1]] = self.rw

        lo = torch.clamp(-x0, min=-self.eps)
        hi = torch.clamp(1 - x0, max=self.eps)
        clip = lambda d: torch.max(torch.min(d, hi), lo)

        extra = {k: v for k, v in inputs.items()
                 if k not in ("input_ids", "attention_mask", "pixel_values")}
        ids = inputs["input_ids"]
        mask = inputs.get("attention_mask", torch.ones_like(ids))
        use_feat = self.fc > 0

        with torch.no_grad():
            clean = self._forward(inputs["pixel_values"], ids, mask, None, extra, use_feat)
            if target_ids is None:
                target_ids = clean.logits[:, -1].argmax(-1, keepdim=True)
            target_ids = torch.as_tensor(target_ids, device=dev).reshape(1, -1).to(ids.dtype)
            if use_feat:
                a, b = text_span
                l0, l1 = self.layers
                ref = [clean.hidden_states[l][:, a:b].float() for l in range(l0, l1 + 1)]
            del clean

        full_ids = torch.cat([ids, target_ids], 1)
        full_mask = torch.cat([mask, torch.ones_like(target_ids)], 1)
        labels = torch.full_like(full_ids, -100)
        labels[:, ids.shape[1]:] = target_ids
        sign = 1.0 if self.targeted else -1.0

        d = clip(torch.zeros_like(x0)).requires_grad_(True)
        y, t = d.detach().clone(), 1.0
        opt = torch.optim.Adam([d], lr=self.alpha) if self.method == "adam" else None
        thresh = self.alpha * self.l1 * w
        use_total = self.method in ("pgd", "subgrad", "subgrad_dim")

        for i in range(self.steps):
            p = y.clone().requires_grad_(True) if self.method == "fista" else d
            pv = (((x0 + p).clamp(0, 1) - mean) / std).to(dtype)
            out = self._forward(pv, full_ids, full_mask, labels, extra, use_feat)

            smooth = sign * out.loss.float() + self.l2 * p.norm()
            if use_feat:
                dist = torch.stack([
                    ((out.hidden_states[l][:, a:b].float() - r) ** 2).mean()
                    / (r ** 2).mean().add(1e-8)
                    for l, r in zip(range(l0, l1 + 1), ref)
                ]).mean()
                smooth = smooth - self.fc * dist
            total = smooth + self.l1 * (w * p.abs()).sum()

            g, = torch.autograd.grad(total if use_total else smooth, p)
            if not torch.isfinite(g).all():
                raise RuntimeError(f"Nonfinite gradient at step {i + 1}")

            with torch.no_grad():
                soft = lambda z: z.sign() * (z.abs() - thresh).clamp_min(0)
                if self.method == "pgd":
                    d.copy_(clip(d - self.alpha * g.sign()))
                elif self.method == "subgrad":
                    d.copy_(clip(d - self.alpha * g))
                elif self.method == "ista":
                    d.copy_(clip(soft(d - self.alpha * g)))
                elif self.method == "fista":
                    prev = d.clone()
                    d.copy_(clip(soft(p.detach() - self.alpha * g)))
                    t_new = (1 + math.sqrt(1 + 4 * t * t)) / 2
                    y = clip(d + (t - 1) / t_new * (d - prev))
                    t = t_new
                else:
                    raise ValueError(self.method)

        adv = (x0 + d.detach()).clamp(0, 1)
        return ((adv - mean) / std).to(dtype)



