#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Capture per-step SupCon loss traces of the frozen XLS-R SupCon probe.

Reproduces add_llm/baselines/ssl_frozen_baseline.py::supcon_head step by step
(prior audit verified this loop is bit-identical to the repo function) and
additionally records the per-step contrastive loss for seeds 101/202/303 to
add_llm/output/ssl_baselines/train_loss_wav2vec2-xls-r-300m.npz.

CPU-only; about 40-60 s of training per seed.
"""
import os
import sys
import time

import numpy as np
import torch

ROOT = "/mnt/luoyingfeng/lhy/icassp"
sys.path.insert(0, ROOT)
import importlib.util

spec = importlib.util.spec_from_file_location(
    "sfb", os.path.join(ROOT, "add_llm", "baselines", "ssl_frozen_baseline.py"))
sfb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sfb)

OUT = os.path.join(ROOT, "add_llm", "output", "ssl_baselines")
TAG = "wav2vec2-xls-r-300m"


def train_with_loss(X, y, seed):
    """Same loop as sfb.supcon_head, recording the per-step loss."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    D = X.shape[1]
    head = torch.nn.Sequential(
        torch.nn.Linear(D, 256), torch.nn.ReLU(), torch.nn.Linear(256, 128))
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    real_idx = np.where(y == 0)[0]
    fake_idx = np.where(y == 1)[0]
    tau = 0.1
    steps = 6 * (len(y) // 8)
    losses = np.empty(steps, dtype=np.float64)
    Xt = torch.FloatTensor(X)
    for st in range(steps):
        idx = np.concatenate([rng.choice(real_idx, 4, replace=True),
                              rng.choice(fake_idx, 4, replace=True)])
        z = torch.nn.functional.normalize(head(Xt[idx]), dim=1)
        sim = z @ z.T / tau
        diag = torch.eye(8, dtype=torch.bool)
        denom = torch.logsumexp(sim.masked_fill(diag, float("-inf")), dim=1)
        same_class = torch.FloatTensor(
            [(i // 4 == j // 4) and i != j for i in range(8) for j in range(8)]
        ).view(8, 8).bool()
        pos = sim.masked_fill(~same_class, float("-inf"))
        num = torch.logsumexp(pos, dim=1)
        loss = (denom - num).mean()
        losses[st] = float(loss.item())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return losses


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    print("[capture] torch {} numpy {} threads {}".format(
        torch.__version__, np.__version__, torch.get_num_threads()), flush=True)
    d_tr = np.load(os.path.join(OUT, "feats_{}_train.npz".format(TAG)))
    y_tr = sfb.labels_for(d_tr["path"], "train")
    X_tr = d_tr["emb"].astype(np.float32)
    print("[capture] X_tr {} y_tr {} n_fake={} ln(7/3)={:.6f}".format(
        X_tr.shape, y_tr.shape, int((y_tr == 1).sum()), float(np.log(7.0 / 3.0))),
        flush=True)

    out = {}
    for seed in (101, 202, 303):
        t1 = time.time()
        losses = train_with_loss(X_tr, y_tr, seed)
        out["seed{}".format(seed)] = losses
        print("[capture] seed{} trained in {:.0f}s loss {:.5f} -> min {:.5f} "
              "@{} -> final {:.5f}".format(
                  seed, time.time() - t1, losses[0], losses.min(),
                  int(losses.argmin()), losses[-1]), flush=True)
        if seed == 202:
            # cross-check against the prior audit's checkpoint log
            for st in (0, 2000, 4000, 8000, 16000):
                print("  [check] seed202 step{} = {:.5f}".format(
                    st, losses[st]), flush=True)

    out["steps"] = np.arange(len(out["seed101"]))
    dst = os.path.join(OUT, "train_loss_{}.npz".format(TAG))
    np.savez(dst, **out)
    print("[capture] saved {} in {:.0f}s".format(dst, time.time() - t0),
          flush=True)


if __name__ == "__main__":
    main()