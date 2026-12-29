"""Train the vision, state and gated-fusion detectors on local aligned recordings."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import models
from .dataset import eligible, labels, read_manifest
from .inference import as_tensor, motion

def split_data(cache, records):
    m_list, v_list, targets = [], [], []
    for row in records:
        if row["split"] != "train":
            continue
        folder = cache / row["id"]
        t, pose, rgb = (np.load(folder / (name+".npy"), allow_pickle=False) for name in ("time","pose","rgb"))
        starts, centers = eligible(t, row)
        if not len(starts):
            continue
        indices = torch.as_tensor(starts)[:,None] + torch.arange(20)
        m_list.append(motion(models, as_tensor(pose,len(t),6), indices))
        v_list.append(as_tensor(rgb,len(t),512)[indices])
        targets.append(torch.from_numpy(labels(centers,row["events"])))
    if not targets:
        raise ValueError("No eligible training windows")
    return torch.cat(m_list), torch.cat(v_list), torch.cat(targets)

def fit(mode, x, y, seed, epochs, dest):
    torch.manual_seed(seed)
    model = {"A": lambda: models.Net(0,"vision"), "B": lambda: models.Detector("motion","GRU"), "C": lambda: models.Net(26,"gate")}[mode]()
    positives = float(y.sum())
    if positives == 0 or positives == len(y):
        raise ValueError("Training requires positive and negative windows")
    ratio = (len(y)-positives)/positives
    std, mean = torch.std_mean(x, dim=(0,1))
    std = std.clamp_min(1e-5)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    for epoch in range(epochs):
        losses = []
        for ids in torch.randperm(len(y)).split(128):
            opt.zero_grad()
            scores = model(((x[ids]-mean)/std).clamp(-8,8))
            loss = (F.binary_cross_entropy_with_logits(scores,y[ids],reduction="none")*(1+y[ids]*(ratio-1))).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2)
            opt.step()
            losses.append(loss.item())
        print(f"{mode} epoch {epoch+1}/{epochs}: loss={sum(losses)/len(losses):.5f}")
    with (dest/(mode+".pt")).open("xb") as stream:
        torch.save(dict(weights=model.state_dict(),mean=mean,std=std,seed=seed),stream)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=10)
    args = p.parse_args()
    if args.epochs < 1:
        p.error("--epochs must be positive")
    torch.set_num_threads(2)
    records = read_manifest(args.manifest)
    motion_x, vision_x, y = split_data(args.cache, records)
    args.output.mkdir(parents=True, exist_ok=False)
    for mode,x in (("A",vision_x),("B",motion_x),("C",torch.cat([motion_x,vision_x],2))):
        fit(mode,x,y,args.seed,args.epochs,args.output)

if __name__ == "__main__":
    main()
