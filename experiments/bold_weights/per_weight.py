"""One stored embedding per family and weight, instead of one per family. python per_weight.py RENDERS MODELS"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data import ARMS, LABELS, REPO, load
from ml.font_model import SimpleCNN

folder, models = sys.argv[1], Path(sys.argv[2])
REAL = REPO / "data/real-test-set"
image, label, weight, part = load(folder)
items = [m for m in json.load(open(REAL / "manifest.json")) if m["split"] == "test"]
real = np.stack([np.asarray(Image.open(REAL / m["subset"] / m["file"]).convert("L").resize((64, 64), Image.BILINEAR)) for m in items])
real_y = np.array([LABELS[m["cls"]] for m in items])
real_w = np.array([int(m["weight"]) for m in items])
subset = np.array([m["subset"] for m in items])
styles = label * 1000 + weight
both = [y for y in np.unique(label) if {400, 700} <= set(weight[label == y])]


def embed(model, x):
    with torch.no_grad():
        return np.concatenate([torch.nn.functional.normalize(model.get_embedding(
            torch.from_numpy(x[i:i + 1024]).float()[:, None].to("mps") / 255), dim=1).cpu().numpy() for i in range(0, len(x), 1024)])


for arm in ["old", *ARMS]:
    old = arm == "old"
    varied = not old and ARMS[arm][1]
    model = SimpleCNN(707, embedding_dim=512, initial_channels=32)
    model.load_state_dict(torch.load(REPO / "model/fontCNN_BS64-ED512-IC32.pt" if old else models / f"{arm}.pt", map_location="cpu", weights_only=False)["model_state_dict"])
    model.eval().to("mps")
    keys, protos = np.unique(styles), []
    for s in keys:
        e = [embed(model, image[(styles == s) & (part == q)][:64]).mean(0) for q in ((0, 1) if varied else (0,))]
        protos.append(np.mean(e, 0) / np.linalg.norm(np.mean(e, 0)))
    protos, owner = np.stack(protos), keys // 1000
    one = np.load(REPO / "model/class_embeddings_512.npy" if old else models / f"{arm}_prototypes.npy")
    base = np.array([k % 1000 == (400 if y * 1000 + 400 in keys else keys[owner == y][0] % 1000) for k, y in zip(keys, owner)])

    def report(tag, x, y):
        e = embed(model, x)
        q = np.full((len(x), 707), -1.0, np.float32)
        fresh = q.copy()
        s = e @ protos.T
        for k in np.unique(owner):
            q[:, k] = s[:, owner == k].max(1)
            fresh[:, k] = s[:, (owner == k) & base][:, 0]
        line = [f"{arm:15} {tag:18} n={len(x):5}"]
        for name, z in (("one per family", e @ one.T), ("regular renders only", fresh), ("one per weight", q)):
            r = (z > z[np.arange(len(y)), y][:, None]).sum(1)
            line.append(f"{name} {100 * (r == 0).mean():5.1f}/{100 * (r < 5).mean():5.1f}")
        print("  ".join(line), flush=True)

    for q, layout in ((2, "standard"), (3, "varied")):
        for tag, w in (("regular", 400), ("bold", 700)):
            m = (part == q) & np.isin(label, both) & (weight == w)
            report(f"{layout} {tag}", image[m], label[m])
    for s in ("real", "composed"):
        for tag, m in (("regular", real_w <= 500), ("bold", real_w >= 600)):
            m = m & (subset == s)
            report(f"{s} {tag}", real[m], real_y[m])
