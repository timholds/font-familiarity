"""python score.py RENDERS MODELS   (writes MODELS/results.json)"""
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
rng = np.random.default_rng(0)
image, label, weight, part = load(folder)
keep = part >= 2
image, label, weight, part = image[keep], label[keep], weight[keep], part[keep]
both = [y for y in np.unique(label) if {400, 700} <= set(weight[label == y])]
items = json.load(open(REAL / "manifest.json"))
real = np.stack([np.asarray(Image.open(REAL / m["subset"] / m["file"]).convert("L").resize((64, 64), Image.BILINEAR)) for m in items])
real_y = np.array([LABELS[m["cls"]] for m in items])
real_w = np.array([int(m["weight"]) for m in items])
subset = np.array([m["subset"] for m in items])
split = np.array([m["split"] for m in items])
url = np.array([m["url"] for m in items])


def ci(hit, group):
    _, g = np.unique(group, return_inverse=True)
    s, c = np.bincount(g, hit), np.bincount(g)
    i = rng.integers(0, len(s), (2000, len(s)))
    b = s[i].sum(1) / c[i].sum(1)
    return [round(100 * v, 1) for v in (hit.mean(), *np.percentile(b, [2.5, 97.5]))]


def ranks(model, protos, x, y):
    e, logits = [], []
    with torch.no_grad():
        for i in range(0, len(x), 1024):
            v = model.get_embedding(torch.from_numpy(x[i:i + 1024]).float()[:, None].to("mps") / 255)
            e.append(torch.nn.functional.normalize(v, dim=1).cpu().numpy())
            logits.append(model.classifier(v).cpu().numpy())
    out = {}
    for head, q in (("match", np.concatenate(e) @ protos.T), ("classifier", np.concatenate(logits))):
        out[head] = (q > q[np.arange(len(y)), y][:, None]).sum(1)
    return out


results = {"families_with_regular_and_bold": len(both)}
for arm in ["old", *ARMS]:
    path = REPO / "model/fontCNN_BS64-ED512-IC32.pt" if arm == "old" else models / f"{arm}.pt"
    if not path.exists():
        continue
    model = SimpleCNN(707, embedding_dim=512, initial_channels=32)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"])
    model.eval().to("mps")
    protos = np.load(REPO / "model/class_embeddings_512.npy" if arm == "old" else models / f"{arm}_prototypes.npy")
    res = {}
    synth, live = ranks(model, protos, image, label), ranks(model, protos, real, real_y)
    for head in ("match", "classifier"):
        r = synth[head]
        for q, layout in ((2, "standard"), (3, "varied")):
            for tag, m in {
                "regular": np.isin(label, both) & (weight == 400), "bold": np.isin(label, both) & (weight == 700),
                "all_families_regular": weight == 400, "other_weights": ~np.isin(weight, (400, 700)),
            }.items():
                m = m & (part == q)
                res[f"{head}/{layout}/{tag}"] = {"n": int(m.sum()), "top1": ci(r[m] == 0, label[m]), "top5": ci(r[m] < 5, label[m])}
        r = live[head]
        for s in ("real", "composed"):
            for tag, m in {"regular": real_w <= 500, "bold": real_w >= 600, "all": real_w > 0}.items():
                m = m & (subset == s) & (split == "test")
                res[f"{head}/{s}/{tag}"] = {"n": int(m.sum()), "top1": ci(r[m] == 0, url[m]), "top5": ci(r[m] < 5, url[m])}
    results[arm] = res
json.dump(results, open(models / "results.json", "w"), indent=1)
arms = [a for a in results if a != "families_with_regular_and_bold"]
print(results["families_with_regular_and_bold"], "families | top1 / top5 |", arms)
for k in results[arms[0]]:
    print(f"{k:42} n={results[arms[0]][k]['n']:5}", *(f"{results[a][k]['top1'][0]:5.1f}/{results[a][k]['top5'][0]:5.1f}" for a in arms))
