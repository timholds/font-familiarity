import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
LABELS = np.load(REPO / "model/label_mapping.npy", allow_pickle=True).item()
# Drawn with a fallback font, so the label is wrong.
BROKEN = {"buda", "coda_caption", "dr_sugiyama", "molle", "chenla", "content", "siemreap", "khmer"}
# arm: (use every weight, share of varied layouts)
ARMS = {"regular": (False, 0), "weights": (True, 0), "regular_varied": (False, 0.5), "weights_varied": (True, 0.5)}


def load(folder):
    parts = [np.load(f) for f in sorted(Path(folder).glob("shard*.npz"))]
    image, name, weight, part = (np.concatenate([p[k] for p in parts]) for k in ("image", "name", "weight", "part"))
    keep = ~np.isin(name, list(BROKEN))
    return image[keep], np.array([LABELS[n] for n in name[keep]]), weight[keep], part[keep]


def sampling(arm, label, weight, part):
    """Probability of drawing each image. Every family gets the same total."""
    all_weights, varied = ARMS[arm]
    p = np.zeros(len(label))
    layout = {0: 1 - varied, 1: varied}
    for y in np.unique(label):
        mine = label == y
        ws = sorted(set(weight[mine]))
        base = 400 if 400 in ws else ws[0]
        share = {base: 1.0}
        if all_weights and len(ws) > 1:
            rest = [w for w in ws if w not in (base, 700)]
            share = {base: 0.4, **({700: 0.3} if 700 in ws and base != 700 else {})}
            share.update({w: 0.3 / len(rest) for w in rest})
        total = sum(share.values())
        for w, a in share.items():
            for q, b in layout.items():
                m = mine & (weight == w) & (part == q)
                if b and m.any():
                    p[m] = a / total * b / m.sum()
    return p / p.sum()
