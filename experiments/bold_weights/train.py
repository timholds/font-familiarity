"""Continue training the older model on one data mix. From scratch it learned nothing on varied layouts.

python train.py RENDERS OUT ARM EPOCHS
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import REPO, load, sampling
from ml.font_model import SimpleCNN

folder, out, arm, epochs = sys.argv[1], Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
BATCH, LR = 256, 5e-4
torch.manual_seed(0)
image, label, weight, part = load(folder)
p = sampling(arm, label, weight, part)
used = p > 0
X = torch.from_numpy(image[used]).to("mps")
Y = torch.from_numpy(label[used]).to("mps")
p = torch.from_numpy(p[used])
del image
families = len(np.unique(label))
steps = families * 512 // BATCH
model = SimpleCNN(707, embedding_dim=512, initial_channels=32)
model.load_state_dict(torch.load(REPO / "model/fontCNN_BS64-ED512-IC32.pt", map_location="cpu", weights_only=False)["model_state_dict"])
model.to("mps")
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps * epochs, pct_start=0.05)
print(arm, "images", len(X), "families", families, "steps/epoch", steps, flush=True)
cdf = p.cumsum(0)
for epoch in range(epochs):
    t0, loss_sum, right = time.time(), 0, 0
    order = torch.searchsorted(cdf, torch.rand(steps * BATCH, dtype=torch.float64) * cdf[-1]).clamp(max=len(p) - 1).to("mps")
    for i in range(steps):
        j = order[i * BATCH:(i + 1) * BATCH]
        logits = model(X[j].float()[:, None] / 255)
        loss = F.cross_entropy(logits, Y[j])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        loss_sum += loss.detach()
        right += (logits.argmax(1) == Y[j]).sum()
    print(f"{arm} epoch {epoch + 1}/{epochs} loss {loss_sum.item() / steps:.3f} acc {100 * right.item() / (steps * BATCH):.1f} {time.time() - t0:.0f}s", flush=True)
    torch.save({"model_state_dict": model.state_dict(), "arm": arm, "epoch": epoch + 1}, out / f"{arm}.pt")
model.eval()
total = torch.zeros(707, 512, device="mps")
with torch.no_grad():
    for i in range(400):
        j = torch.searchsorted(cdf, torch.rand(1024, dtype=torch.float64) * cdf[-1]).clamp(max=len(p) - 1).to("mps")
        total.index_add_(0, Y[j], F.normalize(model.get_embedding(X[j].float()[:, None] / 255), dim=1))
np.save(out / f"{arm}_prototypes.npy", F.normalize(total, dim=1).cpu().numpy())
print("done", arm, flush=True)
