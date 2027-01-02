# Matching bold inputs

Experiment, 2026-12-31. Does adding font weights to the training renders fix matching on bold text? Nothing here touches the site or the main pipeline.

**This is the older model** (`fontCNN_BS64-ED512-IC32`, whole image squashed to 64x64). The production weights were not available, and production reads character crops, so expect the direction to carry over but not the numbers.

## Answer

Bold matching can be fixed for text laid out like the training images, but mostly by storing one embedding per weight, not by adding weights to training. Bold top-1 with one embedding per family and weight:

- Original model, no retraining: 72.5% (1.1% with the stored embeddings it shipped with).
- Retrained on regular weight only: 83.8%.
- Retrained on every weight: 87.2%.

So training on every weight is worth 3.4 points (95% interval 2.3 to 4.6, families resampled, one training seed). Without per-weight embeddings it is not enough: a single average per family gives 66.9% on bold and drops regular to 74.4%.

An earlier version of this page said both changes were needed. It had not scored the regular-only models with per-weight embeddings.

Weight variation alone does nothing for real screenshots (0%, either way of storing embeddings). Varying size, colour, spacing and text length moves them off zero, to about 2-6%.

## Setup

- 694 families, 1,276 family-weight pairs, 882,560 Chromium renders. Two layouts: `standard` (16px lorem on white, as in the original data) and `varied`.
- Four data mixes, same network, 512 draws per family per epoch, 20 epochs, all continuing from the older model's weights. A test from random weights at learning rate 1e-3 learned nothing on the varied mix in one epoch.
- In the weight mixes, a family with several weights is drawn 40% regular, 30% bold, 30% other.
- **Sampler bug, fixed after these runs.** Those shares summed to 0.7 when a family had no bold or no other weight, such as [400, 700], so 86 of 694 families (76 of the 180 scored) were drawn about 30% less often than the rest in the two weight mixes. `data.py` now normalises the shares. Every number here used the old sampling; nothing was retrained.
- Synthetic scores are on the 180 families with both regular and bold.
- The standard layout's text is not fully held out: about 42% of its 50-word windows also appear word for word in the training part of `data_generation/lorem_ipsum.txt`, which repeats itself. The effect on the scores was not measured.

## Results

Top-1 / top-5 percent by embedding match. "Stored" is one embedding per family: the original file for the old model, and an average over the training mix for the others. "Regular renders" is one per family from up to 64 new regular-weight renders per layout used. "Per weight" is one per family and weight from the same kind of renders.

Standard layout, 2,880 images each:

| Model | Regular: stored | Regular: regular renders | Regular: per weight | Bold: stored | Bold: regular renders | Bold: per weight |
|---|---|---|---|---|---|---|
| Old, no retraining | 22.5 / 50.2 | 76.0 / 89.4 | 72.5 / 88.1 | 1.1 / 1.9 | 1.0 / 2.1 | 72.5 / 88.0 |
| Regular only | 87.7 / 95.0 | 87.7 / 94.9 | 86.2 / 94.1 | 1.7 / 3.4 | 1.7 / 3.5 | 83.8 / 94.9 |
| All weights | 74.4 / 91.2 | 88.2 / 94.7 | 87.3 / 94.4 | 66.9 / 91.5 | 8.4 / 25.0 | 87.2 / 94.6 |
| Regular + varied | 82.5 / 94.0 | 83.9 / 94.5 | 81.0 / 93.4 | 1.9 / 5.7 | 1.9 / 5.4 | 80.3 / 95.2 |
| All weights + varied | 53.1 / 83.7 | 82.8 / 93.2 | 81.4 / 92.7 | 50.2 / 87.9 | 9.0 / 26.9 | 84.3 / 94.4 |

Other images, test split for real and composed:

| Images | n | Old: stored | Regular + varied: stored | Regular + varied: per weight | All weights + varied: stored | All weights + varied: per weight |
|---|---|---|---|---|---|---|
| Varied, regular | 2,880 | 0.0 / 0.1 | 11.5 / 34.6 | 11.6 / 35.0 | 9.4 / 30.7 | 10.6 / 33.4 |
| Varied, bold | 2,880 | 0.0 / 0.1 | 2.5 / 10.5 | 10.6 / 33.3 | 8.8 / 26.1 | 13.1 / 36.1 |
| Real, weight up to 500 | 142 | 0.0 / 0.0 | 4.2 / 16.9 | 5.6 / 19.0 | 3.5 / 14.1 | 2.8 / 14.1 |
| Real, weight 600 and up | 106 | 0.0 / 0.0 | 3.8 / 8.5 | 5.7 / 17.9 | 1.9 / 9.4 | 3.8 / 15.1 |
| Composed, regular | 412 | 0.5 / 1.7 | 17.2 / 38.8 | 15.8 / 37.6 | 16.5 / 36.4 | 13.1 / 37.6 |
| Composed, bold | 129 | 0.0 / 2.3 | 12.4 / 34.1 | 11.6 / 35.7 | 14.7 / 32.6 | 13.2 / 31.8 |

- The old model's 22.5% on regular is mostly a mismatch between its stored embeddings and these renders: new embeddings alone take it to 76.0%.
- Extra training on regular weight alone also helps bold, by 11.3 points with per-weight embeddings (72.5% to 83.8%).
- On real images, differences between the varied mixes are noise: 95% intervals with stored embeddings are about 1-7%. This run cannot say whether weights help real bold text.
- The earlier 30% / 1% baseline averaged four renders per family; 22.5% / 1.1% is per image.
- One training seed per mix.

## Rerun

Needs torch, torchvision, numpy, pillow, playwright, and `https://fonts.google.com/metadata/fonts` saved as `meta.json`. Scripts run on an Apple GPU only (`mps` is hard-coded).

Not in the repo, and needed at these paths:

- `model/fontCNN_BS64-ED512-IC32.pt`, `model/class_embeddings_512.npy` and `model/label_mapping.npy`, from the older model
- `data/real-test-set`, for scoring
- `/usr/share/dict/words`, for the varied text

```
python render.py RENDERS meta.json SHARD SHARDS   # 7 shards in parallel took about 20 minutes
python train.py RENDERS MODELS ARM 20             # about 25 minutes per arm on an M2 Max
python score.py RENDERS MODELS
python per_weight.py RENDERS MODELS
```
