# Matching bold inputs

Experiment, 2026-12-31. Does adding font weights to the training renders fix matching on bold text? Nothing here touches the site or the main pipeline.

**This is the older model** (`fontCNN_BS64-ED512-IC32`, whole image squashed to 64x64). The production weights were not available, and production reads character crops, so expect the direction to carry over but not the numbers.

## Answer

Yes, for text laid out like the training images: bold goes from 1.1% to 87.2% top-1, level with regular. It needs two changes together:

1. Train on every weight.
2. Store one embedding per family and weight, not one per family. With a single average, bold reaches only 66.9% and regular drops to 74.4%.

Weight variation alone does nothing for real screenshots (0%). Varying size, colour, spacing and text length moves them off zero, to about 3-4%.

## Setup

- 694 families, 1,276 family-weight pairs, 882,560 Chromium renders. Two layouts: `standard` (16px lorem on white, as in the original data) and `varied`.
- Four data mixes, same network, 512 draws per family per epoch, 20 epochs, all continuing from the older model's weights. A test from random weights at learning rate 1e-3 learned nothing on the varied mix in one epoch.
- In the weight mixes, a family with several weights is drawn 40% regular, 30% bold, 30% other.
- Synthetic scores use held-out text, on the 180 families with both regular and bold.

## Results

Top-1 percent by embedding match, one embedding per family unless stated.

| Images | n | Old | Regular only | All weights | All weights, one embedding per weight |
|---|---|---|---|---|---|
| Standard, regular | 2,880 | 22.5 | 87.7 | 74.4 | 87.3 |
| Standard, bold | 2,880 | 1.1 | 1.7 | 66.9 | 87.2 |

| Images (test split) | n | Old | Regular + varied | All weights + varied | Same, one embedding per weight |
|---|---|---|---|---|---|
| Real, weight up to 500 | 142 | 0 | 4.2 | 3.5 | 2.8 |
| Real, weight 600 and up | 106 | 0 | 3.8 | 1.9 | 3.8 |
| Composed, regular | 412 | 0.5 | 17.2 | 16.5 | 13.1 |
| Composed, bold | 129 | 0 | 12.4 | 14.7 | 13.2 |

- "Regular only" is the control: the same extra training on fresh renders leaves bold at 1.7%, so the gain comes from the weights.
- On real images, differences between the varied mixes are noise: 95% intervals are about 1-7%. This run cannot say whether weights help real bold text.
- The earlier 30% / 1% baseline averaged four renders per family; 22.5% / 1.1% is per image.
- One training seed per mix.

## Rerun

Needs torch, torchvision, numpy, pillow, playwright, and `https://fonts.google.com/metadata/fonts` saved as `meta.json`.

    python render.py RENDERS meta.json SHARD SHARDS   # 7 shards in parallel took about 20 minutes
    python train.py RENDERS MODELS ARM 20             # about 25 minutes per arm on an M2 Max
    python score.py RENDERS MODELS
    python per_weight.py RENDERS MODELS
