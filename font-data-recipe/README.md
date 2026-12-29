# Font data recipe

The settings behind the tuned font renders and the production training run, without the bulky images.
Written 2026-12-28. Machine-readable copy: `settings.json`.

Labels: **recorded** = written down in W&B, git or project notes. **code** = the value in the committed code at that date; nobody logged that the render used it. **measured** = read from images. **unknown** = no evidence found.

## The short version

- The production model comes from W&B run `tet9vnyn` (Alienware training box, 2025-08-18), trained on `dataset-384-spc4000-rect`.
- No tuned renders were found on the Mac this was written on. The December 2024 folders there are plain black-on-white browser screenshots from before the tuning.
- The last committed renderer change (`9a52993`, 2025-05-07, "v5 dataset generation attempt, color prob .2 background prob .2") is the best available starting point. The training run used commit `2a0600f`, which has the same renderer; check that commit out to get the matching code and inputs.

## Render settings by dataset version

| | Dec 2024 512px | Dec 2024 256px | v3: 384-spc1000 | v4: 384-spc2000 | v5 rect: 384-spc3000-rect, 384-spc4000-rect |
|---|---|---|---|---|---|
| Source of values | measured + code | measured + code `37f4570` | recorded in PROJECT_NOTES + code `92d57a0` | recorded in PROJECT_NOTES + code `0c37710` | code `9a52993`; render command **unknown** |
| Renderer | Chrome screenshot | Chrome screenshot | PIL | PIL | PIL |
| Image size | 512x512 (measured) | 256x256 (measured) | 384x384 | 384x384 | 384x192 |
| Format | RGB PNG (measured) | grayscale JPEG (measured), q10 | RGB JPEG q90 | RGB JPEG q90 | RGB JPEG q90 |
| Font size, px | 24 | 16 | 16 to 80 | 24 to 70 | 18 to 60 |
| Line height | 1.5 (36px pitch, measured) | 1.5 (24px pitch, measured) | 0.7 to 1.7 | 0.7 to 1.4 | 0.8 to 1.2 |
| Characters sent to the renderer | fills the frame | fills the frame | 100 | 150 | 150; large sizes run off the bottom edge |
| Text file | lorem_ipsum.txt | lorem_ipsum.txt | lorem_ipsum_zipf.txt (pipeline default) | same | same |
| Custom colour probability | 0 (measured) | 0 (measured) | 0 | 0.3 | 0.2 per commit message; `run_pipeline.py` still defaults to 0.3 |
| Background photo probability | 0 (measured) | 0 (measured) | 0.25 | 0.2 pipeline default | 0.2 |
| Rotation | none | none | 30%, up to 5 degrees | 30%, up to 4 degrees | off |
| Noise | none | none | 20%, sigma 5 to 15 | same | off |
| Brightness/contrast | none | none | 30%, 0.8 to 1.2 | same | off |
| Text start (top) | scrolled | scrolled | 1/4 down | 1/4 down | near the top |
| Images per font | 1,000 | 1,000 | 1,000 | 2,000 | 3,000 / 4,000 (recorded) |
| Fonts | 707 | 707 | 700k images per notes | 699 (recorded) | 699 (recorded) |

- `dataset-384-spc3000` (v0.5) was v3 and v4 merged (PROJECT_NOTES).
- Text wraps at 90% of the image width and is centred. Two-colour images need a luminance gap over 125. Background photos do not: black text on a dark photo is possible, and PROJECT_NOTES blames that for most images where CRAFT found nothing.
- Train/test split 90/10, seed 42, stratified by font.
- **Unknown:** whether spc4000-rect was rendered in one go or merged, and with which exact flags.

### Configured but with no effect on the pixels

Tested by rendering the same text twice with the committed v5 renderer:

- **Font weight** (100 vs 900) and **letter spacing** (-0.1 vs 0.6) give identical images. Each font is one file, preferring a name containing "regular", at natural spacing.
- **Transform probability** (0.15 vs 1.0) gives identical images in v5: every augmentation is commented out.
- **Albumentations patch augmentations** (brightness, gamma, blur) are defined in `ml/dataset.py` at the training commit but never called, so that code trains without them.

## Production training run (all recorded in W&B unless marked)

| Setting | Value |
|---|---|
| Commit | `2a0600f`, no diff patch saved. Three line numbers in the crash traceback match the committed `train.py`; edits elsewhere cannot be ruled out |
| Data | 2,516,400 train / 279,600 test; 97.47% / 97.46% had usable CRAFT boxes |
| Batch size / epochs | 32 / 20 planned, stopped by hand during epoch 12 |
| Learning rate | 1e-5, AdamW, weight decay 0.02 |
| Schedule | 4 warmup epochs from 0.1x, then cosine to 1e-6 (floor and start factor: code) |
| Loss | cross-entropy + 0.3 x category contrastive (temperature 0.7: code) |
| Model | character CNN, 64px patches, 16 initial channels, embedding 512, 8 attention heads, 3.28M parameters |
| Dropout | none: it was added to the code in September 2025, after this run |
| Characters used | first 50 patches per image |
| Padding | **0 / 0**, plus random jitter (std 0.05 of box size) on training images only (jitter: code) |
| Gradient clip / seed | 1.0 / 1 (code) |
| CRAFT box extraction | text 0.8, link 1.0, low_text 0.4, canvas 1280, magnification 1.5, no fixed padding (code; the actual extraction run was not logged) |
| Patch scaling | greyscale 0 to 255, not divided by 255, on a black 64x64 canvas (code) |
| Test accuracy | 97.25% at epoch 10 (the deployed filename says epoch 10), 97.43% at epoch 11 |

### Padding: the filename is misleading

The production filename says `PX0.05-PY0.15`, but the run trained with 0/0. `train.py` never passes its padding to `get_model_path`, so the filename always shows that function's defaults. The embedding script and the website read padding back out of the filename, so they use 0.05/0.15. The website code also uses a CRAFT link threshold of 1.9, against 1.0 in the extraction code. Both are train/serve mismatches worth fixing before judging a new dataset by the website's results.

### Other runs on the rect data

| Run | Data | Differences from production | Best logged test accuracy |
|---|---|---|---|
| `oqjxkkyo` | spc4000-rect | contrastive 0.1, weight decay 0.005 | 97.44% (epoch 12) |
| `3precbzd` | spc3000-rect | lr 5e-5, wd 0.005, 16 heads, contrastive 0.1, patch cap 100 by code default | 97.71% (epoch 5) |
| `vy3zacxl` | spc4000-rect | embedding 128, 4 heads, contrastive 0.1 | 96.24% (epoch 10) |

These accuracies are on synthetic held-out images from the same renderer, so they do not say which works best on real photos.

## Starting command for the next dataset

Reconstructed from the code, not a recovered command. Changed on 2026-12-29 to use current google/fonts files and new output folders, so that it does not write into the existing dataset. Run from the repo root on `main`, with `google-fonts/` and `backgrounds/` in place:

```bash
python run_pipeline.py --font_file data_generation/dataset_fonts.txt --fonts_dir google-fonts --samples_per_class 4000 --image_resolution 384 --background_probability 0.2 --color_probability 0.2 --font_images_dir data/font-images-384-spc4000-rect-gf2026 --dataset_dir data/dataset-384-spc4000-rect-gf2026
```

The training arguments are in `training-run-tet9vnyn/metadata.json`.

For the next dataset, fonts come from google/fonts at a fixed commit: run `python data_generation/download_google_fonts.py` first. The fonts behind the existing data are believed to be mostly the keras-ocr v0.8.4 release. Backgrounds come from that release; URLs and checksums are in `data_generation/data_generation_utils.py`. Only the image rendering step was test-run, with two stand-in system fonts and no backgrounds. CRAFT and training were not run.

## Reference images

`reference-images/` has one December 2024 256px render per font (sample 100), as exact copies. Three tuned v3 renders, all ABeeZee, are in `assets/v3_abeezee_sample_000*.jpg`.

Left out to keep the repo small, but kept in the local copy of this folder on the Mac: two more 256px samples and one 512px sample per font.

Use the December images to check letter shapes, not layout or colour.
Some are the wrong font. In the 512px set, 19 fonts have an identical sample 0, which points to a browser fallback font: atomic_age, aubrey, audiowide, autour_one, average, black_ops_one, buda, cardo, coda_caption, crafty_girls, federo, finger_paint, fira_mono, fira_sans, julee, molle, tangerine, uncial_antiqua, warnes. In the 256px set: buda, coda_caption, dr_sugiyama, molle. A few Khmer fonts also match each other, possibly because they share Latin letters.

The 699 tuned fonts are the 707 minus these eight, which had no matching font file: droid_sans, droid_sans_mono, droid_serif, monofett, mr_bedfort, mrs_saint_delafield, siemreap, stalemate.

## Still to retrieve from the Alienware box

In `~/code/font-familiarity` unless noted:

1. `git status`, `git diff`, `git stash list` and unpushed branches, to settle whether production code was uncommitted.
2. Shell history lines for `run_pipeline.py`, `create_font_pil_images.py`, `craft_preextract.py`, `merge_h5.py`: the exact render command.
3. `dataset_info.txt` in the rendered image folder (location unknown): it records date, text file, colour and background settings.
4. From `data/dataset-384-spc4000-rect/`: `label_mapping.npy`, and a few hundred images plus their boxes from `test.h5` and `test_craft_boxes.h5`. The full files are not needed for the recipe.
5. From `data/dataset-384-spc4000-rect/fontCNN-BS32-ED512-IC16-PS64-NH8-PX0.05-PY0.15/`: `checkpoint_epoch_10.pt`, `checkpoint_epoch_11.pt`, and the class embeddings `.npy`.
6. `data/font_class_to_category.json`: needed for the contrastive loss and not in git. `ml/parse_font_metadata.py` can rebuild it if the fonts folder has `METADATA.pb` files.
7. `fonts/` and `backgrounds/`, or just file lists with checksums to compare with the keras-ocr downloads.

The other box, the Precision, trained on `data/dataset-384-spc3000-rect/`, so it may hold a sibling of the production data and the render command too.
