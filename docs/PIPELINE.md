# Free Font Finder: current pipeline

Status as of the last ML work in Sept 2025, plus the production fixes from Jan and Apr 2026.
Every claim below was checked against the code on `main` at `415e8fb`. File references are `path:line`.
Where the code and `PROJECT_NOTES.md` disagree, this doc follows the code.

**Goal:** given an image of text, return the most similar free fonts from Google Fonts (699 classes in the prod label mapping).
**Approach:** run CRAFT to detect characters, embed each character patch with a CNN, pool the patches to a font embedding, then do a cosine nearest-neighbour search over per-font prototype embeddings.

```
render text (PIL) ─▶ train.h5 / test.h5 ─▶ CRAFT pre-extract ─▶ *_craft_boxes.h5
                                                     │
          patches (64px, jittered pad, albumentations, ≤100/img)
                                                     ▼
   CharSimpleCNN ─▶ 1×MHA (8 heads) + LN ─▶ masked mean ─▶ Linear ─▶ 512-d font embedding
                                                     │                    │
                                          CE over 699 fonts     + 0.3 × category InfoNCE
                                                     ▼
                       class-mean prototypes (train split) ─▶ L2-norm ─▶ class_embeddings.npy
                                                     ▼
   upload ─▶ crop (Cropper.js) ─▶ CRAFT (online) ─▶ model ─▶ cosine top-5  (+ softmax top-5)
```

---

## 1. Synthetic data generation

There are three renderers in `data_generation/`. Only the PIL one is current.

| Script | Status | Notes |
|---|---|---|
| `create_font_images.py` | Legacy (v0.1–v0.3) | Flask renders HTML, then Selenium screenshots it. Last touched 2025-04-14. Its defaults do **not** match the v0.4 configs in the notes. |
| `create_font_pil_images.py` | **Current** (added 2025-04-21, used for v0.4 and later) | Pure PIL rendering from local TTFs, run one font at a time in batches on the training box. |
| `create_font_trdg_images.py` | Experimental | Lives on the unmerged `trdg-images` branch. Never finished. |

**PIL renderer as of now** (`create_font_pil_images.py`):
- **Image size:** `(image_resolution, image_resolution // 2)` (`:780`). With `--image_resolution 384` you get **384×192** rectangles. This changed on 2025-05-07 ("rect images"). Older datasets (v0.3/v0.4, `dataset-384-spc3000`) are 384×384 squares.
- **TextAugmentation defaults** (`:101-105`): font size U(18, 60), weight 400/700 with p=0.3, letter spacing U(-0.1, 0.6) em, line height U(0.8, 1.2).
- **CLI defaults:** `background_probability=0.2`, `color_probability=0.2`, `transform_probability=0.15` (`:768-772`). Blur, 2D/3D rotation and perspective transforms are all commented out (`:345-417`). JPEG quality is 90.
- **Fonts:** TTFs are resolved through `match_fonts.FontMatcher`, which globs `fonts/**/*.ttf`. That folder is a local google/fonts checkout and is gitignored. The font list is in `data_generation/full_fonts_list.txt` (706 names), and 699 of them survive into `available_fonts.txt` and the label mapping.

**Packing:** `prep_train_test_data.py` does a stratified split (default `--test_size 0.1`) and writes gzip-chunked `train.h5` / `test.h5` (`images`, `labels`) plus `label_mapping.npy`. The output folder name still says `npz`, but the files are h5.

**Datasets referenced:** `dataset-384-spc3000` and `dataset-384-3000spc-rect` live on local disk (`/media/timholds/hd2/`, `~/code/Font-Familiarity/data/`) and are not in git. v0.5 was v0.3 merged with v0.4, about 2.1M images (`merge_h5.py`). The Hugging Face dataset `Timholds/Fonts` is the **old 256×256 whole-image dataset** from v0.1, not the current training data.

## 2. CRAFT pre-extraction

`ml/craft_preextract.py` runs CRAFT (the `timholds/CRAFT-text-detection` fork, imported as `CRAFT`) over full images once and writes `{train,test}_craft_boxes.h5`. It resumes from a checkpoint by default.

- **Settings** (`:186-190`, `:321-322`): `use_refiner=False`, `text_threshold=0.8`, `low_text=0.4`, `link_threshold=1.9`, `canvas_size=1280`, `mag_ratio=1.5`.
- Setting `link_threshold=1.9` > 1 turns off word linking, so the boxes come out **per character**.
- At train time, images with no box of at least 5×5 px are dropped (`dataset.py:738-790`). About 2% of v0.4 was dropped, mostly dark text on dark backgrounds.

## 3. Patch dataset

`ml/dataset.py`, `CharacterFontDataset`:
- **Box padding:** the asymmetric pad is `pad_x`/`pad_y` as a fraction of box size, and the right side gets only `pad_x/3` (`:252-292`). The prod model uses `PX=0.05`, `PY=0.15`. During training the pad gets Gaussian jitter with σ=0.05 (`:492`). At eval and inference there is no jitter.
- **Patch prep:** grayscale, then an aspect-preserving resize and zero-pad to `char_size` (64 for prod) (`_normalize_patch`, `:433-461`).
- **Train augmentations:** albumentations `RandomBrightnessContrast(0.5)`, `RandomGamma(0.5)`, `GaussianBlur(3–5, 0.3)` (`:383-392`).
- **Patch cap:** `max_chars=100` (default, `train.py:518`) keeps the **first** 100 patches in CRAFT order (`:565`), not a random subset. The README notes that about 14% of images have more than 100 patches.
- **Categories:** with `return_category`, each font maps to one of 5 Google Fonts categories (`DISPLAY, SANS_SERIF, SERIF, HANDWRITING, MONOSPACE`, `:19`) via `data/font_class_to_category.json`. That file is built by `ml/parse_font_metadata.py` from `fonts/*/METADATA.pb`. Fonts with no category get `-1`.

## 4. Model

`ml/char_model.py`. The prod checkpoint name decodes as BS32, ED512, IC16, PS64, NH8, PX0.05, PY0.15, epoch 10, contrastive weight 0.3.

- **`CharSimpleCNN`, the per-patch encoder** (`:20-123`):
  - Normalize(0.5, 0.5).
  - 4 blocks of [conv3×3, ReLU, conv3×3, ReLU, maxpool2], with channels 16, 32, 64, 128. A 64×64 patch comes out as 128×4×4 = 2048.
  - Then Linear(2048→512), ReLU, Dropout(p), Linear(512→ED), ReLU, Dropout(p/2).
  - The final ReLU means **the char embeddings are non-negative**.
- **`SelfAttentionAggregator`** (`:125-195`):
  - One `nn.MultiheadAttention` layer (NH heads, dropout p/2), then residual + LayerNorm.
  - Then a **masked mean** over patches, then Linear(ED→ED).
  - Despite the notes' description ("weighted average of the character patches"), the pooling is a uniform mean over attention-mixed tokens. There is no learned pooling query.
- **Head:** Dropout(p), then Linear(ED → 699) (`:216-276`).
- **Wrapper:** `CRAFTFontClassifier` (`:285`) wraps CRAFT for online inference. It takes pre-extracted patches during training.

## 5. Training

`ml/train.py`:
- **Optimizer and schedule:** AdamW with linear warm-up (`epochs//5`), then cosine annealing, and grad clip 1.0. Logs to wandb project `Font-Familiarity`.
- **Loss** (`:170-176`, `:733-740`): `CE(logits, font) + contrastive_weight × OptimizedCategoryContrastiveLoss(font_embedding, category)`. Prod uses `contrastive_weight=0.3`.
  - The contrastive term (`contrastive_loss.py:119-235`) L2-normalizes, uses τ=0.7, and for each anchor takes the **hardest positive among same-category samples**. It runs InfoNCE against all other-category negatives.
  - So positives are defined at the level of the **5 categories, not the font**.
  - Alternative: `--auxiliary_weight` adds a 5-way category CE head instead (`SimpleCategoryLoss`).
- **Checkpoints:** saved every epoch as `{'model': model, ...}`, which pickles the whole module (see Known issues).

## 6. Prototypes

`ml/create_char_embeddings.py` runs the model in `eval()` over a loader, averages `font_embedding` per class, then L2-normalizes (`:107-117`).
The loader it uses is the **train** loader. The variable is named `test_loader`, but `get_char_dataloaders` returns `(train, test, n)` (`dataset.py:880`). So the train-mode padding jitter and albumentations are active while the prototypes are built.
Output: `class_embeddings-<hparams>.npy`, shape [699, 512].

## 7. Inference / app

`frontend_app.py`, Flask + gunicorn:
- **Model load:** `sys.modules['char_model'] = ml.char_model` (`:219`) lets the pickled model unpickle. The device is forced to the server device and `use_precomputed_craft=False` is set.
- **Request path:**
  1. Upload. Cropper.js does the cropping client-side and is self-hosted in `static/` to satisfy the CSP.
  2. The image is saved to `uploads/` with metadata.
  3. Convert to RGB, then run CRAFT online. Thresholds are the same as pre-extract, but `use_refiner=True` (`char_model.py:302-310`). That is harmless because links are disabled by `link_threshold=1.9`, but the refiner pass is wasted compute.
  4. Patches go through the model. **No `max_chars` cap at inference**, whereas training capped at 100.
- **Output:** top-5 by cosine of the L2-normalized query against the prototypes (`:158-173`), and also top-5 by softmax over the logits (`:175-180`).
- **Other routes:** `/test` is the healthcheck. `templates/compare_models.html` together with `ml/batch_compare_models.py` lets you compare up to 4 models side by side offline.

## 8. Deployment

- **Trigger:** a push to the `deploy` branch runs `.github/workflows/deploy.yml`. It builds the `Dockerfile` (python:3.9-slim, CRAFT fork pip-installed) and pushes `ghcr.io/timholds/font-familiarity/freefontfinder:<sha>`. It then SSHes to the Hetzner host and runs `docker compose up` with `docker-compose.prod.yml` (web + nginx on 80/443, TLS cert at `/etc/ssl/font.{crt,key}`).
- **Weights:** these are **not** in the image. They are bind-mounted from `/var/www/freefontfinder/model` on the server.
- **Gunicorn entrypoint** (`Dockerfile:70`): `create_app('/app/model/fontCNN-BS32-ED512-IC16-PS64-NH8-PX0.05-PY0.15-epoch10-C.3.pt', '/app/model', '/app/model/class_embeddings-BS32-ED512-IC16-PS64-NH8-PX0.05-PY0.15-epoch10-C.3.npy', 'label_mapping.npy', 'True')`.
- **Branch state:** `deploy` matches `main` as of PR #15 (2026-04-20).

## Reproducing (current commands)

```bash
# 1. render  (run from data_generation/ or pass paths; needs fonts/ checkout)
python data_generation/create_font_pil_images.py --font_file data_generation/full_fonts_list.txt \
  --text_file data_generation/lorem_ipsum.txt --output_dir data/font-images \
  --samples_per_class 3000 --image_resolution 384
# 2. pack
python data_generation/prep_train_test_data.py --input_image_dir data/font-images --output_dir data/ds --test_size 0.1
# 3. CRAFT boxes
python ml/craft_preextract.py --data_dir data/ds
# 4. categories (for contrastive)
python ml/parse_font_metadata.py
# 5. train (prod-like)
python ml/train.py --data_dir data/ds --char_model --use_precomputed_craft --batch_size 32 \
  --embedding_dim 512 --initial_channels 16 --patch_size 64 --n_attn_heads 8 \
  --pad_x 0.05 --pad_y 0.15 --contrastive_weight 0.3
# 6. prototypes
python ml/create_char_embeddings.py --model_path <ckpt.pt> --data_dir data/ds --use_precomputed_craft
```

The other train flags (learning rate, weight decay, dropout, epochs) for the prod run are not recorded in the repo. The wandb run is the source of truth for them.

---

## Known issues

1. **The early-stop rule ends runs almost immediately** (`train.py:892`). Training breaks as soon as `test_loss < train_loss`. Train loss is measured with dropout (0.2 / 0.1) and patch augmentation on, and val loss without either, so val < train is the normal state, often from epoch 1. Any run after `b788594` (2025-09-11) has probably been truncated. Fix: patience on a val metric (top-1, or retrieval mAP on prototypes).
2. **Embedding collapse is unresolved.** On v0.5, about 20–25% of prototype pairs had cosine = 1.0, the distribution was bimodal, and almost nothing fell in [0.25, 0.75] (`PROJECT_NOTES.md`, "Embedding Collapse Issue"). Nobody has checked whether the deployed C.3 model still collapses. Contributing factors worth testing:
   - The category-level InfoNCE pulls every font in the same category together. That works directly against separating fonts within a category. A hypothesis, not tested: switch to font-level SupCon, or a proxy/margin loss such as ArcFace or ProxyAnchor.
   - The non-negative (ReLU) char embeddings before attention narrow the angular range.
   - Mean pooling after a single attention layer.
   - Prototypes are built on augmented train data.
   - Related: top-5 predictions flip-flop between epochs 8 and 10, a sign of oscillation from the learning rate or regularization.
3. **Pickled whole-model checkpoints are fragile.** v5+ checkpoints store `{'model': model}`, so unpickling binds to the *current* class definitions. Adding a layer breaks old checkpoints, hence the `hasattr(self, 'dropout')` guards and the `sys.modules['char_model']` alias in the app. `5a34e8a` (dropout compatibility) is marked "untested". Fix: save `state_dict` plus a config dict, and convert existing checkpoints once (`ml/convert_old_models.py` is a starting point).
4. **Smaller issues:**
   - Train and inference treat patches differently: a 100-patch cap in CRAFT order at train time, no cap at inference.
   - Some font names parse badly, so some Google Fonts links are broken.
   - There's no out-of-distribution or "unknown font" output.
   - There's no real-photo eval set (Adobe VFR is noted as a candidate).
   - `test_e2e.py` isn't in CI.
   - `PROJECT_NOTES.md` is tracked but also listed in `.gitignore`, so local edits to it are easy to leave uncommitted.

## Related repos and local state outside this repo

- `timholds/CRAFT-text-detection` is a submodule here (`CRAFT-text-detection/`) and is pip-installed as `CRAFT`. It's required for both pre-extraction and inference.
- These are gitignored and live only locally:
  - `fonts/` (google/fonts checkout)
  - `data/`, which includes `font_class_to_category.json`
  - model folders (`v4model`, `v5model-ED*`)
  - datasets on `/media/timholds/hd2/`
- The training box is described as "Alienware" in `PROJECT_NOTES.md`. Metrics are in wandb project `tholdsworth/Font-Familiarity`.
