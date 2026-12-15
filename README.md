# Scrapbook Material Classification and Foreground Extraction

COMS W4995 Deep Learning for Computer Vision, final project — Nayeon Kim and Matthew Polasub.

A photo of one scrapbook item goes in; a labelled, transparent cut-out comes out.

1. **Stage 1 – classification.** A small CNN, trained from random weights, sorts the photo into
   `notebook`, `sticky_note`, `sticker`, `photo` or `ticket`.
2. **Stage 2 – foreground extraction.** Pretrained SAM 2 (used as released, not fine-tuned) cuts the
   item out of its background. The pipeline writes a transparent PNG, the mask, the bounding box
   (pixels and normalised) and a JSON metadata file.

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.11, PyTorch 2.15 and torchvision 0.29 on an Apple M1 Pro (MPS). CUDA and CPU are
picked up automatically. SAM 2 weights (`facebook/sam2.1-hiera-small`, about 180 MB) download from
Hugging Face on first use.

## Reproduce everything

Run from the repository root.

```bash
# 1. Data (images are not in git; see "Dataset" below)
python src/collect_data.py --classes notebook sticker photo --redownload   # the logged web candidates
python src/build_raw.py --hw1 "<folder with 'ticket data', 'notes data', data_sources.csv>"
python src/prepare_data.py                                    # validate, de-duplicate, split

# 2. Experiments, three seeds each
python src/train.py --exp baseline
python src/train.py --exp augment
python src/train.py --exp deeper
python src/make_crops.py                 # SAM 2 crops for experiments 4-5
python src/framing_analysis.py           # how much of the frame each object fills, by class
python src/train.py --exp sam_crop
python src/train.py --exp sam_crop_augment
for a in aug_rrc aug_flip aug_rot aug_color; do python src/train.py --exp $a; done   # ablation

# 3. Test-set metrics, confusion matrices, learning curves
python src/evaluate.py

# 4. End-to-end inference on any image
python src/pipeline.py path/to/photo.jpg --out outputs/assets
```

## Repository layout

| Path | Purpose |
|---|---|
| `src/collect_data.py` | Downloads openly licensed candidates from Wikimedia Commons / Openverse and logs source, creator and licence |
| `src/build_raw.py` | Copies the reviewed candidates (keep-lists in `data/selection/`) and the HW1 images into `data/raw/` |
| `src/prepare_data.py` | Image validation, duplicate detection, group-aware 70/15/15 split → `data/splits.csv` |
| `src/dataset.py` | Dataset class, preprocessing and the training-only augmentation |
| `src/models.py` | The CNN (3-block baseline and 4-block deeper variant) |
| `src/train.py` | Training loop with early stopping and checkpointing |
| `src/evaluate.py` | Accuracy, macro precision / recall / F1, per-class recall, confusion matrices, curves |
| `src/segment.py` | SAM 2 prompting, mask selection and clean-up, cut-out, IoU |
| `src/pipeline.py` | Image → class + confidence → mask → transparent PNG + JSON |
| `src/make_crops.py` | SAM 2 bounding-box crops of every image for experiments 4-5 → `data/crops/` |
| `src/framing_analysis.py` | Fraction of the frame the object fills, per class (from `data/crops/crops.csv`) |
| `app/` | Optional local web demo (see the end of this file) |
| `data/selection/*.txt` | Which web candidates were kept after manual review |
| `data/sources.csv`, `data/splits.csv` | Provenance and the exact split used for the reported numbers |
| `outputs/` | Generated, not in git: `results.json`, `results.md`, `figures/`, per-run training histories |

Images, checkpoints, crops and everything under `outputs/` are git-ignored. `data/candidates/sources_*.csv` lists every
downloaded candidate with its URL, so `--redownload` restores the same files and numbering. The HW1
ticket and sticky-note images have to be copied from a teammate (they are not re-downloadable by script).

## Dataset

526 images, one primary object each. Nothing here is synthetic.

| Class | Images | Source |
|---|---|---|
| notebook | 103 | Wikimedia Commons (collected with `collect_data.py`, reviewed by hand) |
| sticky_note | 101 | 80 Openverse/Flickr + Wikimedia Commons crops and 21 screenshots, collected for HW1 |
| sticker | 108 | Wikimedia Commons |
| photo | 113 | Wikimedia Commons (instant photos, mounted prints, cabinet cards, photos of prints) |
| ticket | 101 | 80 Openverse/Flickr + Wikimedia Commons crops and 21 screenshots, collected for HW1 |

Split (seed 42): 370 train / 78 validation / 78 test. Images are grouped before splitting so that
images that may show the same object stay together: same source page, same creator within a class, or
a near-identical perceptual hash (336 groups). `prepare_data.py` found no unreadable files and no
exact duplicates, and two near-duplicate pairs, which were kept in the same split.

Per-image source URL, creator and licence are in `data/sources.csv`. Licences are mixed Creative
Commons and public domain, some non-commercial or no-derivatives, so the images themselves are not
redistributed in this repository.

## Results

All numbers below were produced by `src/evaluate.py` from the saved checkpoints (it writes `outputs/results.json` and `outputs/results.md`).

Mean ± std over 3 training seeds; test set n = 78.

| Experiment | Val acc | Test acc | Test macro P | Test macro R | Test macro F1 |
|---|---|---|---|---|---|
| Exp 1: Baseline CNN | 0.662 ± 0.006 | 0.534 ± 0.016 | 0.567 ± 0.021 | 0.531 ± 0.018 | 0.533 ± 0.017 |
| Exp 2: CNN + augmentation | 0.624 ± 0.032 | 0.551 ± 0.010 | 0.554 ± 0.023 | 0.544 ± 0.010 | 0.532 ± 0.010 |
| Exp 3: Deeper CNN + augmentation | 0.607 ± 0.016 | 0.521 ± 0.034 | 0.577 ± 0.038 | 0.519 ± 0.034 | 0.517 ± 0.023 |
| Exp 4: Baseline on SAM 2 crops | 0.620 ± 0.077 | 0.560 ± 0.026 | 0.561 ± 0.027 | 0.556 ± 0.028 | 0.552 ± 0.032 |
| Exp 5: CNN + augmentation on SAM 2 crops | 0.564 ± 0.048 | 0.560 ± 0.091 | 0.578 ± 0.092 | 0.558 ± 0.089 | 0.546 ± 0.094 |
| Ablation: random resized crop only | 0.650 ± 0.022 | 0.517 ± 0.030 | 0.580 ± 0.036 | 0.516 ± 0.031 | 0.525 ± 0.036 |
| Ablation: horizontal flip only | 0.667 ± 0.028 | 0.560 ± 0.049 | 0.578 ± 0.051 | 0.557 ± 0.051 | 0.562 ± 0.053 |
| Ablation: rotation only | 0.650 ± 0.016 | 0.526 ± 0.010 | 0.585 ± 0.019 | 0.521 ± 0.012 | 0.534 ± 0.016 |
| Ablation: colour jitter only | 0.671 ± 0.012 | 0.547 ± 0.024 | 0.548 ± 0.013 | 0.539 ± 0.023 | 0.526 ± 0.018 |

Per-class test recall (mean over seeds):

| Experiment | notebook | sticky_note | sticker | photo | ticket |
|---|---|---|---|---|---|
| Exp 1: Baseline CNN | 0.42 | 0.60 | 0.42 | 0.71 | 0.51 |
| Exp 2: CNN + augmentation | 0.13 | 0.67 | 0.46 | 0.86 | 0.60 |
| Exp 3: Deeper CNN + augmentation | 0.36 | 0.76 | 0.27 | 0.75 | 0.47 |
| Exp 4: Baseline on SAM 2 crops | 0.27 | 0.67 | 0.52 | 0.73 | 0.60 |
| Exp 5: CNN + augmentation on SAM 2 crops | 0.22 | 0.80 | 0.42 | 0.69 | 0.67 |
| Ablation: random resized crop only | 0.42 | 0.64 | 0.33 | 0.65 | 0.53 |
| Ablation: horizontal flip only | 0.29 | 0.64 | 0.62 | 0.63 | 0.60 |
| Ablation: rotation only | 0.36 | 0.62 | 0.48 | 0.71 | 0.44 |
| Ablation: colour jitter only | 0.20 | 0.56 | 0.50 | 0.88 | 0.56 |

Experiments 4 and 5 are trained and tested on SAM 2 bounding-box crops (`python src/make_crops.py`), the others on whole
images. The four ablation rows use exactly one augmentation each. `outputs/cross_eval.json` has every model tested on both
kinds of input.

What the numbers say:

- **Every variant lands between 52 % and 56 % test accuracy** (chance is 20 %), below the 70–80 % the proposal expected.
  One test image is 1.3 points and the seed-to-seed spread is as large as the gaps, so no variant is a clear winner.
- **Augmentation did not raise accuracy; it changed which errors are made.** Notebook recall fell from 0.42 to 0.13, with
  most notebooks predicted as photos. The ablation shows colour jitter alone reproduces this (notebook recall 0.20).
- **The extra conv block did not help.** Four times the parameters gave the same or slightly worse accuracy with more variance.
- **Training on SAM 2 crops did not help measurably** (0.560 against 0.534 and 0.551) and made training less stable.
- Validation accuracy is consistently higher than test accuracy, so part of the gap is split noise from 78-image sets.

## Foreground extraction

SAM 2 has no location prompt from the classifier, so `segment.py` assumes one roughly centred object
and pools the masks from five centre-biased prompts (centre click, a cross of clicks, three centred
boxes). Candidates are ranked by SAM's predicted IoU plus a bonus for larger masks and a penalty for
masks that run along the image border; the winner is reduced to its largest connected component and
its holes are filled. One image takes about 0.4 s on an M1 Pro.

Observed on a 15-image demo set (visual inspection, not a metric):

- Works well on objects with a clear outline against a different background (notebooks on a table,
  stickers on a wall or laptop).
- **Picture-inside-a-picture failure:** for a print pinned to a board, SAM 2 selected an object in
  the photographed scene rather than the print itself.
- Tight crops (most HW1 tickets and sticky notes) have no background, so the mask is the whole frame.
- Mask IoU has not been measured: there are no hand-annotated masks yet. `segment.mask_iou` computes
  it once masks are placed in `data/masks/<class>/`.

## Known limitations

- **Framing differs by class.** HW1 tickets and sticky notes are tight crops; notebooks, stickers and
  photos are full scenes with backgrounds. `src/framing_analysis.py` measures it: the SAM 2 bounding box
  covers 87 % of the frame for sticky notes and 77 % for tickets on average, against 51–62 % for the other
  three classes. The classifier may be using framing as a cue, so accuracy on freshly photographed items
  could differ from the test numbers.
- **Web images only.** No photos taken by the team are in the dataset yet. Sticker images are mostly
  street and laptop stickers, and the photo class leans towards vintage prints.
- **Label noise.** Web candidates were screened from thumbnails; some borderline images remain
  (open notebook pages, sticker sheets, scanned prints with no visible border).
- **"Same object" is approximated** by source page, creator and perceptual hash; there are no true object IDs.
- **Small evaluation sets.** 78 test images give wide uncertainty on every metric.

## Citations

- Ravi et al., *SAM 2: Segment Anything in Images and Videos*, 2024. Model `facebook/sam2.1-hiera-small`.
- Image sources: Wikimedia Commons and Openverse (per-image attribution in `data/sources.csv`).

## Web app (optional add-on, not part of the evaluated project)

A local, single-user demo built on the same pipeline. Three pages:

- **Capture** (`/`): take or upload a photo; the item is classified and cut out. The predicted
  category is only a suggestion you can change, and tapping the item on the photo re-runs SAM 2 at
  that point if the first cut-out is wrong.
- **Collection** (`/collection`): everything you saved, filterable by category; rename, re-categorise, delete.
- **Notebook** (`/notebook`): place any collected item on a ruled page, move / resize / rotate /
  re-layer it, add text notes, export the page as a PNG. Layouts autosave.

```bash
uvicorn app.server:app --port 8000        # from the repository root, after training
# open http://localhost:8000
```

To use a phone camera on the same Wi-Fi, start with `--host 0.0.0.0` and open
`http://<laptop-ip>:8000` on the phone. That exposes the app, with no login, to everyone on that
network, so only do it on a network you trust. Data is stored as files under `app_data/` (git-ignored).
