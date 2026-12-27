# Semi-Supervised Bone Fracture Classification (ICCIT 2026)

Code and results for the paper

> S. B. Hamid, K. M. F. A. Bari, R. Junayed, J. Ali, and F. R. Sams, "Semi-Supervised Learning Bone Fracture Classification by Leveraging Vision Transformer and CNN Backbones," in *Proc. 29th Int. Conf. on Computer and Information Technology (ICCIT)*, Cox's Bazar, Bangladesh, Dec. 2026.

The repository compares FixMatch, FlexMatch and Mean Teacher with ViT-B/16 and EfficientNetV2-S backbones on simple vs. comminuted fracture X-rays. It uses 20 % labels and a **duplicate-aware split**.

## Key point: the dataset contains copies of the same radiograph

The `Orginal` folder (sic) of the X-ray Bone Fracture Dataset is not made of independent images. Most radiographs appear several times as rotated, flipped, cropped or padded copies: 2,304 of 2,384 images fall into 364 duplicate groups.

An image-level random split puts a copy of 227 of 238 test images into the training set. This code therefore:

1. groups copies by exact hash, perceptual hash under flips and rotations, and DINOv2-shortlisted ORB + RANSAC matching (`src/make_splits.py`);
2. splits **by group**: class-stratified 80/10/10, three seeds (42, 7, 2026);
3. refuses at run time any split with group overlap, or any random transform on evaluation data (`bf_common.py`).

## Results (20 % labels, mean ± std over 3 splits)

| Framework | Backbone | Accuracy | Macro-F1 |
|---|---|---|---|
| FixMatch | EfficientNetV2-S | 0.751 ± 0.049 | 0.747 ± 0.052 |
| FixMatch | ViT-B/16 | 0.692 ± 0.011 | 0.688 ± 0.007 |
| FlexMatch | EfficientNetV2-S | 0.730 ± 0.058 | 0.729 ± 0.058 |
| FlexMatch | ViT-B/16 | 0.701 ± 0.042 | 0.699 ± 0.044 |
| Mean Teacher | EfficientNetV2-S | 0.624 ± 0.078 | 0.614 ± 0.084 |
| Mean Teacher | ViT-B/16 | 0.684 ± 0.052 | 0.682 ± 0.052 |
| Supervised only | ViT-B/16 | 0.626 ± 0.120 | 0.623 ± 0.119 |

- **Statistical significance:** no backbone or framework difference is significant after Holm correction. The comparisons use a paired cluster bootstrap over duplicate groups.
- **External test set:** the models do **not** transfer to the external Human Bone Fracture C17 set (accuracy ≈ 0.35–0.39).

All numbers, ablations and paired comparisons are in [`outputs/results/`](outputs/results/), starting from `summary.md` and `comparisons.md`.

## Repository layout

```
bf_common.py                  split loading, leakage checks, FlexMatch thresholds, EMA, evaluation
src/make_splits.py            step 1: duplicate audit and group-wise splits
src/make_external.py          step 2: external test set from C17 (copies of training images removed)
src/near_copy_audit.py        step 2b: weak-match audit for the strict re-scoring
src/ssl_train.py              one training run (any framework, backbone, ablation)
src/build_notebooks.py        rebuilds notebooks/BF_REVISION_ALL.ipynb from the files above
analysis/aggregate_results.py mean ± std, paired cluster-bootstrap CIs, Holm, sign tests
analysis/plot_confusion.py    confusion-matrix figure
notebooks/BF_REVISION_ALL.ipynb  the single Kaggle notebook that runs every step
outputs/splits.csv            the exact splits used in the paper (seed, split, group, labeled subsets)
outputs/external.csv          the external C17 test list
outputs/results/              per-run metrics, predictions, histories, summary tables
```

## Data

The datasets are **not** included. Download them from Mendeley Data:

- **X-ray Bone Fracture Dataset:** only the `Orginal` folder is used.
- **Human Bone Fracture C17:** external test only. Comminuted is class 0; transverse, oblique and spiral are class 1.

The image paths in `outputs/splits.csv` are relative to the `Orginal` folder.

## Setup

```bash
git clone https://github.com/<your-username>/ssl-bone-fracture-iccit2026.git
cd ssl-bone-fracture-iccit2026
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

A GPU is needed for training. The paper's runs used a Kaggle T4.

## Reproducing

**On Kaggle (how the paper was run):**

1. Upload `notebooks/BF_REVISION_ALL.ipynb`.
2. Attach both datasets and choose the GPU T4 x2 accelerator with internet on.
3. Run once with `SMOKE_TEST = True`, then with `SMOKE_TEST = False`.
4. The notebook resumes across sessions: add its own output as input and run again until it prints `left for next session: 0`.

**Locally, one run with the paper's splits:**

```bash
python src/ssl_train.py \
  --run '{"method": "flexmatch", "backbone": "vit_b16", "seed": 42}' \
  --split_csv outputs/splits.csv \
  --data_root /path/to/Orginal \
  --out outputs/results
```

**Rebuilding the tables and statistics from the saved predictions (no GPU needed):**

```bash
python analysis/aggregate_results.py outputs/results
```

## Citation

Once the paper is on IEEE Xplore, the DOI will be added here. Until then:

```bibtex
@inproceedings{hamid2026ssl,
  author    = {Hamid, Shayma Binte and Bari, KM Fahim A and Junayed, Radin and Ali, Junaeid and Sams, Fathhur Rahman},
  title     = {Semi-Supervised Learning Bone Fracture Classification by Leveraging Vision Transformer and {CNN} Backbones},
  booktitle = {Proc. 29th International Conference on Computer and Information Technology (ICCIT)},
  address   = {Cox's Bazar, Bangladesh},
  year      = {2026}
}
```

## License

The code is under the MIT License (see `LICENSE`). The datasets keep their own licenses.

This is research code and is not a medical device. It is not validated for clinical use.
