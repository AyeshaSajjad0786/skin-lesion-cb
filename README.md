# skin-lesion-cb

**CB-CNN for Medical Imaging.** Does fusing a learned texture channel with a standard CNN improve skin-lesion classification (ISIC 2019) beyond a post-hoc ensemble of the same two channels?

AI course project (Channel Boosting), team of 3.

## Team and roles

| Person | Role | Files |
|---|---|---|
| A | Phase 1: Data | `src/data_prep.py` |
| B | Phase 2: Baseline and evaluation | `src/train_baseline.py`, `src/evaluate.py` |
| C | Phase 3 and 4: Texture channels and CB model | `src/texture_maps.py`, `src/models_cb.py` |

## Project structure

```
skin-lesion-cb/
├── data/            (not pushed)
├── splits/          train/val/test CSVs (fixed, pushed)
├── src/
│   ├── config.py          shared settings (seed, sizes, paths)
│   ├── data_prep.py       Phase 1
│   ├── evaluate.py        shared metrics
│   ├── train_baseline.py  Phase 2
│   ├── texture_maps.py    Phase 3
│   └── models_cb.py       Phase 4
├── notebooks/
├── figures/
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/AyeshaSajjad0786/skin-lesion-cb.git
cd skin-lesion-cb
pip install -r requirements.txt
```

## Rules

- Never push images, cached maps, or model weights (share via Kaggle dataset or Drive).
- Split CSVs are fixed. Never change them after they are created.
- One seed and all sizes live in `src/config.py`.
- Each person works on their own branch and merges to `main` with a pull request.

## Models

- **Baseline:** ResNet-50, ImageNet-pretrained, fine-tuned
- **CB-1:** ResNet-50 branch + LBP encoder
- **CB-All:** ResNet-50 branch + LBP encoder + wavelet encoder
- **Control:** post-hoc ensemble of two independently trained classifiers