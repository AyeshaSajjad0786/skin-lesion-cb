# Kaggle Notebook Run Notes (`attn-fusion` branch)

Copy and paste each cell below into a Kaggle notebook (GPU T4/P100 enabled).

---

### Cell 1 — Clone `attn-fusion` and install only missing packages

Turn Internet ON in the notebook settings. If the repo is private, the clone needs a GitHub token (add it as a Kaggle Secret, never paste it in the notebook).

```python
!git clone -b attn-fusion https://github.com/AyeshaSajjad0786/skin-lesion-cb.git
%cd skin-lesion-cb

# Kaggle already has torch and torchvision; install only missing packages
!pip install -q PyWavelets imagehash scikit-image opencv-python-headless
```

---

### Cell 2 — Link or copy cached 224x224 images to `cache/img224`

```python
import os

# TODO: Replace with your actual Kaggle input dataset path containing the 224x224 PNGs
KAGGLE_IMG_DIR = "/kaggle/input/TODO-your-img224-dataset/img224"

os.makedirs("cache", exist_ok=True)
if not os.path.exists("cache/img224"):
    os.symlink(KAGGLE_IMG_DIR, "cache/img224")

print("Cached PNG count:", len(os.listdir("cache/img224")))
```

---

### Cell 3 — Create LBP (and wavelet) texture cache

```python
# On attn-fusion, precompute() creates both LBP and wavelet maps in cache/texture/.
# (On the filters branch, you can run: !python src/texture_maps.py --texture lbp)
!python src/texture_maps.py
```

---

### Cell 4 — Tiny smoke test (verify pipeline on Kaggle before full runs)

```python
!python src/train_cb.py --model cb1_attn --lbp_onehot --train_csv train_subset --limit 200 --epochs 2 --no_pretrained --num_workers 0 --out_dir /kaggle/working/runs_smoke --seeds 42
```

---

### Cell 5a — Subset Run 1: ResNet-50 RGB baseline (seeds 42, 43, 44)

```python
!python src/train_cb.py --model resnet --train_csv train_subset --seeds 42 43 44 --out_dir /kaggle/working/runs_subset
```

---

### Cell 5b — Subset Run 2: CB-1 + LBP One-Hot (seeds 42, 43, 44)

```python
!python src/train_cb.py --model cb1 --lbp_onehot --train_csv train_subset --seeds 42 43 44 --out_dir /kaggle/working/runs_subset
```

---

### Cell 5c — Subset Run 3: CB-1 Cross-Attention + LBP One-Hot (seeds 42, 43, 44)

```python
!python src/train_cb.py --model cb1_attn --lbp_onehot --train_csv train_subset --seeds 42 43 44 --out_dir /kaggle/working/runs_subset
```

---

### Cell 6 — Collect validation results and zip for download

```python
!python collect_results.py --runs_dir /kaggle/working/runs_subset
!zip -r /kaggle/working/runs_subset.zip /kaggle/working/runs_subset
```
