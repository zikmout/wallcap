# WallCap

Through-wall human silhouette reconstruction from Wi‑Fi CSI using a **MoPoE‑VAE** pipeline.  
Optimized for **Apple Silicon (M1/M2) with MPS** and includes CPU‑safe metric evaluation (FID/KID/SSIM/PSNR).

> Status: research PoC. Expect breaking changes while we iterate.

---

## ✨ Features
- CSI → image reconstruction via **Mixture‑of‑Product‑of‑Experts VAE** (MoPoE‑VAE).
- Mac‑friendly training: **PyTorch MPS**, **AMP (16‑bit)**, and DataLoader tuning.
- Evaluation on **CPU** to avoid MPS float64 limitations (FID/KID/SSIM/PSNR).
- Reproducible dataset layout and ready‑to‑run training/eval commands.
- Optional FastAPI inference stub & Docker recipe (for local demos).

---

## 📦 Requirements
- macOS 13+ (Ventura or newer) on **Apple Silicon** (M1/M2/M3).
- **Python 3.11** (recommended) — works well with PyTorch + MPS.
- Optional: [Homebrew](https://brew.sh/) for `ffmpeg` (to render demo videos).

```bash
xcode-select --install
brew install ffmpeg  # optional, for demo video export
```

---

## 🚀 Quickstart

### 1) Create the environment
Use Conda (recommended) or a `venv` with Python 3.11.

```bash
conda create -n wallcap311 python=3.11 -y
conda activate wallcap311

python -m pip install --upgrade pip wheel setuptools
pip install torch torchvision torchaudio  # MPS wheels will be pulled automatically
```

### 2) Install repo dependencies
> On Apple Silicon we **must not** install CUDA/Triton packages. Requirements here are mac‑safe.

```bash
pip install -r requirements.txt
# If you face package pinning issues, loosen Numpy/Pillow pins or use a mac-specific file:
#   pip install -r requirements-mac.txt
```

### 3) Dataset layout
Place the WiFiCam‑style dataset under `data/wificam/` (example paths shown for 320px images):

```
wallcap/
└── data/
    └── wificam/
        ├── j3/
        │   ├── 320/
        │   │   ├── 0000.png
        │   │   ├── ...
        │   │   ├── 9999.png
        │   │   ├── csi.csv
        │   │   └── csiComplex.npy
        │   └── 640/   # optional
        ├── statistics320.csv
        └── statistics640.csv
```

---

## 🏋️ Training

### Sanity run (1 epoch)
```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1

python train.py   --name smoke_ct   --data data/wificam/   --epochs 1   --imgsize 320   --ws 151   --bs 16   --workers 2   --am concat   --tenc
```

### Baseline (C+T) with speed settings
Use AMP and tuned DataLoaders (already configured in this repo).

```bash
python train.py   --name mopoevae_ct_fast   --data data/wificam/   --epochs 50   --imgsize 320   --ws 151   --bs 24   --workers 4   --am concat   --tenc
```

**Tip (memory):** allow MPS to use more unified RAM if needed:
```bash
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.98
export PYTORCH_MPS_LOW_WATERMARK_RATIO=0.92
```

---

## ✅ Evaluation (CPU metrics)
Compute FID/KID/SSIM/PSNR and write reconstructions to `runs/<name>/out/`:

```bash
python train.py   --name mopoevae_ct_fast   --data data/wificam/   --imgsize 320   --ws 151   --bs 24   --workers 4   --am concat   --tenc   --test
```

Export a side‑by‑side demo video:
```bash
ffmpeg -framerate 10 -pattern_type glob   -i 'runs/mopoevae_ct_fast/out/combined/*.png'   -pix_fmt yuv420p demo.mp4
```

---

## ⚙️ Notable implementation details

- **Device selection:** prefers `mps` → `cuda` → `cpu`.  
- **Precision:** training uses mixed precision (`"16-mixed"`) for speed on Apple Silicon; metrics run on CPU float32.  
- **Torchmetrics on MPS:** disabled in‑module; computed later on CPU to avoid float64/MPS issues.  
- **DataLoader tuning:** `persistent_workers`, `prefetch_factor`, and sensible worker counts for M1/M2.  
- **Repro splits:** 8:1:1 via deterministic indexing (no shuffle for splits, fixed seed for runs with `--det`).

---

## 🛠️ Troubleshooting

- **`Cannot convert a MPS Tensor to float64`**  
  Ensure metrics run on CPU (as in this repo); force float32 default:
  ```python
  torch.set_default_dtype(torch.float32)
  ```

- **`triton` / `nvidia-*` packages not found**  
  Remove any CUDA/Triton pins from requirements on macOS/ARM; they aren’t needed for MPS.

- **Lightning device parse errors** (e.g., “sequence of NoneType”)  
  Use the auto device selection included in `train.py` (no `--device 0` on MPS).

- **Slow dataloading**  
  Increase `--workers` moderately (4→6→8), keep `persistent_workers=True`, and raise `prefetch_factor` (e.g., 8).

---

## 🧪 Minimal inference snippet
Load a checkpoint and reconstruct from CSI only:

```python
import torch
from mopoevae import MoPoEVAE
from dataset import WificamDataset
from torch.utils.data import DataLoader

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = MoPoEVAE.load_from_checkpoint("runs/mopoevae_ct_fast/bestLoss.ckpt", 
                                      weight_ll=True, lr=1e-3, sequence_length=151,
                                      z_dim=128, frequence_L=8, aggregate_method='concat',
                                      imgMean=..., imgStd=..., log=False).to(device).eval()

ds = WificamDataset("data/wificam/j3/320/csi.csv", augPath='', windowSize=151, frequence_L=8, random_sample=False, temporal_encoding=True)
dl = DataLoader(ds, batch_size=1, shuffle=False)

spec, img = next(iter(dl))
recon = model.decode(model.encode_subset([spec, img], [0]))[1][0][1]
```

Fill `imgMean/imgStd` with the values used at training time (available in the dataset/model fields).

---

## 🐳 (Optional) FastAPI demo (inference only)

```bash
pip install fastapi uvicorn
```

`app.py`:
```python
from fastapi import FastAPI
import torch
from mopoevae import MoPoEVAE

app = FastAPI()
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = MoPoEVAE.load_from_checkpoint("runs/mopoevae_ct_fast/bestLoss.ckpt", 
    weight_ll=True, lr=1e-3, sequence_length=151, z_dim=128, frequence_L=8,
    aggregate_method='concat', imgMean=..., imgStd=..., log=False).to(device).eval()

@app.get("/health")
def health(): return {"ok": True}
# TODO: implement /reconstruct endpoint to accept CSI and return an image
```

Run:
```bash
uvicorn app:app --reload
```

**Docker (optional):**
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt fastapi uvicorn torch torchvision torchaudio
COPY . .
ENV PYTORCH_ENABLE_MPS_FALLBACK=1
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build & run:
```bash
docker build -t wallcap .
docker run --rm -p 8000:8000 wallcap
```

> Note: Docker on macOS runs in a VM and **won’t expose MPS**; use it for API plumbing demos, not for fast training.

---

## 📁 Repo structure (suggested)

```
wallcap/
├── train.py
├── mopoevae.py
├── dataset.py
├── requirements.txt
├── data/               # (ignored by git)
├── runs/               # outputs & checkpoints
├── resources/          # figures, videos
└── README.md
```

---

## 📄 License
MIT (see `LICENSE`).

## 🙏 Acknowledgments

- This repo builds on the paper **“Through-Wall Imaging based on WiFi Channel State Information”** (arXiv:2401.17417) by **Julian Strohmayer, Rafael Sterzinger, Christian Stippel, and Martin Kampel** (TU Wien). :contentReference[oaicite:0]{index=0}

- The model design is inspired by the **MoPoE-VAE** formulation from **“Generalized Multimodal ELBO”** (ICLR 2021) by **Thomas M. Sutter, Imant Daunhawer, and Julia E. Vogt**, and the official MoPoE codebase. :contentReference[oaicite:1]{index=1}

- Thanks to the **PyTorch Lightning** and **TorchMetrics** teams for their libraries and tooling.
