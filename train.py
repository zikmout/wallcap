# train.py — MPS-friendly (Apple Silicon), float32-safe, CPU metrics at test time

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import os
import argparse
import random
import numpy as np
import cv2
import torch
import pytorch_lightning as L

from torch.utils.data import Subset, DataLoader, ConcatDataset
from sklearn.model_selection import train_test_split
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from mopoevae import MoPoEVAE
import dataset as data

# Metrics (computed on CPU to avoid MPS float64 limitations)
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance

# ---------------------------------------------------------------------
# Global torch settings for Apple Silicon
# ---------------------------------------------------------------------
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # tolerate unsupported ops on MPS
torch.set_float32_matmul_precision('medium')
torch.set_default_dtype(torch.float32)  # ensure float32 everywhere
torch.set_num_threads(16)               # tune if you want fewer/lower CPU usage

def select_device():
    """Return (accelerator, devices, torch.device) with preference MPS > CUDA > CPU."""
    if torch.backends.mps.is_available():
        return 'mps', 1, torch.device('mps')
    if torch.cuda.is_available():
        return 'gpu', 1, torch.device('cuda:0')
    return 'cpu', 1, torch.device('cpu')

def train(opt):
    # deterministic run if asked
    if opt.det:
        print("Deterministic mode enabled!")
        S = 3407  # https://arxiv.org/abs/2109.08203 :)
        random.seed(S)
        np.random.seed(S)
        torch.manual_seed(S)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(S)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        L.seed_everything(S, workers=True)

    # device selection (MPS > CUDA > CPU)
    accelerator, devices, device = select_device()
    print(f"Using accelerator={accelerator}, devices={devices}, device={device}")

    # 8:1:1 split helper
    def train_val_test_dataset(dataset):
        idx = list(range(len(dataset)))
        train_idx, val_idx = train_test_split(idx, test_size=0.2, shuffle=False, random_state=42)
        val_idx, test_idx = train_test_split(val_idx, test_size=0.5, shuffle=False, random_state=42)
        return Subset(dataset, train_idx), Subset(dataset, val_idx), Subset(dataset, test_idx)

    frequence_L = int(np.ceil(np.log(opt.ws) / np.log(2)))

    # -----------------------------------------------------------------
    # Datasets & Loaders
    # -----------------------------------------------------------------
    print("Creating dataloaders...")
    root = opt.data.rstrip('/') + '/'
    csv_path = f"{root}j3/{opt.imgsize}/csi.csv"

    j3_train = data.WificamDataset(
        csv_path, augPath=opt.augment, windowSize=opt.ws, frequence_L=frequence_L,
        random_sample=opt.random, temporal_encoding=opt.tenc
    )
    j3_val = data.WificamDataset(
        csv_path, augPath='', windowSize=opt.ws, frequence_L=frequence_L,
        random_sample=False, temporal_encoding=opt.tenc
    )
    j3_test = data.WificamDataset(
        csv_path, augPath='', windowSize=opt.ws, frequence_L=frequence_L,
        random_sample=False, temporal_encoding=opt.tenc
    )

    datasetTrainJ3, _, _ = train_val_test_dataset(j3_train)
    _, datasetValJ3, _ = train_val_test_dataset(j3_val)
    _, _, datasetTestJ3 = train_val_test_dataset(j3_test)

    if not opt.test:
        # Train / Val
        dataloader_train = DataLoader(
            ConcatDataset([datasetTrainJ3]),
            batch_size=opt.bs, shuffle=True, num_workers=opt.workers, drop_last=True
        )
        dataloader_val = DataLoader(
            ConcatDataset([datasetValJ3]),
            batch_size=max(1, opt.bs * 8), shuffle=False, num_workers=opt.workers, drop_last=True
        )

        # Model (ensure float32)
        model = MoPoEVAE(
            weight_ll=True, lr=opt.lr, sequence_length=opt.ws, z_dim=opt.zdim,
            frequence_L=frequence_L, aggregate_method=opt.am,
            imgMean=j3_train.imgMean, imgStd=j3_train.imgStd, log=opt.log
        )
        model = model.float()

        # Copy run files
        run_dir = os.path.join("runs", opt.name)
        os.makedirs(run_dir, exist_ok=True)
        os.system(f"cp *.py {run_dir}/")

        print("Training...")
        wandb_logger = (WandbLogger(
            log_model=False, project="EnterYourWandbProjectName",
            entity="EnterYourWandbEntity", config=opt, name=opt.name
        ) if opt.log else None)

        callbacks = [
            ModelCheckpoint(monitor='val_loss', mode='min', save_last=False, filename='bestLoss', dirpath=run_dir),
            ModelCheckpoint(monitor='val_kl',   mode='min', save_last=False, filename='bestKl',   dirpath=run_dir),
            ModelCheckpoint(monitor='val_ll',   mode='max', save_last=False, filename='bestLl',   dirpath=run_dir),
            ModelCheckpoint(monitor='FID',      mode='min', save_last=False, filename='bestFID',  dirpath=run_dir),
            EarlyStopping(monitor="val_loss", mode='min', patience=25, min_delta=10.0, verbose=True),
        ]

        # Lightning Trainer — precision 32, accelerator/devices auto, deterministic if asked
        trainer = L.Trainer(
            accelerator=accelerator,
            devices=devices,
            precision="32-true",
            gradient_clip_val=1.0,
            logger=wandb_logger,
            callbacks=callbacks,
            deterministic=opt.det,
            max_epochs=opt.epochs,
        )

        trainer.fit(model, dataloader_train, dataloader_val)

    else:
        # -----------------------------------------------------------------
        # TEST / RECONSTRUCTION (metrics on CPU to avoid MPS float64 issues)
        # -----------------------------------------------------------------
        print("Reconstructing...")
        dataloader_test = DataLoader(
            datasetTestJ3, batch_size=max(1, opt.bs * 8), shuffle=False,
            num_workers=opt.workers, drop_last=True
        )

        # Map to training device for model weights (ok); we'll do metrics on CPU later
        model = MoPoEVAE.load_from_checkpoint(
            f'runs/{opt.name}/bestLoss.ckpt',
            weight_ll=True, lr=opt.lr, sequence_length=opt.ws, z_dim=opt.zdim,
            frequence_L=frequence_L, aggregate_method=opt.am,
            map_location=device, imgMean=j3_train.imgMean, imgStd=j3_train.imgStd, log=opt.log
        ).float()
        model.to(device).eval()

        # Metrics on CPU (safer for dtype)
        metrics_device = torch.device('cpu')
        FID = FrechetInceptionDistance().to(metrics_device)
        KID = KernelInceptionDistance(subset_size=100, subsets=1000).to(metrics_device)
        ssim_metric = StructuralSimilarityIndexMeasure().to(metrics_device)

        SSIM = np.zeros((len(dataloader_test.dataset)), dtype=np.float32)
        RMSE = np.zeros((len(dataloader_test.dataset)), dtype=np.float32)
        PSNR = np.zeros((len(dataloader_test.dataset)), dtype=np.float32)

        # Means/stds for denorm
        imgMean = model.imgMean.reshape(1, 3, 1, 1).cpu().numpy().astype(np.float32)
        imgStd  = model.imgStd.reshape(1, 3, 1, 1).cpu().numpy().astype(np.float32)

        idx = 0
        from tqdm import tqdm
        for batch in tqdm(dataloader_test):
            spectrogram, image = batch
            spectrogram_time, spectrogram_val = spectrogram
            image_time, image_val = image

            # move batch to model device (MPS/GPU/CPU) in float32
            spectrogram = (spectrogram_time.to(device), spectrogram_val.to(device))
            image = (image_time.to(device), image_val.to(device))

            with torch.no_grad():
                # decode from CSI-only (subset [0])
                reconstruction = model.decode(model.encode_subset([spectrogram, image], [0]))[1][0][1]
            # back to NumPy for postproc
            image_np = image[1].permute(0, 2, 3, 1).cpu().numpy().astype(np.float32)
            recon_np = reconstruction.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32)

            for i in range(len(recon_np)):
                data_sample = image_np[i][..., ::-1]   # RGB->BGR for OpenCV
                pred_sample = recon_np[i][..., ::-1]

                # to CHW
                data_sample = data_sample.transpose(2, 0, 1)
                pred_sample = pred_sample.transpose(2, 0, 1)

                # de-normalize
                data_sample = data_sample * imgStd + imgMean
                pred_sample = pred_sample * imgStd + imgMean

                # clip [0,1]
                data_sample = np.clip(data_sample, 0, 1)
                pred_sample = np.clip(pred_sample, 0, 1)

                # update metrics on CPU
                # FID/KID expect uint8 images with channel-first
                FID.update(torch.tensor(pred_sample, dtype=torch.uint8, device=metrics_device), real=True)
                FID.update(torch.tensor(data_sample, dtype=torch.uint8, device=metrics_device),  real=False)
                KID.update(torch.tensor(pred_sample, dtype=torch.uint8, device=metrics_device), real=True)
                KID.update(torch.tensor(data_sample, dtype=torch.uint8, device=metrics_device),  real=False)

                # SSIM on float32 [0,1]
                ssim_val = ssim_metric(
                    torch.tensor(pred_sample, dtype=torch.float32, device=metrics_device),
                    torch.tensor(data_sample, dtype=torch.float32, device=metrics_device)
                ).item()
                SSIM[idx] = ssim_val

                # RMSE / PSNR on uint8 [0..255]
                data_u8 = (data_sample * 255.0).astype(np.uint8)
                pred_u8 = (pred_sample * 255.0).astype(np.uint8)
                RMSE[idx] = float(np.sqrt(np.mean((data_u8.astype(np.float32) - pred_u8.astype(np.float32)) ** 2)))
                PSNR[idx] = float(cv2.PSNR(data_u8.transpose(1, 2, 0), pred_u8.transpose(1, 2, 0)))

                # save side-by-side preview (optional)
                # drop batch dim already; back to HWC for OpenCV
                real_hwc = data_u8.transpose(1, 2, 0)
                fake_hwc = pred_u8.transpose(1, 2, 0)
                side = np.concatenate((real_hwc, fake_hwc), axis=1)

                out_dir = os.path.join("runs", opt.name, "out")
                os.makedirs(os.path.join(out_dir, "combined"), exist_ok=True)
                os.makedirs(os.path.join(out_dir, "real"), exist_ok=True)
                os.makedirs(os.path.join(out_dir, "fake"), exist_ok=True)
                cv2.imwrite(os.path.join(out_dir, "combined", f"{idx}.png"), side)
                cv2.imwrite(os.path.join(out_dir, "real",     f"{idx}.png"), real_hwc)
                cv2.imwrite(os.path.join(out_dir, "fake",     f"{idx}.png"), fake_hwc)

                idx += 1

        fid = float(FID.compute().item())
        kid, kid_std = KID.compute()
        kid = float(kid.item())
        kid_std = float(kid_std.item())
        ssim_mean = float(np.mean(SSIM))
        rmse_mean = float(np.mean(RMSE))
        psnr_mean = float(np.mean(PSNR))

        print(
            f"FID: {fid:.4f}  KID: {kid:.4f} +- {kid_std:.4f}  "
            f"SSIM: {ssim_mean:.4f}  RMSE: {rmse_mean:.4f}  PSNR: {psnr_mean:.4f}"
        )

        run_dir = os.path.join("runs", opt.name)
        with open(os.path.join(run_dir, "metrics.txt"), "w") as f:
            f.write(f"FID: {fid}\n")
            f.write(f"KID: {kid} {kid_std}\n")
            f.write(f"SSIM: {ssim_mean}\n")
            f.write(f"RMSE: {rmse_mean}\n")
            f.write(f"PSNR: {psnr_mean}\n")

        np.savetxt(os.path.join(run_dir, "SSIM.txt"), SSIM, fmt="%.4f")
        np.savetxt(os.path.join(run_dir, "RMSE.txt"), RMSE, fmt="%.4f")
        np.savetxt(os.path.join(run_dir, "PSNR.txt"), PSNR, fmt="%.4f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--lr', type=float, default=1e-3, help='optimizer learning rate')
    parser.add_argument('--epochs', type=int, default=100, help='number of epochs')
    parser.add_argument('--imgsize', type=int, default=640, help='image size (320 or 640)')
    parser.add_argument('--zdim', type=int, default=128, help='latent dimension')
    parser.add_argument('--bs', type=int, default=32, help='total batch size')
    parser.add_argument('--ws', type=int, default=151, help='spectrogram window size (WiFi packets)')
    parser.add_argument('--workers', type=int, default=8, help='dataloader workers')
    parser.add_argument('--device', default='auto', help='legacy arg (ignored); device is auto-selected')
    parser.add_argument('--name', default='default', help='run name')
    parser.add_argument('--data', default='data/wificam/', help='data directory')
    parser.add_argument('--augment', default='', type=str, metavar='PATH', help='path to augmentation parameters (default: none)')
    parser.add_argument('--test', action='store_true', help='perform reconstruction and evaluation only')
    parser.add_argument('--am', default='concat', choices=['uniform', 'gaussian', 'concat'], type=str, help='aggregation method')
    parser.add_argument('--random', action='store_true', help='random image sampling within CSI window')
    parser.add_argument('--tenc', action='store_true', help='use temporal encoding')
    parser.add_argument('--det', action='store_true', help='enable deterministic behavior')
    parser.add_argument('--log', action='store_true', help='enable wandb logging')
    opt = parser.parse_args()
    print(opt)

    train(opt)

    # training (C+T baseline):
    # python train.py --name mopoevae_ct --data data/wificam/ --epochs 50 --imgsize 320 --ws 151 --bs 16 --workers 2 --am concat --tenc

    # testing:
    # python train.py --name mopoevae_ct --data data/wificam/ --imgsize 320 --ws 151 --bs 16 --workers 2 --am concat --tenc --test

    # video from images:
    # ffmpeg -framerate 10 -pattern_type glob -i 'runs/mopoevae_ct/out/combined/*.png' -pix_fmt yuv420p demo.mp4
