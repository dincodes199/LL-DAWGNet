"""Training script for LL-DAWGNet (same recipe as the released checkpoint).

Usage:
    python train.py --opt options/train_lowlight.yml
"""
import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from pytorch_msssim import MS_SSIM
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm
from warmup_scheduler import GradualWarmupScheduler

from models import LLDAWGNet
from utils.data_loader import get_training_data, get_validation_data
from utils.dir_utils import get_last_path, mkdir
from utils.image_utils import torchPSNR, torchSSIM
from utils.model_utils import (load_best_metrics, load_checkpoint, load_optim,
                               load_start_epoch, network_parameters)


def count_flops(model, device, size=256):
    """FLOPs in the paper's convention (thop MACs), on a size x size input."""
    try:
        import copy
        from thop import profile
        x = torch.rand(1, 3, size, size, device=device)
        macs, _ = profile(copy.deepcopy(model).eval(), inputs=(x,), verbose=False)
        return f"{macs / 1e9:.2f}G"
    except Exception as e:  # thop is optional
        return f"n/a ({e})"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--opt", default="options/train_lowlight.yml")
    args = parser.parse_args()
    with open(args.opt) as f:
        opt = yaml.safe_load(f)
    train_opt, optim_opt = opt["TRAINING"], opt["OPTIM"]

    # GPU selection must happen before CUDA is initialised
    if "GPU" in opt and torch.cuda.is_available():
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", ",".join(str(i) for i in opt["GPU"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seed = opt.get("SEED", 4)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

    model_name = train_opt["MODEL_NAME"]
    model_dir = os.path.join(train_opt["SAVE_DIR"], model_name, "models")
    result_dir = os.path.join(train_opt["SAVE_DIR"], model_name, "results")
    mkdir(model_dir); mkdir(result_dir)

    model = LLDAWGNet().to(device)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    optimizer = optim.Adam(model.parameters(), lr=float(optim_opt["LR_INITIAL"]),
                           betas=(0.9, 0.999), eps=1e-8)
    warmup_epochs = 3
    cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, optim_opt["EPOCHS"] - warmup_epochs,
                                                  eta_min=float(optim_opt["LR_MIN"]))
    scheduler = GradualWarmupScheduler(optimizer, multiplier=1, total_epoch=warmup_epochs,
                                       after_scheduler=cosine)
    scheduler.step()

    mse = nn.MSELoss().to(device)
    msssim = MS_SSIM(win_size=11, win_sigma=1.5, data_range=1, size_average=True, channel=3).to(device)

    start_epoch, best_psnr, best_ssim = 1, 0.0, 0.0
    best_epoch_psnr = best_epoch_ssim = 0
    if train_opt.get("RESUME", False):
        path = get_last_path(model_dir, "_latest.pth")
        load_checkpoint(model, path)
        start_epoch = load_start_epoch(path) + 1
        best_psnr, best_ssim = load_best_metrics(path)
        load_optim(optimizer, path)
        for _ in range(1, start_epoch):
            scheduler.step()

    train_loader = DataLoader(get_training_data(train_opt["TRAIN_DIR"], {"patch_size": train_opt["TRAIN_PS"]}),
                              batch_size=optim_opt["BATCH"], shuffle=True,
                              num_workers=train_opt["NUM_WORKS"], drop_last=False)
    val_loader = DataLoader(get_validation_data(train_opt["VAL_DIR"], {"patch_size": train_opt["VAL_PS"]}),
                            batch_size=1, shuffle=False, num_workers=train_opt["NUM_WORKS"])

    print(f"Model: {model_name} | params: {network_parameters(model)} | "
          f"FLOPs (256x256): {count_flops(model, device)} | device: {device}")
    print(f"Epochs {start_epoch}-{optim_opt['EPOCHS']} | batch {optim_opt['BATCH']} | "
          f"patch {train_opt['TRAIN_PS']}")

    def ckpt(epoch, with_optim):
        d = {"epoch": epoch, "state_dict": model.state_dict(), "PSNR": best_psnr, "SSIM": best_ssim}
        if with_optim:
            d["optimizer"] = optimizer.state_dict()
        return d

    t0 = time.time()
    for epoch in range(start_epoch, optim_opt["EPOCHS"] + 1):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}")
        for inp, tar in pbar:
            inp, tar = inp.to(device), tar.to(device)
            optimizer.zero_grad()
            out = model(inp)
            loss = mse(out, tar) + 0.2 * (1 - msssim(out, tar))
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        if epoch % train_opt["VAL_INTERVAL"] == 0:
            model.eval()
            psnrs, ssims = [], []
            with torch.no_grad():
                for ii, (inp, tar) in enumerate(val_loader):
                    inp, tar = inp.to(device), tar.to(device)
                    out = model(inp)
                    psnrs.append(torchPSNR(out, tar).item())
                    ssims.append(torchSSIM(out, tar).item())
                    if ii == 0:
                        save_image(torch.cat((inp[0], out[0].clamp(0, 1), tar[0]), -1),
                                   os.path.join(result_dir, f"{epoch}.png"))
            psnr, ssim = float(np.mean(psnrs)), float(np.mean(ssims))
            if psnr > best_psnr:
                best_psnr, best_epoch_psnr = psnr, epoch
                torch.save(ckpt(epoch, False), os.path.join(model_dir, "model_bestPSNR.pth"))
            if ssim > best_ssim:
                best_ssim, best_epoch_ssim = ssim, epoch
                torch.save(ckpt(epoch, False), os.path.join(model_dir, "model_bestSSIM.pth"))
            print(f"[val] epoch {epoch}: PSNR {psnr:.4f} (best {best_psnr:.4f} @ {best_epoch_psnr}) | "
                  f"SSIM {ssim:.4f} (best {best_ssim:.4f} @ {best_epoch_ssim})")
            if train_opt.get("SAVE_EVERY_VAL", False):
                torch.save(ckpt(epoch, True), os.path.join(model_dir, f"epoch{epoch}.pth"))

        scheduler.step()
        print(f"[train] epoch {epoch}: loss {epoch_loss:.4f} | lr {optimizer.param_groups[0]['lr']:.6f}")
        torch.save(ckpt(epoch, True), os.path.join(model_dir, "model_latest.pth"))

    print(f"Total training time: {(time.time() - t0) / 3600:.1f} h")


if __name__ == "__main__":
    main()
