"""Full-reference evaluation (PSNR / SSIM) of LL-DAWGNet on a paired test set.

Folder layout:  <TEST_DIR>/input/*.png  and  <TEST_DIR>/target/*.png  (same file names, sorted)
Images are processed at full resolution (no resizing or cropping).

Usage:
    python test.py --weights weights/lldawgnet.pth --data <TEST_DIR> [--save results/lowlight]
"""
import argparse
import os

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader

from metrics import psnr, ssim_matlab
from models import LLDAWGNet
from utils.data_loader import get_test_data
from utils.model_utils_clean import load_weights


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True, help="folder with input/ and target/")
    p.add_argument("--save", default="", help="folder to save enhanced images (optional)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    model = LLDAWGNet().to(args.device)
    load_weights(model, args.weights, args.device)
    model.eval()

    ds = get_test_data(args.data, {"patch_size": [256, 256]})
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    if args.save:
        os.makedirs(args.save, exist_ok=True)

    psnrs, ssims = [], []
    with torch.no_grad():
        for i, (inp, tar) in enumerate(loader):
            inp, tar = inp.to(args.device), tar.to(args.device)
            out = model(inp).clamp(0, 1)
            name = os.path.basename(ds.inp_filenames[i])
            psnrs.append(psnr(out, tar)); ssims.append(ssim_matlab(out, tar))
            print(f"{name}: PSNR {psnrs[-1]:.4f}  SSIM {ssims[-1]:.4f}")
            if args.save:
                torchvision.utils.save_image(out.cpu(), os.path.join(args.save, os.path.splitext(name)[0] + ".png"))

    print(f"\nImages: {len(psnrs)}")
    print(f"PSNR: {np.mean(psnrs):.4f} dB (std {np.std(psnrs):.4f})")
    print(f"SSIM: {np.mean(ssims):.4f} (std {np.std(ssims):.4f})")


if __name__ == "__main__":
    main()
