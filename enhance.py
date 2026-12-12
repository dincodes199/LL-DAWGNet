"""Enhance every image in a folder with LL-DAWGNet (no reference needed).

Usage:
    python enhance.py --weights weights/lldawgnet.pth --input <folder> --output <folder>
"""
import argparse
import os

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.utils import save_image

from models import LLDAWGNet
from utils.model_utils_clean import load_weights

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    model = LLDAWGNet().to(args.device)
    load_weights(model, args.weights, args.device)
    model.eval()
    os.makedirs(args.output, exist_ok=True)

    files = sorted(f for f in os.listdir(args.input) if f.lower().endswith(EXTS))
    with torch.no_grad():
        for f in files:
            x = TF.to_tensor(Image.open(os.path.join(args.input, f)).convert("RGB")).unsqueeze(0).to(args.device)
            y = model(x).clamp(0, 1)
            save_image(y.cpu(), os.path.join(args.output, os.path.splitext(f)[0] + ".png"))
            print("saved", f)


if __name__ == "__main__":
    main()
