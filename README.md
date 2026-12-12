# LL-DAWGNet: Degradation-Adaptive Wavelet-Gradient Network for Low-Light Remote Sensing Image Enhancement

Official PyTorch implementation of **LL-DAWGNet**, published in *Pattern Recognition. ICPR 2026 International Workshops*, LNCS vol. 17112, pp. 624–638, Springer. [[Paper]](https://link.springer.com/chapter/10.1007/978-3-032-39385-2_44)

LL-DAWGNet is a compact network for low-light remote sensing image enhancement (0.89M parameters). It first extracts low-light prior cues (illumination deficit, colour-balance residual, saturation, intensity and local contrast) and a compact degradation-condition vector. This condition then controls:

- a light illumination–frequency adapter before the U-Net,
- degradation-adaptive wavelet sub-band weighting inside each block,
- Sobel-gradient feature refinement,
- degradation-aware gated skip fusion.

The output is a learned residual added to the adapted input.

| Dataset | Params | FLOPs (256×256) | PSNR | SSIM |
|---|---|---|---|---|
| iSAID-dark | 0.89M (891,786) | 7.67G | 25.48 | 0.799 |

FLOPs follow the paper's convention: the MAC count reported by thop.

## Installation

```bash
git clone https://github.com/dincodes199/LL-DAWGNet.git
cd LL-DAWGNet
pip install -r requirements.txt
```

## Pretrained model

Download `lldawgnet.pth` from the [Releases](../../releases) page and put it in `weights/`.

## Data

Paired data are read from `input/` and `target/` sub-folders with matching, sorted file names:

```
datasets/<dataset>/
├── train_data/{input,target}/
└── val_data/{input,target}/
```

## Test (PSNR / SSIM)

```bash
python test.py --weights weights/lldawgnet.pth --data datasets/iSAID-dark/test --save results/test
```

## Enhance your own images

```bash
python enhance.py --weights weights/lldawgnet.pth --input path/to/images --output results/mine
```

## Train

```bash
python train.py --opt options/train_lowlight.yml
```

Loss: MSE + 0.2 x (1 - MS-SSIM). Adam (lr 8e-4, cosine decay to 1e-6 after 3 warm-up epochs), batch 8, 256x256 patches, 500 epochs, seed 4.

The released checkpoint `lldawgnet.pth` reproduces Table 1 of the paper on the 66-image iSAID-dark validation set (25.48 dB / 0.799 with `test.py`).

## Citation

```bibtex
@inproceedings{kumar2026lldawgnet,
  title     = {{LL-DAWGNet}: Degradation-Adaptive Wavelet-Gradient Network for Low-Light Remote Sensing Image Enhancement},
  author    = {Kumar, Koyyada Dinesh and Phogat, Sourav and Sahoo, Sujit Kumar},
  booktitle = {Pattern Recognition. ICPR 2026 International Workshops},
  editor    = {Sintorn, Ida-Maria and Pal, Umapada and Lu, Shijian},
  series    = {Lecture Notes in Computer Science},
  volume    = {17112},
  pages     = {624--638},
  publisher = {Springer, Cham},
  year      = {2026},
  doi       = {10.1007/978-3-032-39385-2_44}
}
```

## Contact

Koyyada Dinesh Kumar, Indian Institute of Technology Goa.
