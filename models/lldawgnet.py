"""
LL-DAWGNet: Low-Light Degradation-Adaptive Wavelet-Gradient Network
for Low-Light Image Enhancement.

This version is adapted from the earlier DAW-GNet+ underwater enhancement code.
The important low-light change is that underwater-specific cues such as
"red deficit" are replaced with illumination/exposure-aware cues.

Core idea:
    Low-light images usually suffer from:
        1. under-exposure / illumination deficiency,
        2. low contrast,
        3. color imbalance,
        4. weak edges and texture details,
        5. possible noise amplification during enhancement.

    Therefore, the network first extracts simple low-light prior maps and a
    compact degradation condition vector. This condition vector controls:
        - low/high-frequency spectral adaptation before the U-Net,
        - wavelet subband weighting inside the network,
        - Sobel-gradient feature refinement,
        - degradation-aware gated skip fusion.

Input range:
    Images must be in [0, 1].
    If your dataloader gives 0--255 images, divide by 255.0.

Basic usage:
    model = build_net(feature_channels=32)
    out = model(input)

Multi-output usage:
    model = build_net(feature_channels=32, multi_out=True)
    outputs = model(input)  # [1/4, 1/2, full]

Recommended first run:
    feature_channels=32
    clamp_output=False during training
    clamp_output=True during validation/inference if needed
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Basic layers
# ============================================================

class SepConv(nn.Module):
    """Depthwise separable convolution for lightweight feature extraction."""
    def __init__(
        self,
        in_channel,
        out_channel,
        kernel_size=3,
        stride=1,
        bias=True,
        padding_mode="zeros",
        act=False,
    ):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channel,
            in_channel,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            groups=in_channel,
            bias=bias,
            padding_mode=padding_mode,
        )
        self.pointwise = nn.Conv2d(
            in_channel,
            out_channel,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=bias,
        )
        self.act = nn.LeakyReLU(0.1, inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.pointwise(self.depthwise(x)))


class DWSHINBlock(nn.Module):
    """
    Depthwise-Separable Half Instance Normalization block.

    Why this is useful for image enhancement:
        - depthwise separable conv keeps the model lightweight,
        - half instance normalization stabilizes features,
        - the unnormalized half helps preserve image/color information,
        - residual connection improves training stability.
    """
    def __init__(self, in_size, out_size, kernel_size=3, relu_slope=0.1):
        super().__init__()
        self.identity = nn.Conv2d(in_size, out_size, kernel_size=1, stride=1, padding=0)
        self.conv_1 = SepConv(in_size, out_size, kernel_size=kernel_size, bias=True)
        self.relu_1 = nn.LeakyReLU(relu_slope, inplace=True)
        self.conv_2 = SepConv(out_size, out_size, kernel_size=kernel_size, bias=True)
        self.relu_2 = nn.LeakyReLU(relu_slope, inplace=True)
        self.norm = nn.InstanceNorm2d(out_size // 2, affine=True)

    def forward(self, x):
        out = self.conv_1(x)
        out_1, out_2 = torch.chunk(out, 2, dim=1)
        out = torch.cat([self.norm(out_1), out_2], dim=1)
        out = self.relu_1(out)
        out = self.relu_2(self.conv_2(out))
        return out + self.identity(x)


class ChannelAttention(nn.Module):
    """Lightweight channel attention."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.net(x)


# ============================================================
# Low-light prior and degradation cues
# ============================================================

class GrayWorldRetinex(nn.Module):
    """
    Gray-world + log-Retinex style color-balance prior.

    In low-light enhancement, this is not used as a final enhanced image.
    It is only a weak color/illumination prior. The network learns how much
    it should trust this prior.
    """
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        x = torch.clamp(x, 0.0, 1.0)

        mean = x.mean(dim=(2, 3), keepdim=True)
        gray_mean = mean.mean(dim=1, keepdim=True)
        gain = gray_mean / (mean + self.eps)
        x_wb = x * gain

        x_log = torch.log(torch.clamp(x_wb, min=self.eps))
        x_log = x_log - x_log.mean(dim=(2, 3), keepdim=True)
        x_out = torch.exp(x_log)

        x_min = x_out.amin(dim=(2, 3), keepdim=True)
        x_max = x_out.amax(dim=(2, 3), keepdim=True)
        x_out = (x_out - x_min) / (x_max - x_min + self.eps)
        return torch.clamp(x_out, 0.0, 1.0)


class LowLightPriorCueExtractor(nn.Module):
    """
    Builds lightweight low-light prior maps and a tiny degradation vector.

    Prior maps have 13 channels:
        original RGB              -> 3
        color-balanced RGB        -> 3
        color-balance residual    -> 3
        illumination deficit      -> 1
        saturation                -> 1
        intensity                 -> 1
        local contrast            -> 1
        total                     -> 13

    This replaces the underwater-specific red-deficit cue with an
    illumination-deficit cue.
    """
    def __init__(self, cond_dim=16, dark_threshold=0.5):
        super().__init__()
        self.wb = GrayWorldRetinex()
        self.dark_threshold = dark_threshold

        # stats: mean_rgb(3), std_rgb(3), cb_res_mean(3),
        # illum_deficit(1), saturation(1), intensity(1), contrast(1) = 13
        self.fc = nn.Sequential(
            nn.Linear(13, 32),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(32, cond_dim),
            nn.Tanh(),
        )

        # Learnable fusion of raw and color-balanced image.
        # Starts close to raw image: sigmoid(-2) - 0.12.
        self.cb_alpha = nn.Parameter(torch.ones(1, 3, 1, 1) * -2.0)

    @staticmethod
    def local_contrast(x):
        gray = x.mean(dim=1, keepdim=True)
        mean = F.avg_pool2d(gray, kernel_size=3, stride=1, padding=1)
        mean2 = F.avg_pool2d(gray * gray, kernel_size=3, stride=1, padding=1)
        return torch.sqrt(torch.clamp(mean2 - mean * mean, min=0.0) + 1e-6)

    def forward(self, x):
        x = torch.clamp(x, 0.0, 1.0)

        # Weak color/illumination prior.
        x_cb = self.wb(x)
        cb_res = torch.abs(x_cb - x)

        max_rgb = x.max(dim=1, keepdim=True).values
        min_rgb = x.min(dim=1, keepdim=True).values

        # Illumination/intensity cue.
        intensity = x.mean(dim=1, keepdim=True)

        # Low-light specific cue.
        # This highlights dark regions instead of red-channel attenuation.
        illum_deficit = torch.clamp(self.dark_threshold - intensity, min=0.0) / self.dark_threshold

        # Saturation and local contrast are useful for low-light images because
        # dark images often have weak color separation and weak local structure.
        saturation = (max_rgb - min_rgb) / (max_rgb + 1e-6)
        contrast = self.local_contrast(x)

        prior_maps = torch.cat(
            [x, x_cb, cb_res, illum_deficit, saturation, intensity, contrast],
            dim=1,
        )

        mean_rgb = x.mean(dim=(2, 3))
        std_rgb = x.std(dim=(2, 3), unbiased=False)
        cb_res_mean = cb_res.mean(dim=(2, 3))
        stats = torch.cat(
            [
                mean_rgb,
                std_rgb,
                cb_res_mean,
                illum_deficit.mean(dim=(2, 3)),
                saturation.mean(dim=(2, 3)),
                intensity.mean(dim=(2, 3)),
                contrast.mean(dim=(2, 3)),
            ],
            dim=1,
        )

        cond = self.fc(stats)
        alpha = torch.sigmoid(self.cb_alpha)
        x_base = alpha * x_cb + (1.0 - alpha) * x

        aux = {
            "color_balanced": x_cb,
            "color_balance_residual": cb_res,
            "illumination_deficit": illum_deficit,
            "saturation": saturation,
            "intensity": intensity,
            "local_contrast": contrast,
            "prior_maps": prior_maps,
            "cb_alpha": alpha.detach(),
            "stats": stats.detach(),
        }
        return x_base, prior_maps, cond, aux


# ============================================================
# Lightweight illumination-frequency adapter before the U-Net
# ============================================================

class LiteIlluminationFrequencyAdapter(nn.Module):
    """
    Lightweight pre-U-Net adapter for low-light enhancement.

    It uses the 13-channel low-light prior maps to create an adaptive base image.
    It separates low-frequency and high-frequency components:
        low  -> illumination, color balance, global exposure
        high -> edges, texture, details

    A degradation condition vector controls how much low/high information is used.
    """
    def __init__(self, in_channels=13, mid_channels=24, cond_dim=16):
        super().__init__()
        self.entry = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            SepConv(mid_channels, mid_channels, kernel_size=3, act=True),
        )

        self.low_branch = nn.Sequential(
            SepConv(mid_channels, mid_channels, kernel_size=3, act=True),
            SepConv(mid_channels, mid_channels, kernel_size=3, act=True),
        )
        self.high_branch = nn.Sequential(
            SepConv(mid_channels, mid_channels, kernel_size=3, act=True),
            SepConv(mid_channels, mid_channels, kernel_size=5, act=True),
        )

        self.cond_gate = nn.Linear(cond_dim, mid_channels)
        nn.init.zeros_(self.cond_gate.weight)
        nn.init.zeros_(self.cond_gate.bias)

        self.ca = ChannelAttention(mid_channels)
        self.to_rgb = nn.Conv2d(mid_channels, 3, kernel_size=3, stride=1, padding=1)
        self.scale = nn.Parameter(torch.ones(1, 3, 1, 1) * 0.1)

    def forward(self, x_base, prior_maps, cond):
        f = self.entry(prior_maps)

        # Low-frequency part: exposure/color/global illumination.
        low_base = F.avg_pool2d(f, kernel_size=5, stride=1, padding=2)

        # High-frequency part: detail/edges/textures.
        high_base = f - low_base

        low = self.low_branch(low_base)
        high = self.high_branch(high_base)

        gate = torch.sigmoid(self.cond_gate(cond)).unsqueeze(-1).unsqueeze(-1)
        f = (1.0 - gate) * low + gate * high
        f = self.ca(f)

        residual = self.to_rgb(f) * self.scale
        x_adapted = x_base + residual
        return x_adapted


# ============================================================
# Degradation-adaptive wavelet block
# ============================================================

class AdaptiveWaveletBlock(nn.Module):
    """
    Haar wavelet enhancement with degradation-adaptive subband weights.

    LL mainly carries smooth illumination/color information.
    LH, HL, and HH carry edge/detail/fine structure information.

    The condition vector predicts four weights for the four subbands.
    """
    def __init__(self, channels, cond_dim=16):
        super().__init__()
        self.channels = channels

        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]], dtype=torch.float32)
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]], dtype=torch.float32)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)
        kernel = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
        kernel = kernel.repeat(channels, 1, 1, 1)
        self.register_buffer("haar_kernel", kernel)

        self.band_gate = nn.Linear(cond_dim, 4)
        nn.init.zeros_(self.band_gate.weight)
        nn.init.zeros_(self.band_gate.bias)

        self.fuse = nn.Conv2d(4 * channels, channels, kernel_size=1, bias=False)
        self.post = DWSHINBlock(channels, channels, kernel_size=3)
        self.scale = nn.Parameter(torch.ones(1, channels, 1, 1) * 0.1)

    def forward(self, x, cond):
        b, c, h, w = x.shape

        pad_h = h % 2
        pad_w = w % 2
        if pad_h != 0 or pad_w != 0:
            x_pad = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        else:
            x_pad = x

        hp, wp = x_pad.shape[-2:]
        dwt = F.conv2d(x_pad, self.haar_kernel, stride=2, groups=c)
        dwt = dwt.view(b, c, 4, hp // 2, wp // 2)

        weights = 1.0 + 0.5 * torch.tanh(self.band_gate(cond))
        weights = weights.view(b, 1, 4, 1, 1)
        dwt = dwt * weights

        dwt = dwt.view(b, 4 * c, hp // 2, wp // 2)
        y = self.fuse(dwt)
        y = self.post(y)
        y = F.interpolate(y, size=(hp, wp), mode="bilinear", align_corners=False)
        y = y[:, :, :h, :w]

        return x + self.scale * y


# ============================================================
# Degradation-adaptive Sobel gradient fusion
# ============================================================

class GetGradient(nn.Module):
    """Fixed Sobel gradient magnitude extraction."""
    def __init__(self, dim):
        super().__init__()
        kernel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32
        ).unsqueeze(0).unsqueeze(0)
        kernel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
        ).unsqueeze(0).unsqueeze(0)
        self.register_buffer("kernel_y", kernel_y.repeat(dim, 1, 1, 1))
        self.register_buffer("kernel_x", kernel_x.repeat(dim, 1, 1, 1))
        self.dim = dim

    def forward(self, x):
        grad_x = F.conv2d(x, self.kernel_x, padding=1, groups=self.dim)
        grad_y = F.conv2d(x, self.kernel_y, padding=1, groups=self.dim)
        grad = torch.sqrt(grad_x * grad_x + grad_y * grad_y + 1e-6)
        return grad


class DegradationAdaptiveSGFB(nn.Module):
    """
    Sobel Gradient Fusion Block with degradation-adaptive strength.

    For low-light enhancement, this helps recover weak structures without
    applying blind sharpening everywhere.
    """
    def __init__(self, channels, cond_dim=16):
        super().__init__()
        self.pre = DWSHINBlock(channels, channels, kernel_size=3)
        self.post = DWSHINBlock(channels, channels, kernel_size=3)
        self.grad = GetGradient(channels)
        self.grad_gate = nn.Sequential(
            SepConv(channels, channels, kernel_size=3, bias=False),
            nn.Sigmoid(),
        )

        self.alpha = nn.Parameter(torch.zeros(1), requires_grad=True)
        self.cond_alpha = nn.Linear(cond_dim, 1)
        nn.init.zeros_(self.cond_alpha.weight)
        nn.init.zeros_(self.cond_alpha.bias)

    def forward(self, x, cond):
        f0 = self.pre(x)
        g = self.grad(f0)
        m = self.grad_gate(g)

        a = torch.sigmoid(self.alpha + self.cond_alpha(cond)).view(-1, 1, 1, 1)
        f1 = a * (m * f0) + (1.0 - a) * f0
        return self.post(f1)


# ============================================================
# Strip context for bottleneck only
# ============================================================

class StripContext(nn.Module):
    """
    Cheap long-range context using horizontal and vertical depthwise strip convolutions.

    In low-light enhancement, this helps model large smooth illumination regions.
    """
    def __init__(self, channels, kernel_size=7):
        super().__init__()
        pad = kernel_size // 2
        self.h = nn.Conv2d(
            channels,
            channels,
            kernel_size=(1, kernel_size),
            padding=(0, pad),
            groups=channels,
            bias=True,
        )
        self.v = nn.Conv2d(
            channels,
            channels,
            kernel_size=(kernel_size, 1),
            padding=(pad, 0),
            groups=channels,
            bias=True,
        )
        self.pw = nn.Conv2d(channels, channels, kernel_size=1)
        self.scale = nn.Parameter(torch.ones(1, channels, 1, 1) * 0.1)

    def forward(self, x):
        y = self.pw(self.v(self.h(x)))
        return x + self.scale * y


# ============================================================
# Main low-light DAWG blocks
# ============================================================

class LLDAWGBlock(nn.Module):
    """Low-Light Degradation-Adaptive Wavelet-Gradient Block."""
    def __init__(self, channels, cond_dim=16):
        super().__init__()
        self.wavelet = AdaptiveWaveletBlock(channels, cond_dim=cond_dim)
        self.sgfb = DegradationAdaptiveSGFB(channels, cond_dim=cond_dim)
        self.mix = nn.Parameter(torch.tensor(0.5))

    def forward(self, x, cond):
        res = x
        x = self.wavelet(x, cond)
        x = self.sgfb(x, cond)
        mix = torch.sigmoid(self.mix)
        return mix * x + (1.0 - mix) * res


class BottleneckLLDAWGBlock(nn.Module):
    """LL-DAWG block plus strip context at the bottleneck."""
    def __init__(self, channels, cond_dim=16):
        super().__init__()
        self.block = LLDAWGBlock(channels, cond_dim=cond_dim)
        self.strip = StripContext(channels, kernel_size=7)
        self.refine = DWSHINBlock(channels, channels, kernel_size=3)

    def forward(self, x, cond):
        x = self.block(x, cond)
        x = self.strip(x)
        x = self.refine(x)
        return x


# ============================================================
# U-Net scale operations and gated skip fusion
# ============================================================

class Downsample(nn.Module):
    """Conv + PixelUnshuffle downsample. C -> 2C, H/W -> H/2/W/2."""
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    """Conv + PixelShuffle upsample. C -> C/2, H/W -> 2H/2W."""
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class GatedSkipFusion(nn.Module):
    """
    Degradation-aware gated skip fusion.

    In low-light enhancement, encoder skip features may contain dark/noisy information.
    The gate controls how much skip information should pass to the decoder.
    """
    def __init__(self, channels, cond_dim=16):
        super().__init__()
        self.gate_feat = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=True)
        self.gate_cond = nn.Linear(cond_dim, channels)
        nn.init.zeros_(self.gate_cond.weight)
        nn.init.zeros_(self.gate_cond.bias)
        self.refine = SepConv(channels, channels, kernel_size=3, act=True)

    def forward(self, dec, skip, cond):
        gate = self.gate_feat(torch.cat([dec, skip], dim=1))
        gate = gate + self.gate_cond(cond).unsqueeze(-1).unsqueeze(-1)
        gate = torch.sigmoid(gate)
        out = gate * dec + (1.0 - gate) * skip
        return self.refine(out)


# ============================================================
# Complete LL-DAWGNet
# ============================================================

class LLDAWGNet(nn.Module):
    """
    Lightweight low-light enhancement network.

    Suggested settings:
        feature_channels=24  -> very small
        feature_channels=32  -> recommended first run
        feature_channels=40  -> stronger, still compact
    """
    def __init__(
        self,
        in_channels=3,
        feature_channels=32,
        cond_dim=16,
        adapter_channels=24,
        clamp_output=False,
        dark_threshold=0.5,
    ):
        super().__init__()
        if feature_channels % 8 != 0:
            raise ValueError("feature_channels should be divisible by 8: use 24, 32, 40, 48.")

        self.clamp_output = clamp_output
        self.prior = LowLightPriorCueExtractor(cond_dim=cond_dim, dark_threshold=dark_threshold)
        self.adapter = LiteIlluminationFrequencyAdapter(
            in_channels=13,
            mid_channels=adapter_channels,
            cond_dim=cond_dim,
        )

        c = feature_channels
        self.first = nn.Conv2d(in_channels, c, kernel_size=3, stride=1, padding=1)

        self.encoder1 = LLDAWGBlock(c, cond_dim=cond_dim)
        self.down1 = Downsample(c)

        self.encoder2 = LLDAWGBlock(c * 2, cond_dim=cond_dim)
        self.down2 = Downsample(c * 2)

        self.bottleneck = BottleneckLLDAWGBlock(c * 4, cond_dim=cond_dim)

        self.up1 = Upsample(c * 4)
        self.fuse1 = GatedSkipFusion(c * 2, cond_dim=cond_dim)
        self.decoder1 = LLDAWGBlock(c * 2, cond_dim=cond_dim)

        self.up2 = Upsample(c * 2)
        self.fuse2 = GatedSkipFusion(c, cond_dim=cond_dim)
        self.decoder2 = LLDAWGBlock(c, cond_dim=cond_dim)

        self.out = nn.Conv2d(c, in_channels, kernel_size=3, stride=1, padding=1)
        self.res_scale = nn.Parameter(torch.ones(1, in_channels, 1, 1) * 0.1)

    @staticmethod
    def pad_to_multiple_of(x, multiple=4):
        _, _, h, w = x.shape
        pad_h = (multiple - h % multiple) % multiple
        pad_w = (multiple - w % multiple) % multiple
        if pad_h != 0 or pad_w != 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        return x, h, w

    def forward(self, x, return_aux=False):
        x, h0, w0 = self.pad_to_multiple_of(x, multiple=4)

        # Build low-light prior maps and degradation condition.
        x_base, prior_maps, cond, aux = self.prior(x)

        # Pre-U-Net illumination-frequency adaptation.
        x_adapted = self.adapter(x_base, prior_maps, cond)

        # Encoder.
        x1 = self.first(x_adapted)
        x1 = self.encoder1(x1, cond)

        x2 = self.down1(x1)
        x2 = self.encoder2(x2, cond)

        x3 = self.down2(x2)
        x3 = self.bottleneck(x3, cond)

        # Decoder with degradation-aware gated skip fusion.
        y = self.up1(x3)
        if y.shape[-2:] != x2.shape[-2:]:
            y = F.interpolate(y, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        y = self.fuse1(y, x2, cond)
        y = self.decoder1(y, cond)

        y = self.up2(y)
        if y.shape[-2:] != x1.shape[-2:]:
            y = F.interpolate(y, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        y = self.fuse2(y, x1, cond)
        y = self.decoder2(y, cond)

        residual = self.out(y) * self.res_scale

        # Final residual is added to the adapted base image.
        out = x_adapted + residual
        out = out[:, :, :h0, :w0]

        if self.clamp_output:
            out = torch.clamp(out, 0.0, 1.0)

        if return_aux:
            aux["condition"] = cond.detach()
            aux["adapted_input"] = x_adapted.detach()[:, :, :h0, :w0]
            aux["output_residual"] = residual.detach()[:, :, :h0, :w0]
            return out, aux
        return out


# ============================================================
# Optional multi-output wrapper for ConvIR-style training
# ============================================================

class LLDAWGNetMultiOut(LLDAWGNet):
    """
    Returns [1/4, 1/2, full] outputs.
    Low-scale outputs are downsampled from the final prediction to keep parameters low.
    """
    def forward(self, x, return_aux=False):
        if return_aux:
            out, aux = super().forward(x, return_aux=True)
        else:
            out = super().forward(x, return_aux=False)
            aux = None

        out2 = F.interpolate(out, scale_factor=0.5, mode="bilinear", align_corners=False)
        out4 = F.interpolate(out, scale_factor=0.25, mode="bilinear", align_corners=False)
        outputs = [out4, out2, out]

        if return_aux:
            return outputs, aux
        return outputs


# ============================================================
# Loss functions
# ============================================================

class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        return torch.mean(torch.sqrt((pred - target) ** 2 + self.eps ** 2))


class EdgeLoss(nn.Module):
    def __init__(self, channels=3):
        super().__init__()
        self.grad = GetGradient(channels)

    def forward(self, pred, target):
        return F.l1_loss(self.grad(pred), self.grad(target))


class ExposureConsistencyLoss(nn.Module):
    """
    Optional low-light exposure regularization.

    Use this carefully. It is safer as a small auxiliary term.
    For paired supervised training, Charbonnier + edge loss is already enough.
    """
    def __init__(self, patch_size=16, target_mean=0.6):
        super().__init__()
        self.patch_size = patch_size
        self.target_mean = target_mean

    def forward(self, pred):
        gray = pred.mean(dim=1, keepdim=True)
        local_mean = F.avg_pool2d(gray, kernel_size=self.patch_size, stride=self.patch_size)
        return torch.mean(torch.abs(local_mean - self.target_mean))


class LowLightEnhancementLoss(nn.Module):
    """
    Stable starter loss for paired low-light enhancement:
        Charbonnier + edge loss

    If you want to use exposure regularization, set w_exposure to a small value,
    for example 0.01. For paired datasets, first try w_exposure=0.0.
    """
    def __init__(self, w_edge=0.1, w_exposure=0.0, exposure_target=0.6):
        super().__init__()
        self.charb = CharbonnierLoss()
        self.edge = EdgeLoss(channels=3)
        self.exposure = ExposureConsistencyLoss(target_mean=exposure_target)
        self.w_edge = w_edge
        self.w_exposure = w_exposure

    def forward(self, pred, target):
        loss = self.charb(pred, target) + self.w_edge * self.edge(pred, target)
        if self.w_exposure > 0:
            loss = loss + self.w_exposure * self.exposure(pred)
        return loss


class MultiScaleLowLightLoss(nn.Module):
    """
    For multi_out=True models that return [1/4, 1/2, full].
    """
    def __init__(self, w_edge=0.1, w_exposure=0.0, exposure_target=0.6):
        super().__init__()
        self.base_loss = LowLightEnhancementLoss(
            w_edge=w_edge,
            w_exposure=w_exposure,
            exposure_target=exposure_target,
        )

    def forward(self, outputs, target):
        y4, y2, y = outputs
        target2 = F.interpolate(target, size=y2.shape[-2:], mode="bilinear", align_corners=False)
        target4 = F.interpolate(target, size=y4.shape[-2:], mode="bilinear", align_corners=False)
        loss = self.base_loss(y, target)
        loss = loss + 0.5 * self.base_loss(y2, target2)
        loss = loss + 0.25 * self.base_loss(y4, target4)
        return loss


# ============================================================
# Build function
# ============================================================

def build_net(
    feature_channels=32,
    multi_out=False,
    clamp_output=False,
    cond_dim=16,
    adapter_channels=24,
    dark_threshold=0.5,
):
    if multi_out:
        return LLDAWGNetMultiOut(
            feature_channels=feature_channels,
            cond_dim=cond_dim,
            adapter_channels=adapter_channels,
            clamp_output=clamp_output,
            dark_threshold=dark_threshold,
        )
    return LLDAWGNet(
        feature_channels=feature_channels,
        cond_dim=cond_dim,
        adapter_channels=adapter_channels,
        clamp_output=clamp_output,
        dark_threshold=dark_threshold,
    )


# ============================================================
# Quick sanity test
# ============================================================

if __name__ == "__main__":
    for c in [24, 32, 40]:
        model = build_net(feature_channels=c, multi_out=False, clamp_output=False)
        x = torch.rand(1, 3, 256, 256)
        with torch.no_grad():
            y, aux = model(x, return_aux=True)

        params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"\nLLDAWGNet-C{c}")
        print("Output shape:", y.shape)
        print("Params (M):", params)
        print("CB alpha:", aux["cb_alpha"].view(-1))
        print("Condition shape:", aux["condition"].shape)
        print("Illumination deficit shape:", aux["illumination_deficit"].shape)

        try:
            from thop import profile
            macs, _ = profile(model, inputs=(x,), verbose=False)
            print(f"MACs: {macs / 1e9:.3f}G")
            print(f"FLOPs approx if 1 MAC = 2 FLOPs: {2 * macs / 1e9:.3f}G")
        except Exception as e:
            print("Install thop for MAC/FLOP count: pip install thop")
            print("THOP message:", e)

    # Multi-output test.
    model_m = build_net(feature_channels=32, multi_out=True, clamp_output=False)
    x = torch.rand(1, 3, 256, 256)
    with torch.no_grad():
        outs, aux = model_m(x, return_aux=True)
    print("\nMulti-output shapes:", [o.shape for o in outs])
