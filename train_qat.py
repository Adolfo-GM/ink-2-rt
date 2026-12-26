"""
Ink-2-RT: INT8 Quantization-Aware Fine-Tuning (QAT) of Ink-2 for Meta Quest 2 (Snapdragon XR2 Hexagon NPU).

1. Starts from Ink-2 weights, quantizes all Conv2d weights to INT8 (per-channel symmetric)
   with INT8 activation fake-quantization (Straight-Through Estimator).
2. Runs QAT fine-tuning on all 46 images in Models/Data with 100% full-image tile coverage.
3. Exports true INT8 weights (weights/ink-2-rt-int8.pt, ~720 KB) + FP16-compatible weights/ink-best.pt.
"""
import argparse
import json
import math
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

from ink.upscaler import Ink


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT.parent / "Data"
BASE_WEIGHTS = ROOT / "weights" / "ink-2-fp16-base.pt"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fake_quant_per_channel_w(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-output-channel INT8 fake quantization with STE."""
    max_val = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
    scale = max_val / 127.0
    q = (w / scale).round().clamp(-127.0, 127.0) * scale
    return w + (q - w).detach()


def fake_quant_per_tensor_a(x: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 activation fake quantization with STE."""
    max_val = x.detach().abs().amax().clamp_min(1e-8)
    scale = max_val / 127.0
    q = (x / scale).round().clamp(-127.0, 127.0) * scale
    return x + (q - x).detach()


class QATConv2d(nn.Module):
    """Drop-in INT8 QAT Conv2d wrapper."""

    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        self.weight = nn.Parameter(conv.weight.detach().clone())
        self.bias = nn.Parameter(conv.bias.detach().clone()) if conv.bias is not None else None
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = fake_quant_per_tensor_a(x)
        wq = fake_quant_per_channel_w(self.weight)
        return F.conv2d(xq, wq, self.bias, self.stride, self.padding, self.dilation, self.groups)

    def quantize_weight_int8(self) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.weight.detach().cpu().float()
        max_val = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
        scale = (max_val / 127.0).squeeze()
        q = (w / (max_val / 127.0)).round().clamp(-127, 127).to(torch.int8)
        return q, scale


def wrap_qat(module: nn.Module) -> int:
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv2d):
            setattr(module, name, QATConv2d(child))
            count += 1
        else:
            count += wrap_qat(child)
    return count


def load_images(data_dir: Path) -> list[tuple[str, torch.Tensor]]:
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    paths = sorted(p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    images = []
    for p in paths:
        with Image.open(p) as im:
            arr = np.array(im.convert("RGB"), dtype=np.uint8, copy=True)
            images.append((p.name, torch.from_numpy(arr).permute(2, 0, 1).contiguous()))
    return images


def build_tiles(images: list[tuple[str, torch.Tensor]], tile: int = 256, stride: int = 224) -> list[tuple[int, int, int]]:
    tiles = []
    for idx, (_, img) in enumerate(images):
        _, h, w = img.shape
        ys = list(range(0, max(1, h - tile + 1), stride))
        if not ys or ys[-1] + tile < h:
            ys.append(max(0, h - tile))
        xs = list(range(0, max(1, w - tile + 1), stride))
        if not xs or xs[-1] + tile < w:
            xs.append(max(0, w - tile))
        for y in ys:
            for x in xs:
                tiles.append((idx, y, x))
    return tiles


def degrade(hr: torch.Tensor) -> torch.Tensor:
    b = hr.shape[0]
    rand = lambda: torch.rand((b, 1, 1, 1), device=hr.device)
    good = F.interpolate(hr, scale_factor=0.25, mode="bicubic", antialias=True)
    box = F.avg_pool2d(hr, 4)
    soft = F.avg_pool2d(good, 3, stride=1, padding=1, count_include_pad=False)
    x = good.lerp(box, (rand() * 1.65 - 0.6).clamp(0, 1)).lerp(soft, (rand() ** 4) * 0.32)
    x = x + torch.randn_like(x) * (0.012 * rand() ** 3)
    return x.clamp(0.0, 1.0)


def grad_l1(delta: torch.Tensor) -> torch.Tensor:
    return 0.5 * ((delta[:, :, :, 1:] - delta[:, :, :, :-1]).abs().mean() + (delta[:, :, 1:, :] - delta[:, :, :-1, :]).abs().mean())


@torch.no_grad()
def evaluate_all(model: nn.Module, images: list[tuple[str, torch.Tensor]], device: torch.device) -> tuple[float, float]:
    model.eval()
    p4s, p2s = [], []
    for _, img_u8 in images:
        _, h, w = img_u8.shape
        h4, w4 = (h // 4) * 4, (w // 4) * 4
        hr = img_u8[:, :h4, :w4].to(device=device, dtype=torch.float32).div_(255.0).unsqueeze(0)
        lr = F.interpolate(hr, scale_factor=0.25, mode="bicubic", antialias=True).clamp(0.0, 1.0)
        t2 = F.interpolate(hr, scale_factor=0.5, mode="bicubic", antialias=True).clamp(0.0, 1.0)
        sr4, sr2 = model(lr, aux=True)
        sr4, sr2 = sr4.clamp(0.0, 1.0), sr2.clamp(0.0, 1.0)
        mse4 = (sr4 - hr)[:, :, 6:-6, 6:-6].square().mean().clamp_min(1e-10)
        mse2 = (sr2 - t2)[:, :, 3:-3, 3:-3].square().mean().clamp_min(1e-10)
        p4s.append(float(-10.0 * torch.log10(mse4)))
        p2s.append(float(-10.0 * torch.log10(mse2)))
    return float(np.mean(p4s)), float(np.mean(p2s))


def export_int8(model: nn.Module, out_path: Path, cfg: dict, step: int, psnr4: float, psnr2: float) -> None:
    int8_weights = {}
    scales = {}
    biases = {}
    for name, m in model.named_modules():
        if isinstance(m, QATConv2d):
            q, s = m.quantize_weight_int8()
            int8_weights[f"{name}.weight"] = q
            scales[f"{name}.scale"] = s
            if m.bias is not None:
                biases[f"{name}.bias"] = m.bias.detach().cpu().half()
    torch.save(
        dict(
            arch="Ink",
            quantization="int8_per_channel_qat",
            config=cfg,
            step=step,
            psnr4=round(psnr4, 4),
            psnr2=round(psnr2, 4),
            int8_weights=int8_weights,
            scales=scales,
            biases=biases,
        ),
        out_path,
    )


def export_dequantized_ink(model: nn.Module, out_path: Path, cfg: dict, step: int, psnr4: float) -> None:
    """Export QAT-quantized weights in Ink-1/Ink-2 compatible format so upscale.py works directly."""
    state = {}
    for name, m in model.named_modules():
        if isinstance(m, QATConv2d):
            q, s = m.quantize_weight_int8()
            w_deq = (q.float() * s.view(-1, 1, 1, 1)).half()
            state[f"{name}.weight"] = w_deq
            if m.bias is not None:
                state[f"{name}.bias"] = m.bias.detach().cpu().half()
    torch.save(dict(arch="Ink", config=cfg, step=step, best=round(psnr4, 5), weights=state, state_dict=state), out_path)


def train_qat(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    images = load_images(Path(args.data))
    tiles = build_tiles(images, tile=args.patch, stride=args.stride)
    print(f"Loaded {len(images)} images -> {len(tiles)} full-coverage tiles/epoch")

    ck = torch.load(Path(args.base), map_location="cpu", weights_only=True)
    cfg = ck.get("config", dict(c=64, depth=8))
    net = Ink(**cfg)
    st = ck.get("state_dict", ck.get("weights", ck))
    net.load_state_dict({k: v.float() for k, v in st.items()})
    net = net.to(device)

    n_wrapped = wrap_qat(net)
    net = net.to(device)
    print(f"Wrapped {n_wrapped} Conv2d layers with INT8 QAT")

    # Initial PTQ (INT8 before QAT)
    ptq4, ptq2 = evaluate_all(net, images, device)
    print(f"Initial INT8 PTQ | 4x PSNR={ptq4:.3f} dB | 2x PSNR={ptq2:.3f} dB")

    ema = deepcopy(net).requires_grad_(False).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-5)

    out_dir = ROOT / "checkpoints"
    weights_dir = ROOT / "weights"
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    best = ptq4
    total_steps = args.epochs * math.ceil(len(tiles) / args.batch)
    step = 0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        net.train()
        order = tiles.copy()
        random.shuffle(order)
        ep_losses = []
        for i in range(0, len(order), args.batch):
            batch_spec = order[i : i + args.batch]
            step += 1
            prog = step / max(1, total_steps)
            lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            patches = []
            for img_idx, y, x in batch_spec:
                p = images[img_idx][1][:, y : y + args.patch, x : x + args.patch].to(device=device, dtype=torch.float32).div_(255.0)
                if random.random() < 0.5:
                    p = torch.flip(p, dims=[2])
                if random.random() < 0.5:
                    p = torch.flip(p, dims=[1])
                k = random.randint(0, 3)
                if k:
                    p = torch.rot90(p, k=k, dims=[1, 2])
                patches.append(p)
            hr = torch.stack(patches, dim=0)
            with torch.no_grad():
                low = degrade(hr)
                target2 = F.interpolate(hr, scale_factor=0.5, mode="bicubic", antialias=True)

            opt.zero_grad(set_to_none=True)
            sr, x2 = net(low, aux=True)
            delta = (sr - hr)[:, :, 6:-6, 6:-6]
            mid = (x2 - target2)[:, :, 3:-3, 3:-3]
            loss = delta.abs().mean() + 0.4 * grad_l1(delta) + 0.3 * mid.abs().mean() + 0.12 * grad_l1(mid) + 0.12 * delta.square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.25)
            opt.step()

            ema_decay = min(0.99, 1.0 - 1.0 / (step + 5))
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), net.parameters()):
                    pe.lerp_(p, 1.0 - ema_decay)
            ep_losses.append(float(loss.item()))

        p4, p2 = evaluate_all(ema, images, device)
        elapsed = time.time() - t0
        rec = dict(epoch=epoch, step=step, loss=round(float(np.mean(ep_losses)), 5), psnr4=round(p4, 4), psnr2=round(p2, 4), elapsed_s=round(elapsed, 1))
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"epoch {epoch:2d}/{args.epochs} (step {step:4d}) | loss={rec['loss']:.4f} | INT8 4x PSNR={p4:.3f} dB | 2x PSNR={p2:.3f} dB | {elapsed:.1f}s")
        if p4 >= best:
            best = p4
            export_int8(ema, weights_dir / "ink-2-rt-int8.pt", cfg, step, p4, p2)
            export_dequantized_ink(ema, weights_dir / "ink-best.pt", cfg, step, p4)

    int8_kb = (weights_dir / "ink-2-rt-int8.pt").stat().st_size / 1024.0
    print(f"Done in {time.time()-t0:.1f}s! PTQ 4x={ptq4:.3f} dB -> QAT INT8 4x={best:.3f} dB | INT8 size: {int8_kb:.1f} KB")


def main() -> None:
    p = argparse.ArgumentParser(description="INT8 QAT fine-tuning for Ink-2-RT")
    p.add_argument("--data", type=str, default=str(DEFAULT_DATA))
    p.add_argument("--base", type=str, default=str(BASE_WEIGHTS))
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patch", type=int, default=256)
    p.add_argument("--stride", type=int, default=224)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    train_qat(args)


if __name__ == "__main__":
    main()
