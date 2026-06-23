import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from reflex_conv2d import ReflexConv2d

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_images(img_dir, size=128):
    files = sorted([
        os.path.join(img_dir, f) for f in os.listdir(img_dir)
        if f.lower().endswith((".png", ".bmp", ".jpg", ".jpeg"))
    ])
    imgs = []
    for fp in files:
        img = Image.open(fp).convert("RGB").resize((size, size), Image.LANCZOS)
        arr = np.array(img).astype(np.float32) / 127.5 - 1.0
        imgs.append(torch.from_numpy(np.transpose(arr, (2, 0, 1))))
    return torch.stack(imgs)


def psnr(pred, target):
    mse = F.mse_loss(pred, target).item()
    if mse == 0:
        return float('inf')
    return 10 * np.log10(1.0 / mse)


def ssim(pred, target, window_size=11, size_average=True):
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    mu1 = F.avg_pool2d(pred, window_size, 1, window_size // 2, count_include_pad=False)
    mu2 = F.avg_pool2d(target, window_size, 1, window_size // 2, count_include_pad=False)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.avg_pool2d(pred * pred, window_size, 1, window_size // 2, count_include_pad=False) - mu1_sq
    sigma2_sq = F.avg_pool2d(target * target, window_size, 1, window_size // 2, count_include_pad=False) - mu2_sq
    sigma12 = F.avg_pool2d(pred * target, window_size, 1, window_size // 2, count_include_pad=False) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean().item()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, use_reflex, use_residual=True):
        super().__init__()
        if use_reflex:
            self.inner = ReflexConv2d(in_ch, out_ch, 3)
        else:
            self.inner = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.use_residual = use_residual

    def forward(self, x):
        out = F.relu(self.inner(x))
        return out + self.skip(x) if self.use_residual else out


class MiniAE(nn.Module):
    def __init__(self, use_reflex=True, use_residual=True, use_squash=True):
        super().__init__()
        C = ConvBlock
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            C(32, 64, use_reflex, use_residual),
            nn.MaxPool2d(2),
            C(64, 128, use_reflex, use_residual),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            C(128, 64, use_reflex, use_residual),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            C(64, 32, use_reflex, use_residual),
            nn.Conv2d(32, 3, 1),
        )

    def forward(self, x):
        return self.net(x)


def set_squash(model, enabled):
    for module in model.modules():
        if isinstance(module, ReflexConv2d):
            if enabled:
                module.squash.data.fill_(1.0)
                module.squash.requires_grad_(True)
            else:
                module.squash.data.fill_(1.0)
                module.squash.requires_grad_(False)


def to_pil(t):
    t = (t + 1) / 2
    t = t.clamp(0, 1)
    arr = t[0].permute(1, 2, 0).cpu().numpy()
    return (arr * 255).astype(np.uint8)


def train_and_evaluate(steps=1000, use_reflex=True, use_residual=True, use_squash=True, label="", save_images=True):
    root = os.path.dirname(__file__)
    train_dir = os.path.join(root, "train_images")
    test_dir = os.path.join(root, "test_images")

    train_data = load_images(train_dir, 128).to(device)
    test_data = load_images(test_dir, 128).to(device)

    model = MiniAE(use_reflex=use_reflex, use_residual=use_residual).to(device)
    if use_reflex and not use_squash:
        set_squash(model, False)

    opt = torch.optim.Adam(model.parameters(), lr=5e-3)

    for step in range(steps):
        idx = torch.randperm(len(train_data))[:8]
        batch = train_data[idx]
        out = model(batch)
        loss = F.l1_loss(out, batch)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if (step + 1) % 500 == 0:
            print(f"  [{label}] step {step+1}/{steps} loss={loss.item():.4f}")

    test = test_data[:1]
    rounds = [1, 2, 4, 8]
    results = {}

    with torch.no_grad():
        for r in range(1, max(rounds) + 1):
            if r == 1:
                results[r] = model(test)
            else:
                results[r] = model(results[r - 1])

    metrics = {}
    for r in rounds:
        metrics[r] = {
            'l1': F.l1_loss(results[r], test).item(),
            'psnr': psnr(results[r], test),
            'ssim': ssim(results[r], test),
        }

    if save_images:
        ts = 256
        cols = len(rounds) + 1
        gh = ts + 40
        grid = Image.new("RGB", (ts * cols, gh))

        input_pil = Image.fromarray(to_pil(test))
        grid.paste(input_pil.resize((ts, ts), Image.BICUBIC), (0, 0))

        for ci, r in enumerate(rounds):
            grid.paste(Image.fromarray(to_pil(results[r])).resize((ts, ts), Image.BICUBIC), ((ci + 1) * ts, 0))

        label_img = Image.new("RGB", (ts * cols, 40), (25, 25, 25))
        draw = ImageDraw.Draw(label_img)
        draw.text((10, 10), "Input", fill=(255, 255, 255))
        for ci, r in enumerate(rounds):
            m = metrics[r]
            text = f"R{r} L1:{m['l1']:.3f} PSNR:{m['psnr']:.1f} SSIM:{m['ssim']:.2f}"
            draw.text(((ci + 1) * ts + 10, 10), text, fill=(200, 200, 200))
        grid.paste(label_img, (0, ts))

        safe_label = label.replace(" ", "_").replace("+", "plus").replace("-", "minus")
        save_path = os.path.join(root, f"ablation_{safe_label}.jpg")
        grid.save(save_path, quality=95)
        print(f"  Saved {save_path}")

    return metrics, results


def run_ablation():
    print("=" * 70)
    print("ReflexConv2d Ablation Study")
    print("=" * 70)

    configs = [
        {"use_reflex": False, "use_residual": True, "label": "Standard + Residual"},
        {"use_reflex": True, "use_residual": False, "use_squash": True, "label": "Reflex - Residual"},
        {"use_reflex": True, "use_residual": True, "use_squash": False, "label": "Reflex - Squash"},
        {"use_reflex": True, "use_residual": True, "use_squash": True, "label": "Reflex Full"},
    ]

    all_metrics = {}
    all_results = {}
    for cfg in configs:
        label = cfg.pop("label")
        print(f"\n--- {label} ---")
        metrics, results = train_and_evaluate(steps=1000, label=label, **cfg)
        all_metrics[label] = metrics
        all_results[label] = results

    rounds = [1, 2, 4, 8]

    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)

    for metric_name in ['l1', 'psnr', 'ssim']:
        print(f"\n{metric_name.upper()}:")
        print(f"{'Config':<25} {'R1':>8} {'R2':>8} {'R4':>8} {'R8':>8}")
        print("-" * 65)
        for label, metrics in all_metrics.items():
            vals = [f"{metrics[r][metric_name]:.4f}" if metric_name == 'l1' else f"{metrics[r][metric_name]:.2f}" for r in rounds]
            print(f"{label:<25} {vals[0]:>8} {vals[1]:>8} {vals[2]:>8} {vals[3]:>8}")

    test = load_images(os.path.join(os.path.dirname(__file__), "test_images"), 128).to(device)[:1]
    ts = 256
    rows = len(configs)
    cols = len(rounds) + 1
    gh = ts * rows + 40 * rows + 40
    gw = ts * cols
    mega_grid = Image.new("RGB", (gw, gh))

    for row_i, (label, results) in enumerate(all_results.items()):
        y_off = row_i * (ts + 40)
        input_pil = Image.fromarray(to_pil(test))
        mega_grid.paste(input_pil.resize((ts, ts), Image.BICUBIC), (0, y_off))

        for ci, r in enumerate(rounds):
            mega_grid.paste(
                Image.fromarray(to_pil(results[r])).resize((ts, ts), Image.BICUBIC),
                ((ci + 1) * ts, y_off)
            )

        row_label = Image.new("RGB", (gw, 40), (25, 25, 25))
        draw = ImageDraw.Draw(row_label)
        draw.text((10, 10), label, fill=(200, 200, 200))
        mega_grid.paste(row_label, (0, y_off + ts))

    col_label = Image.new("RGB", (gw, 40), (35, 35, 35))
    draw = ImageDraw.Draw(col_label)
    draw.text((10, 10), "Input", fill=(255, 255, 255))
    for ci, r in enumerate(rounds):
        draw.text(((ci + 1) * ts + 10, 10), f"Round {r}", fill=(255, 255, 255))
    mega_grid.paste(col_label, (0, 0))

    root = os.path.dirname(__file__)
    mega_path = os.path.join(root, "ablation_grid.jpg")
    mega_grid.save(mega_path, quality=95)
    print(f"\nSaved ablation grid: {mega_path}")

    return all_metrics


if __name__ == "__main__":
    run_ablation()
