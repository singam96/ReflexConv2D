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


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, use_reflex):
        super().__init__()
        if use_reflex:
            self.inner = ReflexConv2d(in_ch, out_ch, 3)
        else:
            self.inner = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return F.relu(self.inner(x)) + self.skip(x)


class MiniAE(nn.Module):
    def __init__(self, use_reflex=True):
        super().__init__()
        C = ConvBlock
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            C(32, 64, use_reflex),
            nn.MaxPool2d(2),
            C(64, 128, use_reflex),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            C(128, 64, use_reflex),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            C(64, 32, use_reflex),
            nn.Conv2d(32, 3, 1),
        )

    def forward(self, x):
        return self.net(x)


def train_and_compare(steps=1000):
    root = os.path.dirname(__file__)
    train_dir = os.path.join(root, "train_images")
    test_dir = os.path.join(root, "test_images")

    train_data = load_images(train_dir, 128).to(device)
    test_data = load_images(test_dir, 128).to(device)
    print(f"Train: {len(train_data)} images | Test: {len(test_data)} images")

    std_ae = MiniAE(use_reflex=False).to(device)
    reflex_ae = MiniAE(use_reflex=True).to(device)

    std_opt = torch.optim.Adam(std_ae.parameters(), lr=5e-3)
    reflex_opt = torch.optim.Adam(reflex_ae.parameters(), lr=5e-3)

    for step in range(steps):
        idx = torch.randperm(len(train_data))[:8]
        batch = train_data[idx]

        out_std = std_ae(batch)
        loss_std = F.l1_loss(out_std, batch)
        std_opt.zero_grad()
        loss_std.backward()
        std_opt.step()

        out_reflex = reflex_ae(batch)
        loss_reflex = F.l1_loss(out_reflex, batch)
        reflex_opt.zero_grad()
        loss_reflex.backward()
        reflex_opt.step()

        if (step + 1) % 100 == 0:
            print(f"  step {step+1}/{steps}  std={loss_std.item():.4f}  reflex={loss_reflex.item():.4f}")

    print(f"\nFinal train L1: Standard={loss_std.item():.4f}  Reflex={loss_reflex.item():.4f}")

    test = test_data[:1]
    rounds = [1, 2, 4, 8]
    std_results, reflex_results = {}, {}

    with torch.no_grad():
        for r in range(1, max(rounds) + 1):
            if r == 1:
                std_results[r] = std_ae(test)
                reflex_results[r] = reflex_ae(test)
            else:
                std_results[r] = std_ae(std_results[r - 1])
                reflex_results[r] = reflex_ae(reflex_results[r - 1])

    std_l1s = {r: F.l1_loss(std_results[r], test).item() for r in rounds}
    reflex_l1s = {r: F.l1_loss(reflex_results[r], test).item() for r in rounds}

    print(f"\nPer-round L1 vs input (test image):")
    for r in rounds:
        d = std_l1s[r] - reflex_l1s[r]
        print(f"  Round {r}: std={std_l1s[r]:.4f} reflex={reflex_l1s[r]:.4f} {'← reflex better' if d > 0 else ''}")

    def to_pil(t):
        t = (t + 1) / 2
        t = t.clamp(0, 1)
        arr = t[0].permute(1, 2, 0).cpu().numpy()
        return (arr * 255).astype(np.uint8)

    ts = 256
    cols = len(rounds) + 1
    gh = ts * 2 + 80
    grid = Image.new("RGB", (ts * cols, gh))

    input_pil = Image.fromarray(to_pil(test))
    grid.paste(input_pil.resize((ts, ts), Image.BICUBIC), (0, 0))
    grid.paste(input_pil.resize((ts, ts), Image.BICUBIC), (0, ts + 80))

    for ci, r in enumerate(rounds):
        grid.paste(Image.fromarray(to_pil(std_results[r])).resize((ts, ts), Image.BICUBIC), ((ci + 1) * ts, 0))
        grid.paste(Image.fromarray(to_pil(reflex_results[r])).resize((ts, ts), Image.BICUBIC), ((ci + 1) * ts, ts + 80))

    row1_label = Image.new("RGB", (ts * cols, 40), (25, 25, 25))
    draw1 = ImageDraw.Draw(row1_label)
    draw1.text((10, 10), "Input", fill=(255, 255, 255))
    for ci, r in enumerate(rounds):
        draw1.text(((ci + 1) * ts + 10, 10), f"Round {r}  L1: {std_l1s[r]:.3f}", fill=(200, 200, 200))
    grid.paste(row1_label, (0, ts))

    row2_label = Image.new("RGB", (ts * cols, 40), (25, 25, 25))
    draw2 = ImageDraw.Draw(row2_label)
    for ci, r in enumerate(rounds):
        d = std_l1s[r] - reflex_l1s[r]
        color = (150, 255, 150) if d > 0 else (255, 150, 150)
        draw2.text(((ci + 1) * ts + 10, 10), f"L1: {reflex_l1s[r]:.3f}  {'↓' if d > 0 else '↑'}", fill=color)
    grid.paste(row2_label, (0, ts + 40))

    save_path = os.path.join(root, "comparison.jpg")
    grid.save(save_path, quality=95)
    print(f"\nSaved {save_path}")


if __name__ == "__main__":
    train_and_compare()
