#!/usr/bin/env python3
"""
SoulGenesis v0.1 — Cellular Automata Compression Prototype

Modes:
  - demo_known_rule: exact Life evolution from a random seed (lossless baseline).
  - train_rule: train tiny CNN to imitate Life's rule (learned dynamics).
  - demo_learned_rule: reconstruct trajectories using learned rule.

Author: SoulGenesis (Morgan, GPT-5)
License: MIT
"""
import os, argparse, math, json, random
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
from PIL import Image
from tqdm import tqdm

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception as e:
    torch = None
    nn = None
    F = None

# -----------------------------
# Utilities
# -----------------------------

def ensure_dirs():
    Path("out").mkdir(exist_ok=True, parents=True)
    Path("checkpoints").mkdir(exist_ok=True, parents=True)

def save_grid_as_png(grid: np.ndarray, path: str, scale: int = 4):
    """grid: (H, W) 0/1; saves upscaled PNG for visibility"""
    img = (grid * 255).astype(np.uint8)
    img = Image.fromarray(img, mode="L")
    if scale != 1:
        img = img.resize((img.width*scale, img.height*scale), resample=Image.NEAREST)
    img.save(path)

def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a==1, b==1).sum()
    union = np.logical_or(a==1, b==1).sum()
    return float(inter) / float(max(union, 1))

# -----------------------------
# Game of Life rule
# -----------------------------

def life_step(grid: np.ndarray) -> np.ndarray:
    """Compute one step of Conway's Game of Life on a binary grid."""
    H, W = grid.shape
    # count neighbors with convolution via roll
    n = sum(np.roll(np.roll(grid, dy, axis=0), dx, axis=1)
            for dy in (-1,0,1) for dx in (-1,0,1)
            if not (dy==0 and dx==0))
    birth = (n == 3) & (grid == 0)
    survive = ((n == 2) | (n == 3)) & (grid == 1)
    return (birth | survive).astype(np.uint8)

def simulate_ca(seed: np.ndarray, steps: int, rule="life", model=None) -> np.ndarray:
    """Return trajectory array of shape (steps+1, H, W)."""
    traj = [seed.copy()]
    grid = seed.copy()
    for _ in range(steps):
        if rule == "life" and model is None:
            grid = life_step(grid)
        elif model is not None:
            grid = model_step_numpy(model, grid)
        else:
            raise ValueError("Unsupported rule without model.")
        traj.append(grid.copy())
    return np.stack(traj, axis=0)

# -----------------------------
# Neural rule (tiny CNN)
# -----------------------------

class CARuleNet(nn.Module):
    """3x3 conv that maps local neighborhood to next-state logits."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 2, 1)  # logits for classes {0,1}
        )

    def forward(self, x):
        return self.net(x)

def model_step_numpy(model: CARuleNet, grid: np.ndarray) -> np.ndarray:
    """Apply learned rule for one step using torch model with numpy I/O."""
    with torch.no_grad():
        x = torch.from_numpy(grid[None, None, ...].astype(np.float32))
        logits = model(x)
        pred = torch.argmax(logits, dim=1).cpu().numpy()[0]
    return pred.astype(np.uint8)

def make_training_batch(num_seeds: int, size: int, steps: int, density: float) -> Tuple[np.ndarray, np.ndarray]:
    """Generate training pairs (state -> next_state) from Life trajectories."""
    Xs, Ys = [], []
    for _ in range(num_seeds):
        seed = (np.random.rand(size, size) < density).astype(np.uint8)
        traj = simulate_ca(seed, steps=steps, rule="life", model=None)
        # collect pairs
        for t in range(traj.shape[0]-1):
            Xs.append(traj[t])
            Ys.append(traj[t+1])
    X = np.stack(Xs, axis=0)  # (N, H, W)
    Y = np.stack(Ys, axis=0)  # (N, H, W)
    return X, Y

def train_rule_net(epochs=3, size=32, steps=16, density=0.15, batch=32, lr=1e-3, seeds=64, device="cpu", save_path="checkpoints/rule_net.pt"):
    ensure_dirs()
    X, Y = make_training_batch(seeds, size, steps, density)
    if torch is None:
        print("PyTorch not available in this environment. Please run locally.")
        return
    model = CARuleNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    N = X.shape[0]
    order = np.arange(N)
    for epoch in range(1, epochs+1):
        np.random.shuffle(order)
        losses = []
        for i in range(0, N, batch):
            idx = order[i:i+batch]
            xb = torch.from_numpy(X[idx][:,None].astype(np.float32)).to(device)
            yb = torch.from_numpy(Y[idx].astype(np.int64)).to(device)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        print(f"epoch {epoch}: loss={np.mean(losses):.4f}")
    torch.save(model.state_dict(), save_path)
    print(f"saved weights to {save_path}")

def load_rule_net(weights: str, device="cpu") -> CARuleNet:
    model = CARuleNet()
    sd = torch.load(weights, map_location=device)
    model.load_state_dict(sd)
    model.eval()
    return model

# -----------------------------
# Compression accounting
# -----------------------------

def bits_for_seed(seed: np.ndarray) -> int:
    return seed.size  # 1 bit per cell (binary)

def bits_for_rule_known() -> int:
    # Known, fixed rule is "free" amortized; we count a small header
    return 64  # arbitrary small overhead

def bits_for_weights(path: str) -> int:
    if not os.path.exists(path):
        return 0
    nbytes = os.path.getsize(path)
    return nbytes * 8

def compression_report(uncompressed_bits: int, compressed_bits: int) -> dict:
    cr = uncompressed_bits / max(compressed_bits, 1)
    return {"uncompressed_bits": uncompressed_bits, "compressed_bits": compressed_bits, "compression_ratio": cr}

# -----------------------------
# CLI
# -----------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", type=str, required=True, choices=["demo_known_rule", "train_rule", "demo_learned_rule"])
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--density", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weights", type=str, default="checkpoints/rule_net.pt")
    args = p.parse_args()

    ensure_dirs()

    if args.mode == "demo_known_rule":
        seed = (np.random.rand(args.size, args.size) < args.density).astype(np.uint8)
        traj = simulate_ca(seed, steps=args.steps, rule="life")
        # save first/last frames
        save_grid_as_png(seed, "out/seed.png")
        save_grid_as_png(traj[-1], "out/final.png")
        # compression math
        uncompressed_bits = traj.size  # bits for whole trajectory (binary)
        compressed_bits = bits_for_seed(seed) + bits_for_rule_known()
        report = compression_report(uncompressed_bits, compressed_bits)
        with open("out/report_known.json", "w") as f:
            json.dump(report, f, indent=2)
        print("Known-rule demo complete. Report:", report)

    elif args.mode == "train_rule":
        if torch is None:
            print("PyTorch not available here; please run locally.")
            return
        device = "cuda" if torch.cuda.is_available() else "cpu"
        train_rule_net(epochs=args.epochs, size=args.size, steps=args.steps, density=args.density,
                       batch=args.batch, lr=args.lr, seeds=64, device=device, save_path=args.weights)

    elif args.mode == "demo_learned_rule":
        if torch is None:
            print("PyTorch not available here; please run locally.")
            return
        if not os.path.exists(args.weights):
            print(f"Missing weights at {args.weights}. Train first with --mode train_rule.")
            return
        model = load_rule_net(args.weights, device="cpu")
        seed = (np.random.rand(args.size, args.size) < args.density).astype(np.uint8)
        traj_true = simulate_ca(seed, steps=args.steps, rule="life")
        traj_pred = simulate_ca(seed, steps=args.steps, rule="life", model=model)
        # save samples
        save_grid_as_png(seed, "out/seed_learned.png")
        save_grid_as_png(traj_true[-1], "out/final_true.png")
        save_grid_as_png(traj_pred[-1], "out/final_pred.png")
        # report
        acc = float((traj_true == traj_pred).mean())
        mean_iou = float(np.mean([iou(traj_true[t], traj_pred[t]) for t in range(traj_true.shape[0])]))
        uncompressed_bits = traj_true.size
        compressed_bits = bits_for_seed(seed) + bits_for_weights(args.weights)
        report = {
            "accuracy": acc,
            "mean_iou": mean_iou,
            **compression_report(uncompressed_bits, compressed_bits)
        }
        with open("out/report_learned.json", "w") as f:
            json.dump(report, f, indent=2)
        print("Learned-rule demo complete. Report:", report)

if __name__ == "__main__":
    main()
