"""
Train one GINO per Karman case and compare results across cases.

Default task per case:
    input  = velocity_preproject_t
    target = velocity_t

Expected directory layout:
    <results-root>/<sweep-name>/<case>/raw/
        velocity_preproject_0.vector
        velocity_0.vector
        ...
        config.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from neuralop.models import GINO


FIELD_SPECS: Dict[str, Tuple[str, int]] = {
    "velocity": ("vector", 2),
    "velocity_preproject": ("vector", 2),
    "temperature": ("scalar", 1),
    "concentration": ("scalar", 1),
}


@dataclass(frozen=True)
class PairSample:
    input_path: Path
    target_path: Path
    case: str
    frame: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train one GINO per case and compare case-wise performance"
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("/Users/chenzhaozhou/Documents/NeuralOperator/results"),
        help="Either sweep root (contains B0/C2/...) or its parent directory",
    )
    parser.add_argument("--cases", type=str, default="B0,C2,C3,C4,C5,C6")
    parser.add_argument(
        "--input-field",
        type=str,
        default="velocity_preproject",
        choices=sorted(FIELD_SPECS.keys()),
    )
    parser.add_argument(
        "--target-field",
        type=str,
        default="velocity",
        choices=sorted(FIELD_SPECS.keys()),
    )
    parser.add_argument("--frame-start", type=int, default=0)
    parser.add_argument("--frame-end", type=int, default=1000)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grid-stride-x", type=int, default=1)
    parser.add_argument("--grid-stride-y", type=int, default=1)
    parser.add_argument(
        "--coords",
        type=str,
        default="normalized",
        choices=["normalized", "physical"],
    )
    parser.add_argument("--latent-nx", type=int, default=64)
    parser.add_argument("--latent-ny", type=int, default=32)
    parser.add_argument("--fno-modes-x", type=int, default=16)
    parser.add_argument("--fno-modes-y", type=int, default=16)
    parser.add_argument("--hidden-channels", type=int, default=48)
    parser.add_argument("--fno-layers", type=int, default=4)
    parser.add_argument("--in-radius", type=float, default=0.08)
    parser.add_argument("--out-radius", type=float, default=0.055)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output-dir", type=Path, default=Path("./ckpt/gino_karman_compare"))
    return parser.parse_args()


def resolve_sweep_root(root: Path) -> Path:
    root = root.expanduser().resolve()
    if (root / "B0" / "raw").is_dir():
        return root
    candidates = [d for d in root.iterdir() if d.is_dir() and (d / "B0" / "raw").is_dir()]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(
        f"Cannot uniquely resolve sweep root from {root}. "
        "Pass a directory that directly contains B0/C2/..."
    )


def list_frame_indices(raw_dir: Path, field_name: str, extension: str) -> List[int]:
    pattern = re.compile(rf"^{re.escape(field_name)}_(\d+)\.{re.escape(extension)}$")
    frames: List[int] = []
    for f in raw_dir.iterdir():
        if not f.is_file():
            continue
        m = pattern.match(f.name)
        if m is not None:
            frames.append(int(m.group(1)))
    frames.sort()
    return frames


def read_field_file(path: Path) -> Tuple[np.ndarray, int, int]:
    with path.open("rb") as f:
        header = np.fromfile(f, dtype=np.int32, count=2)
        if header.size != 2:
            raise ValueError(f"Invalid header in {path}")
        nx, ny = int(header[0]), int(header[1])
        payload = np.fromfile(f, dtype=np.float32)

    n_grid = nx * ny
    if n_grid <= 0:
        raise ValueError(f"Invalid grid size ({nx}, {ny}) in {path}")
    if payload.size % n_grid != 0:
        raise ValueError(f"Payload size mismatch in {path}")
    channels = payload.size // n_grid
    return payload.reshape(ny, nx, channels), nx, ny


def build_coords(
    nx: int,
    ny: int,
    coord_mode: str,
    domain_size: Sequence[float],
) -> np.ndarray:
    if coord_mode == "normalized":
        xs = np.linspace(0.0, 1.0, nx, dtype=np.float32)
        ys = np.linspace(0.0, 1.0, ny, dtype=np.float32)
    else:
        lx, ly = float(domain_size[0]), float(domain_size[1])
        xs = np.linspace(-0.5 * lx, 0.5 * lx, nx, dtype=np.float32)
        ys = np.linspace(-0.5 * ly, 0.5 * ly, ny, dtype=np.float32)

    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.stack([xx, yy], axis=-1)  # [ny, nx, 2]


def make_case_pairs(
    sweep_root: Path,
    case: str,
    input_field: str,
    target_field: str,
    frame_start: int,
    frame_end: int,
    frame_stride: int,
    max_frames: int | None,
) -> List[PairSample]:
    in_ext = FIELD_SPECS[input_field][0]
    out_ext = FIELD_SPECS[target_field][0]
    raw_dir = sweep_root / case / "raw"

    in_frames = set(list_frame_indices(raw_dir, input_field, in_ext))
    out_frames = set(list_frame_indices(raw_dir, target_field, out_ext))
    common = sorted(in_frames.intersection(out_frames))

    selected = [
        t
        for t in common
        if t >= frame_start and t <= frame_end and ((t - frame_start) % frame_stride == 0)
    ]
    if max_frames is not None:
        selected = selected[:max_frames]

    pairs: List[PairSample] = []
    for t in selected:
        in_path = raw_dir / f"{input_field}_{t}.{in_ext}"
        out_path = raw_dir / f"{target_field}_{t}.{out_ext}"
        pairs.append(PairSample(in_path, out_path, case, t))

    if not pairs:
        raise ValueError(f"No trainable pairs found for case={case}")
    return pairs


class CasePairDataset(Dataset):
    def __init__(self, pairs: Sequence[PairSample], stride_x: int, stride_y: int):
        self.pairs = list(pairs)
        self.stride_x = max(1, int(stride_x))
        self.stride_y = max(1, int(stride_y))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        pair = self.pairs[index]
        x_arr, x_nx, x_ny = read_field_file(pair.input_path)
        y_arr, y_nx, y_ny = read_field_file(pair.target_path)
        if (x_nx, x_ny) != (y_nx, y_ny):
            raise ValueError(
                f"Grid mismatch for case={pair.case}, frame={pair.frame}: "
                f"{(x_nx, x_ny)} vs {(y_nx, y_ny)}"
            )

        x_arr = x_arr[:: self.stride_y, :: self.stride_x, :]
        y_arr = y_arr[:: self.stride_y, :: self.stride_x, :]
        x = torch.from_numpy(x_arr.reshape(-1, x_arr.shape[-1])).float()
        y = torch.from_numpy(y_arr.reshape(-1, y_arr.shape[-1])).float()
        return x, y


@torch.no_grad()
def evaluate_case(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    input_geom: torch.Tensor,
    latent_queries: torch.Tensor,
    output_queries: torch.Tensor,
) -> Dict[str, float]:
    model.eval()
    mse_loss = nn.MSELoss()

    mse_sum = 0.0
    rel_l2_sum = 0.0
    n = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = model(
            input_geom=input_geom,
            latent_queries=latent_queries,
            output_queries=output_queries,
            x=x,
        )

        mse = mse_loss(pred, y).item()
        num = torch.linalg.norm((pred - y).reshape(pred.shape[0], -1), dim=1)
        den = torch.linalg.norm(y.reshape(y.shape[0], -1), dim=1).clamp_min(1e-12)
        rel_l2 = (num / den).mean().item()

        mse_sum += mse
        rel_l2_sum += rel_l2
        n += 1

    return {
        "mse": mse_sum / max(n, 1),
        "rel_l2": rel_l2_sum / max(n, 1),
    }


def pick_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda but CUDA is not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_case(
    case: str,
    pairs: Sequence[PairSample],
    args: argparse.Namespace,
    sweep_root: Path,
    device: torch.device,
) -> Dict[str, float]:
    rng = random.Random(args.seed + sum(ord(c) for c in case))
    pairs = list(pairs)
    rng.shuffle(pairs)

    n_train = max(1, int(len(pairs) * args.train_ratio))
    train_pairs = pairs[:n_train]
    val_pairs = pairs[n_train:] if n_train < len(pairs) else pairs[-1:]

    train_ds = CasePairDataset(train_pairs, args.grid_stride_x, args.grid_stride_y)
    val_ds = CasePairDataset(val_pairs, args.grid_stride_x, args.grid_stride_y)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    x0, y0 = train_ds[0]
    in_channels = x0.shape[-1]
    out_channels = y0.shape[-1]
    n_points = x0.shape[0]

    cfg_path = sweep_root / case / "raw" / "config.json"
    with cfg_path.open("r") as f:
        sim_cfg = json.load(f)
    domain_size = sim_cfg.get("domain_size", [1.0, 1.0])

    arr0, nx_raw, ny_raw = read_field_file(train_pairs[0].input_path)
    arr0 = arr0[:: args.grid_stride_y, :: args.grid_stride_x, :]
    ny_used, nx_used = arr0.shape[0], arr0.shape[1]

    coords = build_coords(
        nx=nx_used,
        ny=ny_used,
        coord_mode=args.coords,
        domain_size=domain_size,
    )
    input_geom = torch.from_numpy(coords.reshape(-1, 2)).unsqueeze(0).to(device)
    output_queries = input_geom.clone()
    latent_queries = torch.from_numpy(
        build_coords(
            nx=args.latent_nx,
            ny=args.latent_ny,
            coord_mode=args.coords,
            domain_size=domain_size,
        )
    ).unsqueeze(0).to(device)

    model = GINO(
        in_channels=in_channels,
        out_channels=out_channels,
        fno_in_channels=in_channels,
        gno_coord_dim=2,
        gno_use_open3d=False,
        gno_use_torch_scatter=False,
        fno_n_modes=(min(args.fno_modes_x, args.latent_nx), min(args.fno_modes_y, args.latent_ny)),
        fno_hidden_channels=args.hidden_channels,
        fno_n_layers=args.fno_layers,
        in_gno_radius=args.in_radius,
        out_gno_radius=args.out_radius,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    mse_loss = nn.MSELoss()

    case_dir = args.output_dir / case
    case_dir.mkdir(parents=True, exist_ok=True)
    best_path = case_dir / "best_model.pt"

    best_val_mse = float("inf")
    best_val_rel_l2 = float("inf")
    best_epoch = -1
    last_val_mse = float("inf")
    last_val_rel_l2 = float("inf")

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_steps = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            pred = model(
                input_geom=input_geom,
                latent_queries=latent_queries,
                output_queries=output_queries,
                x=x,
            )
            loss = mse_loss(pred, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item()
            train_steps += 1

        val_metrics = evaluate_case(
            model=model,
            loader=val_loader,
            device=device,
            input_geom=input_geom,
            latent_queries=latent_queries,
            output_queries=output_queries,
        )
        train_mse = train_loss_sum / max(train_steps, 1)
        last_val_mse = val_metrics["mse"]
        last_val_rel_l2 = val_metrics["rel_l2"]
        print(
            f"[{case}] epoch {epoch:03d} | train_mse={train_mse:.6e} | "
            f"val_mse={last_val_mse:.6e} | val_rel_l2={last_val_rel_l2:.6e}"
        )

        if last_val_mse < best_val_mse:
            best_val_mse = last_val_mse
            best_val_rel_l2 = last_val_rel_l2
            best_epoch = epoch
            torch.save(
                {
                    "case": case,
                    "model_state_dict": model.state_dict(),
                    "best_epoch": best_epoch,
                    "best_val_mse": best_val_mse,
                    "best_val_rel_l2": best_val_rel_l2,
                    "args": vars(args),
                },
                best_path,
            )

    elapsed = time.time() - t0

    metrics = {
        "case": case,
        "train_samples": float(len(train_ds)),
        "val_samples": float(len(val_ds)),
        "n_points": float(n_points),
        "in_channels": float(in_channels),
        "out_channels": float(out_channels),
        "grid_nx_raw": float(nx_raw),
        "grid_ny_raw": float(ny_raw),
        "grid_nx_used": float(nx_used),
        "grid_ny_used": float(ny_used),
        "best_epoch": float(best_epoch),
        "best_val_mse": float(best_val_mse),
        "best_val_rel_l2": float(best_val_rel_l2),
        "last_val_mse": float(last_val_mse),
        "last_val_rel_l2": float(last_val_rel_l2),
        "wall_seconds": float(elapsed),
    }

    with (case_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    sweep_root = resolve_sweep_root(args.results_root)
    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    if not cases:
        raise ValueError("No cases provided")

    device = pick_device(args.device)
    print(f"device={device} | sweep_root={sweep_root}")
    print(
        f"task: {args.input_field} -> {args.target_field} | "
        f"cases={cases} | frame=[{args.frame_start},{args.frame_end}] stride={args.frame_stride}"
    )

    all_metrics: List[Dict[str, float]] = []
    for case in cases:
        pairs = make_case_pairs(
            sweep_root=sweep_root,
            case=case,
            input_field=args.input_field,
            target_field=args.target_field,
            frame_start=args.frame_start,
            frame_end=args.frame_end,
            frame_stride=args.frame_stride,
            max_frames=args.max_frames,
        )
        print(f"[{case}] pairs={len(pairs)}")
        metrics = train_one_case(
            case=case,
            pairs=pairs,
            args=args,
            sweep_root=sweep_root,
            device=device,
        )
        all_metrics.append(metrics)

    summary_path = args.output_dir / "summary.csv"
    fieldnames = [
        "case",
        "train_samples",
        "val_samples",
        "n_points",
        "in_channels",
        "out_channels",
        "grid_nx_raw",
        "grid_ny_raw",
        "grid_nx_used",
        "grid_ny_used",
        "best_epoch",
        "best_val_mse",
        "best_val_rel_l2",
        "last_val_mse",
        "last_val_rel_l2",
        "wall_seconds",
    ]
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_metrics:
            writer.writerow(row)

    print(f"saved summary: {summary_path}")


if __name__ == "__main__":
    main()
