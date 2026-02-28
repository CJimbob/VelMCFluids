"""
Minimal GINO training script for Karman sweep data in ``results/latest_karman_sweep``.

Default supervision:
    input  = C2..C6 velocity at time t
    target = B0 velocity at time t

Data format (binary):
    int32 nx, int32 ny, then float32 payload
    - ``*.scalar``: [ny, nx, 1]
    - ``*.vector``: [ny, nx, 2]
"""

from __future__ import annotations

import argparse
import json
import random
import re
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
    parser = argparse.ArgumentParser(description="Train GINO on Karman sweep results")
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("/Users/chenzhaozhou/Documents/NeuralOperator/results"),
        help="Either sweep root (contains B0/C2/...) or its parent directory",
    )
    parser.add_argument("--target-case", type=str, default="B0")
    parser.add_argument("--source-cases", type=str, default="C2,C3,C4,C5,C6")
    parser.add_argument(
        "--input-field",
        type=str,
        default="velocity",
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
    parser.add_argument(
        "--max-frames-per-case",
        type=int,
        default=None,
        help="Optional cap for quick sanity checks",
    )
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--grid-stride-x", type=int, default=1)
    parser.add_argument("--grid-stride-y", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--coords",
        type=str,
        default="normalized",
        choices=["normalized", "physical"],
        help="Coordinate system for GINO geometry",
    )
    parser.add_argument("--latent-nx", type=int, default=64)
    parser.add_argument("--latent-ny", type=int, default=32)
    parser.add_argument("--fno-modes-x", type=int, default=16)
    parser.add_argument("--fno-modes-y", type=int, default=16)
    parser.add_argument("--hidden-channels", type=int, default=48)
    parser.add_argument("--fno-layers", type=int, default=4)
    parser.add_argument("--in-radius", type=float, default=0.08)
    parser.add_argument("--out-radius", type=float, default=0.08)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./ckpt/gino_karman"),
    )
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
        "Pass a directory that contains B0/C2/... directly."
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
        raise ValueError(
            f"Payload size {payload.size} not divisible by nx*ny={n_grid} for file {path}"
        )
    channels = payload.size // n_grid
    array = payload.reshape(ny, nx, channels)
    return array, nx, ny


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
        if len(domain_size) != 2:
            raise ValueError(f"Expected domain_size with length 2, got {domain_size}")
        lx, ly = float(domain_size[0]), float(domain_size[1])
        xs = np.linspace(-0.5 * lx, 0.5 * lx, nx, dtype=np.float32)
        ys = np.linspace(-0.5 * ly, 0.5 * ly, ny, dtype=np.float32)

    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.stack([xx, yy], axis=-1)  # [ny, nx, 2]


def make_pair_list(
    sweep_root: Path,
    source_cases: Sequence[str],
    target_case: str,
    input_field: str,
    target_field: str,
    frame_start: int,
    frame_end: int,
    frame_stride: int,
    max_frames_per_case: int | None,
) -> List[PairSample]:
    in_ext = FIELD_SPECS[input_field][0]
    out_ext = FIELD_SPECS[target_field][0]

    target_raw = sweep_root / target_case / "raw"
    target_frames = set(list_frame_indices(target_raw, target_field, out_ext))
    if not target_frames:
        raise ValueError(f"No target frames found in {target_raw} for {target_field}.{out_ext}")

    all_pairs: List[PairSample] = []
    for case in source_cases:
        source_raw = sweep_root / case / "raw"
        source_frames = set(list_frame_indices(source_raw, input_field, in_ext))
        common = sorted(source_frames.intersection(target_frames))
        selected = [
            idx
            for idx in common
            if idx >= frame_start
            and idx <= frame_end
            and ((idx - frame_start) % frame_stride == 0)
        ]
        if max_frames_per_case is not None:
            selected = selected[:max_frames_per_case]

        for frame in selected:
            in_path = source_raw / f"{input_field}_{frame}.{in_ext}"
            out_path = target_raw / f"{target_field}_{frame}.{out_ext}"
            all_pairs.append(PairSample(in_path, out_path, case, frame))

    if not all_pairs:
        raise ValueError("No trainable pairs found. Check fields/cases/frame range.")
    return all_pairs


class KarmanPairDataset(Dataset):
    def __init__(
        self,
        pairs: Sequence[PairSample],
        grid_stride_x: int = 1,
        grid_stride_y: int = 1,
    ):
        self.pairs = list(pairs)
        self.grid_stride_x = max(1, int(grid_stride_x))
        self.grid_stride_y = max(1, int(grid_stride_y))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        pair = self.pairs[index]
        x_arr, x_nx, x_ny = read_field_file(pair.input_path)
        y_arr, y_nx, y_ny = read_field_file(pair.target_path)
        if (x_nx, x_ny) != (y_nx, y_ny):
            raise ValueError(
                f"Grid mismatch at index={index}: input {(x_nx, x_ny)} vs target {(y_nx, y_ny)}"
            )

        x_arr = x_arr[:: self.grid_stride_y, :: self.grid_stride_x, :]
        y_arr = y_arr[:: self.grid_stride_y, :: self.grid_stride_x, :]

        x = torch.from_numpy(x_arr.reshape(-1, x_arr.shape[-1])).float()
        y = torch.from_numpy(y_arr.reshape(-1, y_arr.shape[-1])).float()
        return x, y


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    input_geom: torch.Tensor,
    latent_queries: torch.Tensor,
    output_queries: torch.Tensor,
    loss_fn: nn.Module,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = model(
            input_geom=input_geom,
            latent_queries=latent_queries,
            output_queries=output_queries,
            x=x,
        )
        loss = loss_fn(pred, y)
        total += loss.item()
        count += 1
    return total / max(count, 1)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    sweep_root = resolve_sweep_root(args.results_root)
    source_cases = [c.strip() for c in args.source_cases.split(",") if c.strip()]
    if not source_cases:
        raise ValueError("No source cases provided")

    sim_cfg_path = sweep_root / args.target_case / "raw" / "config.json"
    if not sim_cfg_path.exists():
        raise FileNotFoundError(f"Simulation config not found: {sim_cfg_path}")
    with sim_cfg_path.open("r") as f:
        sim_cfg = json.load(f)
    domain_size = sim_cfg.get("domain_size", [1.0, 1.0])

    pairs = make_pair_list(
        sweep_root=sweep_root,
        source_cases=source_cases,
        target_case=args.target_case,
        input_field=args.input_field,
        target_field=args.target_field,
        frame_start=args.frame_start,
        frame_end=args.frame_end,
        frame_stride=args.frame_stride,
        max_frames_per_case=args.max_frames_per_case,
    )

    rng = random.Random(args.seed)
    rng.shuffle(pairs)

    n_train = max(1, int(len(pairs) * args.train_ratio))
    train_pairs = pairs[:n_train]
    val_pairs = pairs[n_train:] if n_train < len(pairs) else pairs[-1:]

    train_ds = KarmanPairDataset(
        train_pairs,
        grid_stride_x=args.grid_stride_x,
        grid_stride_y=args.grid_stride_y,
    )
    val_ds = KarmanPairDataset(
        val_pairs,
        grid_stride_x=args.grid_stride_x,
        grid_stride_y=args.grid_stride_y,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    first_x, first_y = train_ds[0]
    n_points = first_x.shape[0]
    in_channels = first_x.shape[-1]
    out_channels = first_y.shape[-1]

    sample_grid, nx_raw, ny_raw = read_field_file(train_pairs[0].input_path)
    sample_grid = sample_grid[:: args.grid_stride_y, :: args.grid_stride_x, :]
    ny, nx = sample_grid.shape[0], sample_grid.shape[1]

    grid_res_cfg = sim_cfg.get("grid_res", [nx_raw, ny_raw])
    if list(grid_res_cfg) != [nx_raw, ny_raw]:
        print(
            f"[warn] grid_res in config.json {grid_res_cfg} != data header {(nx_raw, ny_raw)}. "
            "Using data header."
        )

    coords = build_coords(nx=nx, ny=ny, coord_mode=args.coords, domain_size=domain_size)
    input_geom = torch.from_numpy(coords.reshape(-1, 2)).unsqueeze(0)
    output_queries = input_geom.clone()

    latent_coords = build_coords(
        nx=args.latent_nx,
        ny=args.latent_ny,
        coord_mode=args.coords,
        domain_size=domain_size,
    )
    latent_queries = torch.from_numpy(latent_coords).unsqueeze(0)

    fno_modes_x = min(args.fno_modes_x, args.latent_nx)
    fno_modes_y = min(args.fno_modes_y, args.latent_ny)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GINO(
        in_channels=in_channels,
        out_channels=out_channels,
        fno_in_channels=in_channels,
        gno_coord_dim=2,
        gno_use_open3d=False,
        gno_use_torch_scatter=False,
        fno_n_modes=(fno_modes_x, fno_modes_y),
        fno_hidden_channels=args.hidden_channels,
        fno_n_layers=args.fno_layers,
        in_gno_radius=args.in_radius,
        out_gno_radius=args.out_radius,
    ).to(device)

    input_geom = input_geom.to(device)
    output_queries = output_queries.to(device)
    latent_queries = latent_queries.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    loss_fn = nn.MSELoss()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run_config.json").open("w") as f:
        payload = vars(args).copy()
        payload["results_root"] = str(args.results_root)
        payload["output_dir"] = str(args.output_dir)
        payload["sweep_root_resolved"] = str(sweep_root)
        payload["in_channels"] = in_channels
        payload["out_channels"] = out_channels
        payload["n_points"] = n_points
        payload["grid_nx_raw"] = nx_raw
        payload["grid_ny_raw"] = ny_raw
        payload["grid_nx_used"] = nx
        payload["grid_ny_used"] = ny
        payload["grid_stride_x"] = args.grid_stride_x
        payload["grid_stride_y"] = args.grid_stride_y
        json.dump(payload, f, indent=2)

    best_val = float("inf")
    best_path = args.output_dir / "best_model.pt"

    print(
        f"device={device} | train={len(train_ds)} val={len(val_ds)} "
        f"| points={n_points} in_ch={in_channels} out_ch={out_channels} "
        f"| grid(raw)={nx_raw}x{ny_raw} grid(used)={nx}x{ny}"
    )
    print(
        f"sweep_root={sweep_root} | target={args.target_case} | sources={source_cases} "
        f"| input_field={args.input_field} -> target_field={args.target_field}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_total = 0.0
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
            loss = loss_fn(pred, y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            train_total += loss.item()
            train_steps += 1

        train_loss = train_total / max(train_steps, 1)
        val_loss = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            input_geom=input_geom,
            latent_queries=latent_queries,
            output_queries=output_queries,
            loss_fn=loss_fn,
        )
        print(f"epoch {epoch:03d} | train_mse={train_loss:.6e} | val_mse={val_loss:.6e}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "val_mse": best_val,
                    "args": vars(args),
                    "sweep_root": str(sweep_root),
                },
                best_path,
            )

    print(f"best_val_mse={best_val:.6e}")
    print(f"saved: {best_path}")


if __name__ == "__main__":
    main()
