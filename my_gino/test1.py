#!/usr/bin/env python3
"""GINO training on VelMCFluids data (replaces synthetic/random data)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from neuralop.models import GINO

try:
    from scripts.velmc_torch_dataset import VelMCDataset
except ModuleNotFoundError:
    from velmc_torch_dataset import VelMCDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GINO with VelMCDataset.")
    parser.add_argument("--index-path", default="results/torch_dataset/design_a_index.json")
    parser.add_argument(
        "--manifest",
        default="configs/dataset_design_a/manifest.json",
        help="Used to read velocity_diffusion_coefficient for AdaIN condition.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-input-points", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--scheduler-step", type=int, default=20)
    parser.add_argument("--scheduler-gamma", type=float, default=0.5)
    parser.add_argument("--max-train-batches", type=int, default=0, help="0 means no limit")
    parser.add_argument("--max-val-batches", type=int, default=0, help="0 means no limit")
    parser.add_argument("--use-ada-in", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--save-path", default="gino_model.pt")
    return parser.parse_args()


def pick_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sample_chw_at_points_2d(field_chw: torch.Tensor, points_n2: torch.Tensor) -> torch.Tensor:
    """Bilinearly sample [C,H,W] field at normalized points [N,2] in [0,1]."""
    if field_chw.ndim != 3:
        raise ValueError(f"field_chw must be [C,H,W], got {tuple(field_chw.shape)}")
    if points_n2.ndim != 2 or points_n2.shape[1] != 2:
        raise ValueError(f"points must be [N,2], got {tuple(points_n2.shape)}")

    field = field_chw.unsqueeze(0)  # [1,C,H,W]
    grid = (points_n2 * 2.0 - 1.0).view(1, -1, 1, 2)  # [1,N,1,2]
    sampled = F.grid_sample(
        field,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )  # [1,C,N,1]
    return sampled.squeeze(0).squeeze(-1).transpose(0, 1).contiguous()  # [N,C]



def load_velocity_diffusion_map(manifest_path: str | Path) -> dict[str, float]:
    manifest = Path(manifest_path)
    if not manifest.is_file():
        return {}

    repo_root = Path(__file__).resolve().parents[1]
    items = json.loads(manifest.read_text(encoding="utf-8"))
    out: dict[str, float] = {}
    for item in items:
        case_id = item.get("id")
        cfg_rel = item.get("config")
        if not case_id or not cfg_rel:
            continue
        cfg_path = (repo_root / cfg_rel).resolve()
        if not cfg_path.is_file():
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        out[case_id] = float(cfg.get("velocity_diffusion_coefficient", 0.0))
    return out


class VelMCGINODataset(Dataset):
    """Adapter: VelMCDataset -> dict format required by the GINO training loop."""

    def __init__(
        self,
        index_path: str,
        split: str,
        case_condition_map: dict[str, float],
    ) -> None:
        self.base = VelMCDataset(
            index_path=index_path,
            split=split,
            x_fields=("velocity", "sdf"),
            y_fields=("velocity",),
        )
        self.case_condition_map = case_condition_map

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        sample = self.base[idx]
        x_grid = sample["x"].to(torch.float32)  # [3, H, W] = velocity(2) + sdf(1)
        y_grid = sample["y"].to(torch.float32)  # [2, H, W] = velocity_next(2)

        if x_grid.ndim != 3 or y_grid.ndim != 3:
            raise ValueError(f"expected CHW tensors, got x={tuple(x_grid.shape)}, y={tuple(y_grid.shape)}")
        if x_grid.shape[0] < 3:
            raise ValueError(
                "x must include velocity+sdf channels. Ensure x_fields=('velocity','sdf')."
            )
        if y_grid.shape[0] != 2:
            raise ValueError(f"y must be velocity only (2 channels), got {y_grid.shape[0]}")

        velocity_t = x_grid[:2]  # [2, H, W]
        sdf = x_grid[2:3]  # [1, H, W]
        velocity_next = y_grid[:2]  # [2, H, W]

        input_geom_all = sample["input_geom"].to(torch.float32)
        latent_queries = sample["latent_queries"].to(torch.float32)
        output_geom_all = latent_queries.reshape(-1, 2)            # [H*W, 2]，同 latent_queries 数据

        if input_geom_all.ndim != 2 or input_geom_all.shape[1] != 2:
            raise ValueError(
                f"expected 2D input_geom [N,2], got {tuple(input_geom_all.shape)}. "
                "This script is 2D-only."
            )

        input_geom = input_geom_all
        x_points = sample_chw_at_points_2d(velocity_t, input_geom)    # [N_in, 2]
        y_points = sample_chw_at_points_2d(velocity_next, output_geom_all)  # [H*W, 2]

        case_full = str(sample["case_id"])
        case_leaf = case_full.split("/")[-1]
        diff_coeff = float(self.case_condition_map.get(case_full, self.case_condition_map.get(case_leaf, 0.0)))

        return {
            "input_geom": input_geom,  # [N_in, 2], sampled from OBJ surface when available
            "x": x_points,  # [N_in, 2], velocity_t at input points
            "output_geom": output_geom_all,  # [H*W, 2]，全latent grid
            "y": y_points,                   # [H*W, 2], velocity_t+1 at all grid points
            "latent_queries": latent_queries,  # [H, W, 2]
            "sdf": sdf.permute(1, 2, 0),  # [H, W, 1]
            "velocity_field": velocity_t.permute(1, 2, 0),  # [H, W, 2]
            "velocity_diffusion_coefficient": torch.tensor([diff_coeff], dtype=torch.float32),
            "case_id": case_full,
            "t": int(sample["t"]),
            "t_next": int(sample["t_next"]),
        }


def collate_fn(samples: list[dict]) -> dict:
    """Stack fixed-size tensors; keep variable-size input_geom/x as lists."""
    return {
        "input_geom":                     [s["input_geom"] for s in samples],   # list of [N_in_i, 2]
        "x":                              [s["x"] for s in samples],             # list of [N_in_i, 2]
        "output_geom":                    torch.stack([s["output_geom"] for s in samples]),             # [B, N_out, 2]
        "y":                              torch.stack([s["y"] for s in samples]),                       # [B, N_out, 2]
        "latent_queries":                 torch.stack([s["latent_queries"] for s in samples]),          # [B, H, W, 2]
        "sdf":                            torch.stack([s["sdf"] for s in samples]),                     # [B, H, W, 1]
        "velocity_field":                 torch.stack([s["velocity_field"] for s in samples]),          # [B, H, W, 2]
        "velocity_diffusion_coefficient": torch.stack([s["velocity_diffusion_coefficient"] for s in samples]),  # [B, 1]
    }


def build_gino_model(
    in_channels: int,
    out_channels: int,
    latent_feature_channels: int,
    latent_h: int,
    latent_w: int,
    use_ada_in: bool,
    device: torch.device,
) -> GINO:
    n_modes_h = max(1, min(16, latent_h // 2))
    n_modes_w = max(1, min(16, latent_w // 2))

    model = GINO(
        in_channels=in_channels,
        out_channels=out_channels,
        latent_feature_channels=latent_feature_channels,
        gno_coord_dim=2,
        in_gno_radius=0.06,
        out_gno_radius=0.06,
        in_gno_transform_type="linear",
        out_gno_transform_type="linear",
        in_gno_channel_mlp_hidden_layers=[64, 64],
        out_gno_channel_mlp_hidden_layers=[128, 128],
        fno_in_channels=2,
        fno_n_modes=(n_modes_h, n_modes_w),
        fno_hidden_channels=64,
        fno_n_layers=4,
        fno_lifting_channel_ratio=2,
        fno_norm="ada_in" if use_ada_in else None,
        fno_ada_in_features=4,
        fno_ada_in_dim=1,
        gno_use_open3d=False,
        gno_use_torch_scatter=True,
    ).to(device)
    return model


def forward_and_loss(model: GINO, batch: dict, use_ada_in: bool, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    # input_geom and x are lists because N_in may differ per sample
    input_geom_list = batch["input_geom"]                                                    # list of [N_in_i, 2]
    x_list          = batch["x"]                                                             # list of [N_in_i, 2]
    output_geom     = batch["output_geom"].to(device=device, dtype=torch.float32)           # [B, N_out, 2]
    y               = batch["y"].to(device=device, dtype=torch.float32)                     # [B, N_out, 2]
    latent_queries  = batch["latent_queries"].to(device=device, dtype=torch.float32)        # [B, H, W, 2]
    sdf             = batch["sdf"].to(device=device, dtype=torch.float32)                   # [B, H, W, 1]
    velocity_field  = batch["velocity_field"].to(device=device, dtype=torch.float32)        # [B, H, W, 2]

    latent_features = torch.cat([sdf, velocity_field], dim=-1)                              # [B, H, W, 3]

    ada_in = None
    if use_ada_in:
        ada_in = batch["velocity_diffusion_coefficient"].to(device=device, dtype=torch.float32)  # [B, 1]

    preds = []
    for i in range(len(input_geom_list)):
        ig = input_geom_list[i].unsqueeze(0).to(device=device, dtype=torch.float32)         # [1, N_in_i, 2]
        xi = x_list[i].unsqueeze(0).to(device=device, dtype=torch.float32)                  # [1, N_in_i, 2]
        pred_i = model(
            input_geom=ig,
            latent_queries=latent_queries[i:i+1],
            output_queries=output_geom[i:i+1],
            x=xi,
            latent_features=latent_features[i:i+1],
            ada_in=ada_in[i:i+1] if ada_in is not None else None,
        )                                                                                     # [1, N_out, 2]
        preds.append(pred_i)

    pred = torch.cat(preds, dim=0)                                                           # [B, N_out, 2]
    loss = F.mse_loss(pred, y)
    return loss, pred


@torch.no_grad()
def evaluate(
    model: GINO,
    loader: DataLoader,
    use_ada_in: bool,
    device: torch.device,
    max_batches: int,
) -> float:
    model.eval()
    total = 0.0
    count = 0

    for batch_idx, batch in enumerate(loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        loss, _ = forward_and_loss(model, batch, use_ada_in, device)
        total += float(loss.item())
        count += 1

    return total / max(count, 1)


def train_gino(
    model: GINO,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    epochs: int,
    lr: float,
    weight_decay: float,
    scheduler_step: int,
    scheduler_gamma: float,
    use_ada_in: bool,
    device: torch.device,
    max_train_batches: int,
    max_val_batches: int,
) -> GINO:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=scheduler_step, gamma=scheduler_gamma)

    for epoch in range(epochs):
        model.train()
        total = 0.0
        count = 0

        for batch_idx, batch in enumerate(train_loader):
            if max_train_batches > 0 and batch_idx >= max_train_batches:
                break

            loss, _ = forward_and_loss(model, batch, use_ada_in, device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total += float(loss.item())
            count += 1

        scheduler.step()
        train_loss = total / max(count, 1)

        if val_loader is not None:
            val_loss = evaluate(model, val_loader, use_ada_in, device, max_val_batches)
            print(
                f"Epoch {epoch+1:3d}/{epochs} | Train: {train_loss:.6f} | "
                f"Val: {val_loss:.6f} | LR: {scheduler.get_last_lr()[0]:.2e}"
            )
        else:
            print(f"Epoch {epoch+1:3d}/{epochs} | Train: {train_loss:.6f} | LR: {scheduler.get_last_lr()[0]:.2e}")

    return model


def main() -> int:
    args = parse_args()
    device = pick_device(args.device)
    print(f"Using device: {device}")

    case_condition_map = load_velocity_diffusion_map(args.manifest)

    train_dataset = VelMCGINODataset(
        index_path=args.index_path,
        split="train",
        case_condition_map=case_condition_map,
    )
    if len(train_dataset) == 0:
        raise RuntimeError(f"Train split is empty: {args.index_path}")

    val_dataset = VelMCGINODataset(
        index_path=args.index_path,
        split="val",
        case_condition_map=case_condition_map,
    )
    if len(val_dataset) == 0:
        val_dataset = None

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_fn,
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            collate_fn=collate_fn,
        )
        if val_dataset is not None
        else None
    )

    sample = train_dataset[0]
    latent_h, latent_w = sample["latent_queries"].shape[:2]

    model = build_gino_model(
        in_channels=2,
        out_channels=2,
        latent_feature_channels=3,
        latent_h=latent_h,
        latent_w=latent_w,
        use_ada_in=args.use_ada_in,
        device=device,
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")
    print(
        f"Train samples: {len(train_dataset)}, "
        f"Val samples: {0 if val_dataset is None else len(val_dataset)}, "
        f"point_cloud={args.point_cloud}"
    )

    model = train_gino(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        scheduler_step=args.scheduler_step,
        scheduler_gamma=args.scheduler_gamma,
        use_ada_in=args.use_ada_in,
        device=device,
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
    )

    torch.save(model.state_dict(), args.save_path)
    print(f"Saved checkpoint: {args.save_path}")

    test_batch = next(iter(train_loader))
    with torch.no_grad():
        loss, pred = forward_and_loss(model, test_batch, args.use_ada_in, device)
    print(f"Smoke inference: pred={tuple(pred.shape)}, loss={loss.item():.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
