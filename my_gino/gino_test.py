"""
Minimal dataset template for GINO on:
    ../results/karman_05/raw

Key fact for this folder:
- velocity_preproject only has frame 0
- velocity has frames 0..1000

So the default dataset mode here is:
    x_t = velocity_preproject_0 (static input)
    y_t = velocity_t
"""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


FIELD_SPECS: Dict[str, Tuple[str, int]] = {
    "velocity": ("vector", 2),
    "velocity_preproject": ("vector", 2),
    "temperature": ("scalar", 1),
    "concentration": ("scalar", 1),
    "sdf": ("scalar", 1),
    "winding_number": ("scalar", 1),
}


@dataclass(frozen=True)
class FramePair:
    input_frame: int
    target_frame: int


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
    arr = payload.reshape(ny, nx, channels)
    return arr, nx, ny


def list_frame_indices(raw_dir: Path, field_name: str, extension: str) -> List[int]:
    pattern = re.compile(rf"^{re.escape(field_name)}_(\d+)\.{re.escape(extension)}$")
    frames: List[int] = []
    for p in raw_dir.iterdir():
        if not p.is_file():
            continue
        m = pattern.match(p.name)
        if m is not None:
            frames.append(int(m.group(1)))
    frames.sort()
    return frames


class Karman05Dataset(Dataset):
    """
    Dataset that returns (x, y) for GINO training loops.

    x: [n_points, in_channels]
    y: [n_points, out_channels]

    If input_field has only one frame (karman_05 has velocity_preproject_0 only),
    set static_input=True so that single frame is reused for every target frame.
    """

    def __init__(
        self,
        raw_dir: Path,
        input_field: str = "velocity_preproject",
        target_field: str = "velocity",
        frame_start: int = 0,
        frame_end: int = 1000,
        frame_stride: int = 1,
        grid_stride_x: int = 1,
        grid_stride_y: int = 1,
        static_input: bool = True,
        extra_input_fields: Sequence[str] = ("sdf",),
    ) -> None:
        self.raw_dir = Path(raw_dir).expanduser().resolve()
        self.input_field = input_field
        self.target_field = target_field
        self.grid_stride_x = max(1, int(grid_stride_x))
        self.grid_stride_y = max(1, int(grid_stride_y))
        self.extra_input_fields = tuple(extra_input_fields)

        if input_field not in FIELD_SPECS:
            raise ValueError(f"Unknown input_field={input_field}")
        if target_field not in FIELD_SPECS:
            raise ValueError(f"Unknown target_field={target_field}")

        in_ext = FIELD_SPECS[input_field][0]
        out_ext = FIELD_SPECS[target_field][0]

        input_frames = list_frame_indices(self.raw_dir, input_field, in_ext)
        target_frames = list_frame_indices(self.raw_dir, target_field, out_ext)
        if not target_frames:
            raise ValueError(f"No target frames found for {target_field}.{out_ext}")

        selected_targets = [
            t
            for t in target_frames
            if frame_start <= t <= frame_end and ((t - frame_start) % frame_stride == 0)
        ]
        if not selected_targets:
            raise ValueError("No target frames selected. Check range/stride.")

        self.pairs: List[FramePair] = []
        if static_input:
            if not input_frames:
                raise ValueError(f"No input frames found for {input_field}.{in_ext}")
            static_frame = input_frames[0]
            self.pairs = [FramePair(input_frame=static_frame, target_frame=t) for t in selected_targets]
        else:
            common = sorted(set(input_frames).intersection(set(selected_targets)))
            self.pairs = [FramePair(input_frame=t, target_frame=t) for t in common]
            if not self.pairs:
                raise ValueError("No overlapping input/target frames. Use static_input=True.")

        # Infer channels from one sample.
        x0, y0 = self[0]
        self.in_channels = int(x0.shape[-1])
        self.out_channels = int(y0.shape[-1])
        self.n_points = int(x0.shape[0])

    def __len__(self) -> int:
        return len(self.pairs)

    def _load_field(self, field_name: str, frame: int) -> np.ndarray:
        ext = FIELD_SPECS[field_name][0]
        p = self.raw_dir / f"{field_name}_{frame}.{ext}"
        if not p.exists():
            raise FileNotFoundError(p)
        arr, _, _ = read_field_file(p)
        return arr

    def __getitem__(self, index: int):
        pair = self.pairs[index]

        # Main input field (e.g., velocity_preproject_0)
        x_arr = self._load_field(self.input_field, pair.input_frame)

        # Optional extra channels (e.g., sdf_0)
        extra_channels: List[np.ndarray] = []
        for f in self.extra_input_fields:
            # Most extra fields in this folder are frame 0 only.
            ext = FIELD_SPECS[f][0]
            preferred = self.raw_dir / f"{f}_{pair.input_frame}.{ext}"
            frame = pair.input_frame if preferred.exists() else 0
            extra = self._load_field(f, frame)
            extra_channels.append(extra)

        if extra_channels:
            x_arr = np.concatenate([x_arr, *extra_channels], axis=-1)

        y_arr = self._load_field(self.target_field, pair.target_frame)

        x_arr = x_arr[:: self.grid_stride_y, :: self.grid_stride_x, :]
        y_arr = y_arr[:: self.grid_stride_y, :: self.grid_stride_x, :]

        if x_arr.shape[:2] != y_arr.shape[:2]:
            raise ValueError(f"Grid mismatch after stride: x={x_arr.shape}, y={y_arr.shape}")

        x = torch.from_numpy(x_arr.reshape(-1, x_arr.shape[-1])).float()
        y = torch.from_numpy(y_arr.reshape(-1, y_arr.shape[-1])).float()
        return x, y


def demo() -> None:
    raw_dir = Path("../results/karman_05/raw")
    ds = Karman05Dataset(
        raw_dir=raw_dir,
        input_field="velocity_preproject",
        target_field="velocity",
        static_input=True,
        extra_input_fields=("sdf",),
        frame_start=0,
        frame_end=1000,
        frame_stride=10,
    )
    loader = DataLoader(ds, batch_size=4, shuffle=True)
    x, y = next(iter(loader))
    print(f"dataset size={len(ds)}")
    print(f"x shape={tuple(x.shape)}  y shape={tuple(y.shape)}")
    print(f"in_channels={ds.in_channels}, out_channels={ds.out_channels}, n_points={ds.n_points}")


if __name__ == "__main__":
    demo()
