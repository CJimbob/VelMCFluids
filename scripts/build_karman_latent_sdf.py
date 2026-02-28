"""
Build per-case latent-grid SDF files for Karman sweep data.

This script is preprocessing-only: it does not train any model.

For each case, it writes:
  <output-dir>/<case>/latent_sdf.npy
  <output-dir>/<case>/latent_queries.npy
  <output-dir>/<case>/meta.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precompute latent-grid SDF for Karman cases")
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("/Users/chenzhaozhou/Documents/NeuralOperator/results"),
        help="Either sweep root (contains B0/C2/...) or its parent directory",
    )
    parser.add_argument("--cases", type=str, default="B0,C2,C3,C4,C5,C6")
    parser.add_argument(
        "--coords",
        type=str,
        default="normalized",
        choices=["normalized", "physical"],
        help="Coordinate system used to build latent queries",
    )
    parser.add_argument("--latent-nx", type=int, default=64)
    parser.add_argument("--latent-ny", type=int, default=32)
    parser.add_argument("--sdf-scale", type=float, default=1.0)
    parser.add_argument(
        "--shape-mode",
        type=str,
        default="circle",
        choices=["circle", "obj2d"],
        help="SDF source: analytic circle from config, or arbitrary 2D shape from OBJ boundary.",
    )
    parser.add_argument(
        "--obj-path",
        type=Path,
        default=None,
        help="Path to OBJ file used when --shape-mode obj2d. If omitted, tries config.json['obj_file'].",
    )
    parser.add_argument(
        "--obj-chunk-size",
        type=int,
        default=65536,
        help="Chunk size for point-to-segment distance in obj2d mode.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./precomputed/karman_latent_sdf"),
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
        "Pass a directory that directly contains B0/C2/..."
    )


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


def normalized_to_physical_coords(
    points: np.ndarray,
    domain_size: Sequence[float],
) -> np.ndarray:
    lx, ly = float(domain_size[0]), float(domain_size[1])
    out = np.empty_like(points, dtype=np.float32)
    out[..., 0] = (points[..., 0] - 0.5) * lx
    out[..., 1] = (points[..., 1] - 0.5) * ly
    return out


def make_obstacle_sdf_on_queries(
    query_coords: np.ndarray,
    sim_cfg: Dict,
    coord_mode: str,
    sdf_scale: float = 1.0,
) -> np.ndarray:
    """
    Circular obstacle SDF:
      sdf(x) = ||x - center||_2 - radius
    """
    domain_size = sim_cfg.get("domain_size", [1.0, 1.0])
    center = np.asarray(sim_cfg.get("obstacle_shift", [0.0, 0.0]), dtype=np.float32)
    radius = float(sim_cfg.get("obstacle_scale", 0.125))

    if coord_mode == "normalized":
        points_phys = normalized_to_physical_coords(query_coords, domain_size)
    else:
        points_phys = query_coords.astype(np.float32)

    dist = np.linalg.norm(points_phys - center[None, None, :], axis=-1, keepdims=True)
    sdf = (dist - radius) * float(sdf_scale)
    return sdf.astype(np.float32)


def _parse_obj_file(obj_path: Path) -> Tuple[np.ndarray, List[List[int]], List[List[int]]]:
    vertices: List[List[float]] = []
    faces: List[List[int]] = []
    lines: List[List[int]] = []

    with obj_path.open("r") as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("v "):
                parts = s.split()
                if len(parts) < 3:
                    continue
                x = float(parts[1])
                y = float(parts[2])
                z = float(parts[3]) if len(parts) > 3 else 0.0
                vertices.append([x, y, z])
            elif s.startswith("f "):
                idxs: List[int] = []
                for token in s.split()[1:]:
                    # Supports f v, f v/vt, f v/vt/vn, f v//vn
                    head = token.split("/")[0]
                    if not head:
                        continue
                    i = int(head)
                    if i < 0:
                        i = len(vertices) + i
                    else:
                        i = i - 1
                    idxs.append(i)
                if len(idxs) >= 2:
                    faces.append(idxs)
            elif s.startswith("l "):
                idxs: List[int] = []
                for token in s.split()[1:]:
                    head = token.split("/")[0]
                    if not head:
                        continue
                    i = int(head)
                    if i < 0:
                        i = len(vertices) + i
                    else:
                        i = i - 1
                    idxs.append(i)
                if len(idxs) >= 2:
                    lines.append(idxs)

    if not vertices:
        raise ValueError(f"No vertices found in OBJ: {obj_path}")
    return np.asarray(vertices, dtype=np.float32), faces, lines


def _boundary_edges_from_faces(faces: List[List[int]]) -> List[Tuple[int, int]]:
    edge_count: Dict[Tuple[int, int], int] = {}
    directed: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for face in faces:
        m = len(face)
        for k in range(m):
            a = face[k]
            b = face[(k + 1) % m]
            key = (a, b) if a < b else (b, a)
            edge_count[key] = edge_count.get(key, 0) + 1
            directed[key] = (a, b)

    boundary: List[Tuple[int, int]] = []
    for key, cnt in edge_count.items():
        if cnt == 1:
            boundary.append(directed[key])
    return boundary


def _edges_from_lines(lines: List[List[int]]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for line in lines:
        for k in range(len(line) - 1):
            out.append((line[k], line[k + 1]))
    return out


def _order_loop_from_edges(edges: List[Tuple[int, int]]) -> List[int]:
    if not edges:
        raise ValueError("Cannot build loop from empty edge list.")

    adj: Dict[int, List[int]] = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)

    # Boundary loops should be degree-2 at each vertex.
    start = edges[0][0]
    loop = [start]
    prev = None
    cur = start

    while True:
        neigh = adj.get(cur, [])
        if not neigh:
            break
        if prev is None:
            nxt = neigh[0]
        else:
            candidates = [n for n in neigh if n != prev]
            if not candidates:
                break
            nxt = candidates[0]

        if nxt == start:
            break
        loop.append(nxt)
        prev, cur = cur, nxt
        if len(loop) > len(adj) + 5:
            # Safety guard for malformed connectivity
            break

    if len(loop) < 3:
        raise ValueError("Failed to build a valid closed polygon loop from OBJ edges.")
    return loop


def _load_obj_polygon_2d(obj_path: Path) -> np.ndarray:
    vertices3, faces, lines = _parse_obj_file(obj_path)
    vertices2 = vertices3[:, :2]

    edges: List[Tuple[int, int]] = []
    if faces:
        edges = _boundary_edges_from_faces(faces)
    if not edges and lines:
        edges = _edges_from_lines(lines)

    if edges:
        loop = _order_loop_from_edges(edges)
        poly = vertices2[np.asarray(loop, dtype=np.int64)]
    else:
        # Fallback: angle-sort vertices around centroid.
        c = vertices2.mean(axis=0, keepdims=True)
        rel = vertices2 - c
        ang = np.arctan2(rel[:, 1], rel[:, 0])
        order = np.argsort(ang)
        poly = vertices2[order]

    return poly.astype(np.float32)


def _segments_from_polygon(poly: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    seg_a = poly
    seg_b = np.roll(poly, shift=-1, axis=0)
    return seg_a, seg_b


def _point_in_polygon(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    # Ray casting, vectorized over points.
    x = points[:, 0][:, None]
    y = points[:, 1][:, None]

    x1 = poly[:, 0][None, :]
    y1 = poly[:, 1][None, :]
    x2 = np.roll(poly[:, 0], -1)[None, :]
    y2 = np.roll(poly[:, 1], -1)[None, :]

    eps = 1e-12
    cond = ((y1 > y) != (y2 > y)) & (
        x < (x2 - x1) * (y - y1) / (y2 - y1 + eps) + x1
    )
    inside = (np.sum(cond, axis=1) % 2) == 1
    return inside


def _min_distance_points_to_segments(
    points: np.ndarray,
    seg_a: np.ndarray,
    seg_b: np.ndarray,
    chunk_size: int = 65536,
) -> np.ndarray:
    n = points.shape[0]
    out = np.empty((n,), dtype=np.float32)

    ab = seg_b - seg_a  # [m,2]
    ab2 = np.sum(ab * ab, axis=1) + 1e-12
    m = seg_a.shape[0]

    for i in range(0, n, chunk_size):
        p = points[i : i + chunk_size]  # [k,2]
        ap = p[:, None, :] - seg_a[None, :, :]  # [k,m,2]
        t = np.sum(ap * ab[None, :, :], axis=-1) / ab2[None, :]  # [k,m]
        t = np.clip(t, 0.0, 1.0)
        closest = seg_a[None, :, :] + t[..., None] * ab[None, :, :]
        d2 = np.sum((p[:, None, :] - closest) ** 2, axis=-1)
        out[i : i + p.shape[0]] = np.sqrt(np.min(d2, axis=1)).astype(np.float32)

    if m == 0:
        raise ValueError("No boundary segments found to compute distance.")
    return out


def make_obj2d_sdf_on_queries(
    query_coords: np.ndarray,
    sim_cfg: Dict,
    coord_mode: str,
    obj_path: Path,
    sdf_scale: float = 1.0,
    chunk_size: int = 65536,
) -> np.ndarray:
    domain_size = sim_cfg.get("domain_size", [1.0, 1.0])
    shift = np.asarray(sim_cfg.get("obstacle_shift", [0.0, 0.0]), dtype=np.float32)
    scale_raw = sim_cfg.get("obstacle_scale", 1.0)
    if isinstance(scale_raw, (list, tuple)):
        if len(scale_raw) == 1:
            scale = np.asarray([scale_raw[0], scale_raw[0]], dtype=np.float32)
        else:
            scale = np.asarray([scale_raw[0], scale_raw[1]], dtype=np.float32)
    else:
        scale = np.asarray([scale_raw, scale_raw], dtype=np.float32)

    poly_local = _load_obj_polygon_2d(obj_path)  # object coordinates
    poly_world = poly_local * scale[None, :] + shift[None, :]

    if coord_mode == "normalized":
        points_phys = normalized_to_physical_coords(query_coords, domain_size)
    else:
        points_phys = query_coords.astype(np.float32)

    flat = points_phys.reshape(-1, 2)
    seg_a, seg_b = _segments_from_polygon(poly_world)
    unsigned = _min_distance_points_to_segments(flat, seg_a, seg_b, chunk_size=chunk_size)
    inside = _point_in_polygon(flat, poly_world)

    signed = unsigned
    signed[inside] *= -1.0
    sdf = signed.reshape(query_coords.shape[0], query_coords.shape[1], 1)
    sdf = sdf * float(sdf_scale)
    return sdf.astype(np.float32)


def resolve_obj_path(
    obj_path_arg: Path | None,
    cfg_path: Path,
    sim_cfg: Dict,
) -> Path:
    candidates: List[Path] = []

    if obj_path_arg is not None:
        p = obj_path_arg.expanduser()
        if p.is_absolute():
            candidates.append(p)
        else:
            candidates.append((Path.cwd() / p).resolve())

    cfg_obj = sim_cfg.get("obj_file")
    if cfg_obj is not None:
        p = Path(cfg_obj).expanduser()
        if p.is_absolute():
            candidates.append(p)
        else:
            candidates.append((cfg_path.parent / p).resolve())
            candidates.append((cfg_path.parent.parent / p).resolve())
            candidates.append((cfg_path.parent.parent.parent / p).resolve())
            candidates.append((Path.cwd() / p).resolve())

    # Deduplicate while preserving order
    seen = set()
    uniq: List[Path] = []
    for c in candidates:
        key = c.as_posix()
        if key not in seen:
            uniq.append(c)
            seen.add(key)

    for c in uniq:
        if c.exists():
            return c

    raise FileNotFoundError(
        "Could not resolve OBJ path. Checked:\n  - "
        + "\n  - ".join([c.as_posix() for c in uniq])
    )


def build_case_sdf(
    sweep_root: Path,
    case: str,
    coords: str,
    latent_nx: int,
    latent_ny: int,
    sdf_scale: float,
    shape_mode: str,
    obj_path_arg: Path | None,
    obj_chunk_size: int,
    output_dir: Path,
) -> Dict:
    cfg_path = sweep_root / case / "raw" / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config for case={case}: {cfg_path}")

    with cfg_path.open("r") as f:
        sim_cfg = json.load(f)

    domain_size = sim_cfg.get("domain_size", [1.0, 1.0])
    latent_queries = build_coords(
        nx=latent_nx,
        ny=latent_ny,
        coord_mode=coords,
        domain_size=domain_size,
    )
    resolved_obj_path = None
    if shape_mode == "circle":
        sdf = make_obstacle_sdf_on_queries(
            query_coords=latent_queries,
            sim_cfg=sim_cfg,
            coord_mode=coords,
            sdf_scale=sdf_scale,
        )
    elif shape_mode == "obj2d":
        resolved_obj_path = resolve_obj_path(obj_path_arg, cfg_path, sim_cfg)
        sdf = make_obj2d_sdf_on_queries(
            query_coords=latent_queries,
            sim_cfg=sim_cfg,
            coord_mode=coords,
            obj_path=resolved_obj_path,
            sdf_scale=sdf_scale,
            chunk_size=obj_chunk_size,
        )
    else:
        raise ValueError(f"Unknown shape_mode={shape_mode}")

    case_dir = output_dir / case
    case_dir.mkdir(parents=True, exist_ok=True)

    np.save(case_dir / "latent_queries.npy", latent_queries)
    np.save(case_dir / "latent_sdf.npy", sdf)

    meta = {
        "case": case,
        "coords": coords,
        "shape_mode": shape_mode,
        "latent_nx": latent_nx,
        "latent_ny": latent_ny,
        "sdf_scale": sdf_scale,
        "domain_size": domain_size,
        "obstacle_shift": sim_cfg.get("obstacle_shift", [0.0, 0.0]),
        "obstacle_scale": sim_cfg.get("obstacle_scale", 0.125),
        "latent_queries_shape": list(latent_queries.shape),
        "latent_sdf_shape": list(sdf.shape),
        "latent_sdf_min": float(sdf.min()),
        "latent_sdf_max": float(sdf.max()),
    }
    if resolved_obj_path is not None:
        meta["obj_path"] = resolved_obj_path.as_posix()
    with (case_dir / "meta.json").open("w") as f:
        json.dump(meta, f, indent=2)
    return meta


def main() -> None:
    args = parse_args()
    sweep_root = resolve_sweep_root(args.results_root)
    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    if not cases:
        raise ValueError("No cases provided")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: List[Dict] = []

    print(f"sweep_root={sweep_root}")
    print(
        f"build latent SDF | cases={cases} | coords={args.coords} | "
        f"latent={args.latent_nx}x{args.latent_ny} | sdf_scale={args.sdf_scale} | "
        f"shape_mode={args.shape_mode}"
    )

    for case in cases:
        meta = build_case_sdf(
            sweep_root=sweep_root,
            case=case,
            coords=args.coords,
            latent_nx=args.latent_nx,
            latent_ny=args.latent_ny,
            sdf_scale=args.sdf_scale,
            shape_mode=args.shape_mode,
            obj_path_arg=args.obj_path,
            obj_chunk_size=args.obj_chunk_size,
            output_dir=args.output_dir,
        )
        summary.append(meta)
        print(
            f"[{case}] sdf shape={tuple(meta['latent_sdf_shape'])} "
            f"min={meta['latent_sdf_min']:.6f} max={meta['latent_sdf_max']:.6f}"
        )

    with (args.output_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"saved: {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
