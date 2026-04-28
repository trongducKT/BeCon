from __future__ import annotations

from typing import List

import numpy as np

try:
    from .hypervolume import InnerHyperVolume
except ImportError:  # pragma: no cover - allows `python LCMORL/main.py`
    from hypervolume import InnerHyperVolume


def pareto_filter(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points
    keep = np.ones(points.shape[0], dtype=bool)
    for idx in range(points.shape[0]):
        if not keep[idx]:
            continue
        dominates = np.all(points >= points[idx], axis=1) & np.any(points > points[idx], axis=1)
        if np.any(dominates):
            keep[idx] = False
    return points[keep]


def _approximate_hv(
    points: np.ndarray,
    ref_point: np.ndarray,
    samples: int = 20000,
    batch_size: int = 2048,
    seed: int = 0,
) -> float:
    front = pareto_filter(points)
    if len(front) == 0:
        return 0.0

    relevant = front[np.all(front >= ref_point, axis=1)]
    if len(relevant) == 0:
        return 0.0

    upper = np.max(relevant, axis=0)
    span = upper - ref_point
    if np.any(span <= 0):
        return 0.0

    volume = float(np.prod(span))
    if volume <= 0.0:
        return 0.0

    rng = np.random.default_rng(seed)
    dominated_total = 0
    remaining = int(max(samples, 1))
    dims = relevant.shape[1]

    while remaining > 0:
        current = min(batch_size, remaining)
        sample_batch = ref_point + rng.random((current, dims), dtype=np.float32) * span
        dominated = np.any(np.all(relevant[None, :, :] >= sample_batch[:, None, :], axis=2), axis=1)
        dominated_total += int(dominated.sum())
        remaining -= current

    return float(volume * (dominated_total / float(max(samples, 1))))


def compute_hv(points: np.ndarray, ref_point: np.ndarray) -> float:
    front_np = pareto_filter(np.asarray(points, dtype=np.float32))
    if len(front_np) == 0:
        return 0.0

    ref_np = np.asarray(ref_point, dtype=np.float32).reshape(-1)
    if front_np.shape[1] >= 7:
        return _approximate_hv(front_np, ref_np)

    front = front_np.tolist()
    if len(front) == 0:
        return 0.0
    return float(InnerHyperVolume((-ref_np).tolist()).compute(front))


def compute_ut(points: np.ndarray, preferences: np.ndarray) -> float:
    front = pareto_filter(points)
    if len(front) == 0:
        return 0.0
    utilities = [np.max(front @ pref) for pref in preferences]
    return float(np.mean(utilities))


def compute_ed(points: np.ndarray) -> float:
    front = pareto_filter(points)
    if len(front) < 2:
        return 0.0
    dists = []
    for idx in range(len(front)):
        for jdx in range(idx + 1, len(front)):
            dists.append(np.linalg.norm(front[idx] - front[jdx]))
    return float(np.mean(dists)) if dists else 0.0


def simplex_grid(dim: int, levels: int) -> np.ndarray:
    if dim == 1:
        return np.ones((1, 1), dtype=np.float32)

    grid: List[List[int]] = []

    def rec(remaining: int, current: List[int], left: int) -> None:
        if remaining == 1:
            grid.append([*current, left])
            return
        for value in range(left + 1):
            rec(remaining - 1, [*current, value], left - value)

    rec(dim, [], levels)
    return np.asarray(grid, dtype=np.float32) / float(levels)


def preference_grid(dim: int, max_points: int = 32) -> np.ndarray:
    if dim <= 2:
        grid = simplex_grid(dim, max(max_points - 1, 1))
        return grid
    levels = 4
    while True:
        grid = simplex_grid(dim, levels)
        if len(grid) >= max_points or levels == 1:
            break
        levels += 1
    if len(grid) > max_points:
        indices = np.linspace(0, len(grid) - 1, num=max_points, dtype=np.int64)
        grid = grid[indices]
    return grid.astype(np.float32)


def cola_preference_grid(dim: int) -> np.ndarray:
    level_map = {
        2: 200,  # step_size = 0.005
        3: 20,   # step_size = 0.05
        4: 10,   # step_size = 0.1
        5: 5,    # step_size = 0.2
        6: 4,    # step_size = 0.25
    }
    if dim not in level_map:
        raise ValueError(f"COLA preference grid is only defined for 2-6 objectives, got dim={dim}.")
    return simplex_grid(dim, level_map[dim]).astype(np.float32)
