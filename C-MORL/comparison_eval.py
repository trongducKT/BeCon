from __future__ import annotations

from typing import Any

import numpy as np

from comparison.common import summarize_eval


def project_archive_to_preferences(
    archive_returns: np.ndarray,
    archive_mean_costs: np.ndarray | None,
    preferences: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    returns = np.asarray(archive_returns, dtype=np.float32)
    prefs = np.asarray(preferences, dtype=np.float32)
    if returns.size == 0:
        returns = np.zeros((0, prefs.shape[1]), dtype=np.float32)
    elif returns.ndim == 1:
        returns = returns.reshape(1, -1)

    if archive_mean_costs is None:
        costs = np.zeros((len(returns),), dtype=np.float32)
    else:
        costs = np.asarray(archive_mean_costs, dtype=np.float32).reshape(-1)

    if len(returns) == 0:
        empty_returns = np.zeros((len(prefs), prefs.shape[1]), dtype=np.float32)
        empty_costs = np.zeros((len(prefs),), dtype=np.float32)
        empty_indices = -np.ones((len(prefs),), dtype=np.int64)
        return empty_returns, empty_costs, empty_indices

    utilities = prefs @ returns.T
    selected_indices = np.argmax(utilities, axis=1).astype(np.int64)
    selected_returns = returns[selected_indices]
    selected_costs = costs[selected_indices] if len(costs) > 0 else np.zeros((len(selected_indices),), dtype=np.float32)
    return selected_returns, selected_costs, selected_indices


def build_archive_eval_payload(
    archive_returns: np.ndarray,
    archive_mean_costs: np.ndarray | None,
    preferences: np.ndarray,
    budget: float,
    env_id: str | None = None,
) -> dict[str, Any]:
    prefs_np = np.asarray(preferences, dtype=np.float32)
    archive_returns_np = np.asarray(archive_returns, dtype=np.float32)
    if archive_returns_np.size == 0:
        archive_returns_np = np.zeros((0, prefs_np.shape[1]), dtype=np.float32)
    elif archive_returns_np.ndim == 1:
        archive_returns_np = archive_returns_np.reshape(1, -1)

    if archive_mean_costs is None:
        archive_costs_np = np.zeros((len(archive_returns_np),), dtype=np.float32)
    else:
        archive_costs_np = np.asarray(archive_mean_costs, dtype=np.float32).reshape(-1)

    selected_returns, selected_costs, selection_indices = project_archive_to_preferences(
        archive_returns_np,
        archive_costs_np,
        prefs_np,
    )
    valid_selection_indices = selection_indices[selection_indices >= 0]
    if len(valid_selection_indices) > 0:
        _, first_positions = np.unique(valid_selection_indices, return_index=True)
        metric_selection_indices = valid_selection_indices[np.sort(first_positions)]
        metric_returns = archive_returns_np[metric_selection_indices]
        metric_costs = archive_costs_np[metric_selection_indices] if len(archive_costs_np) > 0 else np.zeros((len(metric_selection_indices),), dtype=np.float32)
    else:
        metric_selection_indices = np.zeros((0,), dtype=np.int64)
        metric_returns = archive_returns_np
        metric_costs = archive_costs_np

    selected_metrics = summarize_eval(
        returns=metric_returns,
        preferences=prefs_np,
        mean_costs=metric_costs,
        budget=budget,
        env_id=env_id,
    )
    archive_metrics = summarize_eval(
        returns=archive_returns_np,
        preferences=prefs_np,
        mean_costs=archive_costs_np,
        budget=budget,
        env_id=env_id,
    )
    return {
        "returns": selected_returns,
        "mean_costs": selected_costs,
        "metrics": selected_metrics,
        "extra": {
            "archive_returns": archive_returns_np.tolist(),
            "archive_mean_costs": archive_costs_np.tolist(),
            "archive_metrics": archive_metrics,
            "selection_indices": selection_indices.tolist(),
            "metric_selection_indices": metric_selection_indices.tolist(),
            "archive_size": int(len(archive_returns_np)),
        },
    }
