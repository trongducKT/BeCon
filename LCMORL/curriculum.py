from __future__ import annotations

import numpy as np

try:
    from .metrics import cola_preference_grid, preference_grid
except ImportError:
    from metrics import cola_preference_grid, preference_grid


class PreferenceCoverageBuffer:
    """P2 – Preference-coverage curriculum via UCB over simplex cells.

    The preference simplex is discretised into cells taken from the COLA
    evaluation grid.  Each cell tracks visit count and cumulative utility
    (w · return).  At sampling time an UCB score determines which under-
    explored region of preference space to target next.

    Mathematical form
    -----------------
    UCB score for cell i:
        score_i = mean_i + C * sqrt(log(N + 1) / n_i)
    where N = total visits, n_i = visits to cell i.

    A small Dirichlet perturbation is added to the chosen cell centre so
    that the agent never samples the exact same preference twice in a row.
    """

    def __init__(
        self,
        reward_dim: int,
        ucb_coef: float = 1.0,
        max_cells: int = 100,
        dirichlet_noise: float = 0.05,
    ) -> None:
        self.reward_dim = reward_dim
        self.ucb_coef = float(ucb_coef)
        self.dirichlet_noise = float(dirichlet_noise)

        # Use the COLA evaluation grid as cell centres, capped at max_cells
        try:
            grid = cola_preference_grid(reward_dim).astype(np.float32)
        except ValueError:
            grid = preference_grid(reward_dim, max_points=max_cells).astype(np.float32)
        self.cells: np.ndarray = grid[:max_cells]
        n = len(self.cells)

        # Laplace-smooth initialisation: treat every cell as visited once
        self.visit_counts: np.ndarray = np.ones(n, dtype=np.float64)
        self.sum_returns: np.ndarray = np.zeros(n, dtype=np.float64)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def update(self, preference: np.ndarray, utility: float) -> None:
        """Record performance for the nearest cell to *preference*."""
        idx = self._nearest_cell(preference)
        self.visit_counts[idx] += 1.0
        self.sum_returns[idx] += float(utility)

    def sample(self, rng: np.random.Generator | None = None) -> np.ndarray:
        """Return a preference vector sampled by UCB coverage policy."""
        if rng is None:
            rng = np.random.default_rng()
        ucb_scores = self._ucb_scores()
        # Softmax over UCB scores for differentiable stochastic selection
        shifted = ucb_scores - ucb_scores.max()
        probs = np.exp(shifted)
        probs /= probs.sum()
        idx = rng.choice(len(self.cells), p=probs)
        cell_centre = self.cells[idx].copy()
        # Add Dirichlet noise to avoid exact repetition
        noise = rng.dirichlet(np.ones(self.reward_dim)).astype(np.float32)
        blended = (1.0 - self.dirichlet_noise) * cell_centre + self.dirichlet_noise * noise
        blended = np.clip(blended, 1e-8, None)
        return (blended / blended.sum()).astype(np.float32)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _nearest_cell(self, preference: np.ndarray) -> int:
        pref = np.asarray(preference, dtype=np.float32)
        dists = np.linalg.norm(self.cells - pref, axis=-1)
        return int(np.argmin(dists))

    def _ucb_scores(self) -> np.ndarray:
        N = self.visit_counts.sum()
        mean_ret = self.sum_returns / self.visit_counts
        bonus = self.ucb_coef * np.sqrt(np.log(N + 1.0) / self.visit_counts)
        return mean_ret + bonus
