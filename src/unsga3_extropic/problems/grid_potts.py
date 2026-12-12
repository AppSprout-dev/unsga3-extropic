"""2-D categorical Potts grid problem with native THRML categorical backend."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from unsga3_extropic.archive import nondominated_mask
from unsga3_extropic.problems.grid_ising import Z1_MAX_DEGREE, _greedy_coloring, _grid_edges


@dataclass
class GridPottsProblem:
    """Bi-objective 2-D categorical Potts grid (unary preference vs lattice bonds).

    States ``x in {0, ..., n_categories - 1}^{rows * cols}``. Two competing
    minimization objectives:

    - ``f0(x) = sum_i unary_costs[i, x_i]``
    - ``f1(x) = sum_{e=(u,v)} pair_costs[e, x_u, x_v]``

    ``build_potts(w)`` returns ``(-w0 * unary_costs, edges, -w1 * pair_costs)``
    so THRML's ``FactorizedEBM.energy`` equals ``w0 * f0(x) + w1 * f1(x)``
    identically.
    """

    rows: int = 3
    cols: int = 3
    n_categories: int = 3
    J: float = 1.0
    frustration: float = 0.25
    periodic: bool = False
    seed: int = 0
    _edges: list[tuple[int, int]] = field(init=False, repr=False)
    _unary_costs: np.ndarray = field(init=False, repr=False)
    _pair_costs: np.ndarray = field(init=False, repr=False)
    _coloring: tuple[tuple[int, ...], ...] = field(init=False, repr=False)
    _max_degree: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.rows < 1 or self.cols < 1 or (self.rows * self.cols) < 2:
            raise ValueError("rows >= 1, cols >= 1, and rows * cols >= 2 are required")
        if self.n_categories < 2:
            raise ValueError("n_categories must be >= 2")
        if not (0.0 <= float(self.frustration) <= 1.0):
            raise ValueError("frustration must lie in [0, 1]")

        n_sites = self.rows * self.cols
        self._edges = _grid_edges(
            self.rows,
            self.cols,
            diagonals=False,
            periodic=self.periodic,
        )
        degrees = np.zeros(n_sites, dtype=np.int64)
        for u, v in self._edges:
            degrees[u] += 1
            degrees[v] += 1
        self._max_degree = int(degrees.max()) if n_sites else 0
        if self._max_degree > Z1_MAX_DEGREE:
            raise ValueError(
                f"grid max_degree={self._max_degree} exceeds Z1 ceiling {Z1_MAX_DEGREE}"
            )

        rng = np.random.default_rng(int(self.seed))
        self._unary_costs = rng.choice(
            [0.0, 0.5, 1.0, 1.5],
            size=(n_sites, self.n_categories),
        ).astype(np.float64)

        eye = np.eye(self.n_categories, dtype=np.float64)
        ferro_cost = float(self.J) * (1.0 - eye)
        antiferro_cost = float(self.J) * eye
        frustrated = rng.random(len(self._edges)) < float(self.frustration)
        self._pair_costs = np.stack(
            [antiferro_cost if is_frust else ferro_cost for is_frust in frustrated],
            axis=0,
        ).astype(np.float64)
        self._coloring = self._build_coloring()

    def _build_coloring(self) -> tuple[tuple[int, ...], ...]:
        even_rows = (self.rows % 2 == 0) or (not self.periodic) or (self.rows <= 2)
        even_cols = (self.cols % 2 == 0) or (not self.periodic) or (self.cols <= 2)
        if even_rows and even_cols:
            b0 = tuple(
                r * self.cols + c
                for r in range(self.rows)
                for c in range(self.cols)
                if (r + c) % 2 == 0
            )
            b1 = tuple(
                r * self.cols + c
                for r in range(self.rows)
                for c in range(self.cols)
                if (r + c) % 2 == 1
            )
            return tuple(blk for blk in (b0, b1) if blk)
        return _greedy_coloring(self.n_sites, self._edges)

    @property
    def n_sites(self) -> int:
        return int(self.rows * self.cols)

    @property
    def edges(self) -> list[tuple[int, int]]:
        return list(self._edges)

    @property
    def max_degree(self) -> int:
        return self._max_degree

    def coloring(self) -> tuple[tuple[int, ...], ...]:
        return self._coloring

    def objectives(self, states: np.ndarray) -> np.ndarray:
        x = np.asarray(states, dtype=np.int64)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        if x.shape[-1] != self.n_sites:
            raise ValueError(f"expected state width {self.n_sites}, got {x.shape[-1]}")
        if np.any((x < 0) | (x >= self.n_categories)):
            raise ValueError(f"state values must lie in 0..{self.n_categories - 1}")
        site_idx = np.arange(self.n_sites)[None, :]
        f0 = self._unary_costs[site_idx, x].sum(axis=1)
        if self._edges:
            edge_idx = np.arange(len(self._edges))[None, :]
            u = np.array([a for a, _ in self._edges], dtype=np.int64)
            v = np.array([b for _, b in self._edges], dtype=np.int64)
            f1 = self._pair_costs[edge_idx, x[:, u], x[:, v]].sum(axis=1)
        else:
            f1 = np.zeros(x.shape[0], dtype=np.float64)
        out = np.stack([f0, f1], axis=-1)
        return out[0] if single else out

    def build_potts(
        self, w: np.ndarray
    ) -> tuple[np.ndarray, list[tuple[int, int]], np.ndarray]:
        weights = np.asarray(w, dtype=np.float64).reshape(-1)
        if weights.shape != (2,):
            raise ValueError(f"expected 2 weights, got shape {weights.shape}")
        unary = (-weights[0] * self._unary_costs).astype(np.float32)
        pairwise = (-weights[1] * self._pair_costs).astype(np.float32)
        return unary, list(self._edges), pairwise

    def make_backend(self):
        from unsga3_extropic.backends.thrml_potts import ThrmlPottsBackend

        return ThrmlPottsBackend(
            n_sites=self.n_sites,
            n_categories=self.n_categories,
            build_potts=self.build_potts,
            objective_fn=self.objectives,
            coloring=self._coloring,
        )

    def enumerate_front(self) -> tuple[np.ndarray, np.ndarray]:
        total = self.n_categories ** self.n_sites
        if total > 20_000:
            raise ValueError(
                f"exact enumeration capped at 20000 states, got {total}"
            )
        idx = np.arange(total, dtype=np.int64)
        cols = []
        rem = idx
        for _ in range(self.n_sites):
            cols.append(rem % self.n_categories)
            rem = rem // self.n_categories
        states = np.stack(cols[::-1], axis=1)
        objs = self.objectives(states)
        mask = nondominated_mask(objs)
        return states[mask], objs[mask]
