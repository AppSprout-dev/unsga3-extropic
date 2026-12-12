"""2-D lattice Ising multiobjective problems with explicit graph coloring."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from unsga3_extropic.archive import nondominated_mask

# Published Z1 per-pbit degree ceiling (ROADMAP glossary / specs).
Z1_MAX_DEGREE = 16


def _grid_edges(
    rows: int,
    cols: int,
    *,
    diagonals: bool = False,
    periodic: bool = False,
) -> list[tuple[int, int]]:
    edges_set: set[tuple[int, int]] = set()
    offsets = [(0, 1), (1, 0)]
    if diagonals:
        offsets.extend([(1, 1), (1, -1)])
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            for dr, dc in offsets:
                nr = r + dr
                nc = c + dc
                if periodic:
                    nr %= rows
                    nc %= cols
                elif not (0 <= nr < rows and 0 <= nc < cols):
                    continue
                v = nr * cols + nc
                if u == v:
                    continue
                edges_set.add((min(u, v), max(u, v)))
    return sorted(edges_set)


def _greedy_coloring(n_spins: int, edges: list[tuple[int, int]]) -> tuple[tuple[int, ...], ...]:
    adj: list[list[int]] = [[] for _ in range(n_spins)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    colors = [-1] * n_spins
    for u in range(n_spins):
        used = {colors[v] for v in adj[u] if colors[v] >= 0}
        c = 0
        while c in used:
            c += 1
        colors[u] = c
    n_colors = max(colors) + 1 if colors else 1
    return tuple(
        tuple(idx for idx, col in enumerate(colors) if col == c)
        for c in range(n_colors)
    )


@dataclass
class GridIsingProblem:
    """Bi-objective 2-D lattice Ising problem (unary field vs frustrated coupling).

    Spins ``s in {-1, +1}^{rows * cols}`` correspond to binary decisions
    ``x = (s + 1) / 2 in {0, 1}^N``. Two competing objectives:

    - ``f0(s) = -sum_i h_i * s_i`` (local unary site alignment)
    - ``f1(s) = -sum_{(u,v) in E} J_{uv} * s_u * s_v`` (pairwise lattice bonds)

    Under scalarization ``w = (w0, w1)``, ``build_ising(w)`` produces biases
    ``b = w0 * h`` and couplings ``J_w = w1 * J`` so THRML's ``IsingEBM``
    energy ``-(b . s + sum J_{w,uv} s_u s_v)`` equals ``w0 * f0 + w1 * f1``
    exactly.

    When ``diagonals=False`` (degree <= 4), non-periodic / even-periodic lattices
    use the 2-color checkerboard ``(r + c) % 2``. When ``diagonals=True``
    (degree <= 8), non-periodic / even-periodic lattices use a 4-color block
    schedule ``2 * (r % 2) + (c % 2)``. Every generated graph satisfies
    ``max_degree <= 16``.
    """

    rows: int = 4
    cols: int = 4
    J: float = 1.0
    frustration: float = 0.3
    diagonals: bool = False
    periodic: bool = False
    seed: int = 0
    _h: np.ndarray = field(init=False, repr=False)
    _edges: list[tuple[int, int]] = field(init=False, repr=False)
    _couplings: np.ndarray = field(init=False, repr=False)
    _coloring: tuple[tuple[int, ...], ...] = field(init=False, repr=False)
    _max_degree: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.rows < 1 or self.cols < 1 or (self.rows * self.cols) < 2:
            raise ValueError("rows >= 1, cols >= 1, and rows * cols >= 2 are required")
        if not (0.0 <= float(self.frustration) <= 1.0):
            raise ValueError("frustration must lie in [0, 1]")
        n_spins = self.rows * self.cols
        self._edges = _grid_edges(
            self.rows,
            self.cols,
            diagonals=self.diagonals,
            periodic=self.periodic,
        )
        degrees = np.zeros(n_spins, dtype=np.int64)
        for u, v in self._edges:
            degrees[u] += 1
            degrees[v] += 1
        self._max_degree = int(degrees.max()) if n_spins else 0
        if self._max_degree > Z1_MAX_DEGREE:
            raise ValueError(
                f"grid max_degree={self._max_degree} exceeds Z1 ceiling {Z1_MAX_DEGREE}"
            )

        rng = np.random.default_rng(int(self.seed))
        self._h = rng.choice([-1.0, -0.5, 0.5, 1.0], size=n_spins).astype(np.float64)
        signs = np.where(
            rng.random(len(self._edges)) < float(self.frustration),
            -1.0,
            1.0,
        )
        self._couplings = (float(self.J) * signs).astype(np.float64)
        self._coloring = self._build_coloring()

    def _build_coloring(self) -> tuple[tuple[int, ...], ...]:
        even_rows = (self.rows % 2 == 0) or (not self.periodic) or (self.rows <= 2)
        even_cols = (self.cols % 2 == 0) or (not self.periodic) or (self.cols <= 2)
        if even_rows and even_cols:
            if not self.diagonals:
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
            buckets: list[list[int]] = [[] for _ in range(4)]
            for r in range(self.rows):
                for c in range(self.cols):
                    buckets[2 * (r % 2) + (c % 2)].append(r * self.cols + c)
            return tuple(tuple(blk) for blk in buckets if blk)
        return _greedy_coloring(self.n_spins, self._edges)

    @property
    def n_spins(self) -> int:
        return int(self.rows * self.cols)

    @property
    def edges(self) -> list[tuple[int, int]]:
        return list(self._edges)

    @property
    def max_degree(self) -> int:
        return self._max_degree

    @property
    def h(self) -> np.ndarray:
        return self._h.copy()

    @property
    def couplings(self) -> np.ndarray:
        return self._couplings.copy()

    def coloring(self) -> tuple[tuple[int, ...], ...]:
        return self._coloring

    def objectives_from_spins(self, spins_pm1: np.ndarray) -> np.ndarray:
        s = np.asarray(spins_pm1, dtype=np.float64)
        single = s.ndim == 1
        if single:
            s = s[None, :]
        if s.shape[-1] != self.n_spins:
            raise ValueError(f"expected spin width {self.n_spins}, got {s.shape[-1]}")
        f0 = -(s @ self._h)
        if self._edges:
            u = np.array([a for a, _ in self._edges], dtype=np.int64)
            v = np.array([b for _, b in self._edges], dtype=np.int64)
            f1 = -((s[:, u] * s[:, v]) @ self._couplings)
        else:
            f1 = np.zeros(s.shape[0], dtype=np.float64)
        out = np.stack([f0, f1], axis=-1)
        return out[0] if single else out

    def evaluate(self, decisions_01: np.ndarray) -> np.ndarray:
        x = np.asarray(decisions_01, dtype=np.float64)
        return self.objectives_from_spins(2.0 * x - 1.0)

    def build_ising(
        self, w: np.ndarray
    ) -> tuple[np.ndarray, list[tuple[int, int]], np.ndarray]:
        weights = np.asarray(w, dtype=np.float64).reshape(-1)
        if weights.shape != (2,):
            raise ValueError(f"expected 2 weights, got shape {weights.shape}")
        biases = (weights[0] * self._h).astype(np.float32)
        pair_j = (weights[1] * self._couplings).astype(np.float32)
        return biases, list(self._edges), pair_j

    def make_backend(self):
        from unsga3_extropic.backends.thrml_ising import ThrmlIsingBackend

        return ThrmlIsingBackend(
            n_spins=self.n_spins,
            build_ising=self.build_ising,
            objective_fn=self.objectives_from_spins,
            coloring=self._coloring,
        )

    def enumerate_front(self) -> tuple[np.ndarray, np.ndarray]:
        if self.n_spins > 16:
            raise ValueError(
                f"exact enumeration requires n_spins <= 16, got {self.n_spins}"
            )
        ints = np.arange(1 << self.n_spins, dtype=np.uint32)[:, None]
        bits = (ints >> np.arange(self.n_spins, dtype=np.uint32)) & 1
        dec = bits.astype(np.float64)
        objs = self.evaluate(dec)
        mask = nondominated_mask(objs)
        return dec[mask], objs[mask]
