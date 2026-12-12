"""Optional extro-torx 0.0.3 Directed Factor Graph (DFG) chain sampler.

Not a ``SamplingBackend`` and not called by ``WeightSweepLoop``. Uses the
``torx.DFG`` API introduced in ``extro-torx`` 0.0.3 on Python >= 3.10 to sample a
two-variable discrete binary Markov chain ``x0 -> x1`` whose exact analytical
joint distribution over ``{00, 01, 10, 11}`` is known in closed form.

``torx`` and ``jax`` are imported lazily inside :meth:`TorxDfgChainSampler.sample`
so core ``unsga3_extropic`` stays NumPy-only when the optional ``torx`` extra is
not installed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DEFAULT_P0 = 0.35
DEFAULT_P1_GIVEN_0 = 0.20
DEFAULT_P1_GIVEN_1 = 0.85
DEFAULT_N_SAMPLES = 2048
DEFAULT_SEED = 0
DFG_ABS_TOLERANCE = 0.05


def _validate_prob(name: str, value: float) -> float:
    f = float(value)
    if not math.isfinite(f) or not (0.0 < f < 1.0):
        raise ValueError(f"{name} must lie strictly in (0, 1), got {value!r}")
    return f


@dataclass(frozen=True)
class TorxDfgResult:
    """Samples and joint distribution check for one ``TorxDfgChainSampler`` run."""

    samples: np.ndarray
    empirical_joint: dict[str, float]
    exact_joint: dict[str, float]
    max_abs_error: float
    n_samples: int
    seed: int


def _load_torx_dfg():
    try:
        import equinox as eqx
        import jax
        import jax.numpy as jnp
        import torx
    except ImportError as exc:
        raise ImportError(
            "TorxDfgChainSampler requires the optional 'torx' extra "
            '(pip install -e ".[torx]", extro-torx>=0.0.3).'
        ) from exc

    if not hasattr(torx, "DFG") or not hasattr(torx, "AbstractMatrixFactor"):
        raise ImportError(
            "TorxDfgChainSampler requires extro-torx>=0.0.3 with torx.DFG support."
        )
    return eqx, jax, jnp, torx


@dataclass(frozen=True)
class TorxDfgChainSampler:
    """Two-node directed factor graph ``x0 -> x1`` over binary variables in ``{0, 1}``.

    Not a ``SamplingBackend``, not THRML, not Thermalizers, and not a hardware
    runner.
    """

    p0: float = DEFAULT_P0
    p1_given_0: float = DEFAULT_P1_GIVEN_0
    p1_given_1: float = DEFAULT_P1_GIVEN_1

    def __post_init__(self) -> None:
        object.__setattr__(self, "p0", _validate_prob("p0", self.p0))
        object.__setattr__(self, "p1_given_0", _validate_prob("p1_given_0", self.p1_given_0))
        object.__setattr__(self, "p1_given_1", _validate_prob("p1_given_1", self.p1_given_1))

    def exact_joint_probabilities(self) -> dict[str, float]:
        """Exact analytical joint distribution over ``00``, ``01``, ``10``, ``11``."""
        p0 = float(self.p0)
        p10 = float(self.p1_given_0)
        p11 = float(self.p1_given_1)
        return {
            "00": (1.0 - p0) * (1.0 - p10),
            "01": (1.0 - p0) * p10,
            "10": p0 * (1.0 - p11),
            "11": p0 * p11,
        }

    def sample(
        self,
        n_samples: int = DEFAULT_N_SAMPLES,
        *,
        seed: int = DEFAULT_SEED,
    ) -> TorxDfgResult:
        n = int(n_samples)
        if n < 1:
            raise ValueError("n_samples must be >= 1")
        seed_int = int(seed)

        eqx, jax, jnp, torx = _load_torx_dfg()

        class _PriorBinaryFactor(torx.AbstractMatrixFactor):
            p0: float = eqx.field(static=True)
            input_states: dict
            output_states: jax.Array

            def __init__(self, p0: float) -> None:
                self.p0 = float(p0)
                self.input_states = {}
                self.output_states = jnp.array([0, 1], dtype=jnp.int32)

            def init_params(self, key):
                del key
                return jnp.array([1.0 - self.p0, self.p0], dtype=jnp.float32)

            def get_log_probability_matrix(self, params, info=None, site_info=None):
                del info, site_info
                probs = jnp.asarray(params, dtype=jnp.float32)
                return jnp.log(probs)[None, :]

            def sample(self, key, inputs, params, info=None, site_info=None, return_aux=False):
                logits = self.get_log_output_distribution(inputs, params, info, site_info)
                sampler = site_info if site_info is not None else torx.JaxPRNGSampler()
                draw = jnp.asarray(sampler.categorical(key, logits), dtype=jnp.int32)
                if return_aux:
                    return draw, None
                return draw

        class _CondBinaryFactor(torx.AbstractMatrixFactor):
            p1_given_0: float = eqx.field(static=True)
            p1_given_1: float = eqx.field(static=True)
            input_states: dict
            output_states: jax.Array

            def __init__(self, p1_given_0: float, p1_given_1: float) -> None:
                self.p1_given_0 = float(p1_given_0)
                self.p1_given_1 = float(p1_given_1)
                self.input_states = {"x0": jnp.array([0, 1], dtype=jnp.int32)}
                self.output_states = jnp.array([0, 1], dtype=jnp.int32)

            def init_params(self, key):
                del key
                return jnp.array(
                    [
                        [1.0 - self.p1_given_0, self.p1_given_0],
                        [1.0 - self.p1_given_1, self.p1_given_1],
                    ],
                    dtype=jnp.float32,
                )

            def get_log_probability_matrix(self, params, info=None, site_info=None):
                del info, site_info
                return jnp.log(jnp.asarray(params, dtype=jnp.float32))

            def sample(self, key, inputs, params, info=None, site_info=None, return_aux=False):
                logits = self.get_log_output_distribution(inputs, params, info, site_info)
                sampler = site_info if site_info is not None else torx.JaxPRNGSampler()
                draw = jnp.asarray(sampler.categorical(key, logits), dtype=jnp.int32)
                if return_aux:
                    return draw, None
                return draw

        pair_factor = torx.DeterministicFactor(
            fn=lambda inputs, _params: jnp.stack([inputs["x0"], inputs["x1"]], axis=-1),
            input_ports={
                "x0": jax.ShapeDtypeStruct((), jnp.int32),
                "x1": jax.ShapeDtypeStruct((), jnp.int32),
            },
            output_spec=jax.ShapeDtypeStruct((2,), jnp.int32),
        )

        dfg = torx.DFG(
            sites=(
                torx.Site("x0", _PriorBinaryFactor(self.p0), (), (), "x0", None, None),
                torx.Site(
                    "x1",
                    _CondBinaryFactor(self.p1_given_0, self.p1_given_1),
                    ("x0",),
                    ("x0",),
                    "x1",
                    None,
                    None,
                ),
                torx.Site("pair", pair_factor, ("x0", "x1"), ("x0", "x1"), None, None, None),
            ),
            input_ports={},
            output_name="pair",
        )

        key = jax.random.key(seed_int)
        k_init, k_samp = jax.random.split(key, 2)
        params = dfg.init_params(k_init)
        info = torx.DFGInfo(expose_site_outputs=False, default_site_info=torx.JaxPRNGSampler())
        keys = jax.random.split(k_samp, n)
        raw = jax.vmap(lambda k: dfg.sample(k, {}, params, info=info))(keys)
        samples = np.asarray(raw, dtype=np.int64)

        b0 = samples[:, 0]
        b1 = samples[:, 1]
        empirical = {
            "00": float(np.mean((b0 == 0) & (b1 == 0))),
            "01": float(np.mean((b0 == 0) & (b1 == 1))),
            "10": float(np.mean((b0 == 1) & (b1 == 0))),
            "11": float(np.mean((b0 == 1) & (b1 == 1))),
        }
        exact = self.exact_joint_probabilities()
        max_err = max(abs(empirical[k] - exact[k]) for k in ("00", "01", "10", "11"))
        return TorxDfgResult(
            samples=samples,
            empirical_joint=empirical,
            exact_joint=exact,
            max_abs_error=float(max_err),
            n_samples=n,
            seed=seed_int,
        )
