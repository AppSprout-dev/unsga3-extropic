"""Tests for optional extro-torx 0.0.3 DFG binary chain sampler."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from unsga3_extropic.torx_dfg import DFG_ABS_TOLERANCE, TorxDfgChainSampler

HAS_TORX = importlib.util.find_spec("torx") is not None


def test_torx_dfg_validation_and_exact_joint_numpy():
    sampler = TorxDfgChainSampler(p0=0.35, p1_given_0=0.20, p1_given_1=0.85)
    exact = sampler.exact_joint_probabilities()
    assert sum(exact.values()) == pytest.approx(1.0, rel=1e-12)
    assert exact["00"] == pytest.approx(0.65 * 0.80, rel=1e-12)
    assert exact["01"] == pytest.approx(0.65 * 0.20, rel=1e-12)
    assert exact["10"] == pytest.approx(0.35 * 0.15, rel=1e-12)
    assert exact["11"] == pytest.approx(0.35 * 0.85, rel=1e-12)

    with pytest.raises(ValueError, match="p0"):
        TorxDfgChainSampler(p0=0.0)
    with pytest.raises(ValueError, match="p1_given_0"):
        TorxDfgChainSampler(p1_given_0=1.0)
    with pytest.raises(ValueError, match="p1_given_1"):
        TorxDfgChainSampler(p1_given_1=float("nan"))
    with pytest.raises(ValueError, match="n_samples"):
        sampler.sample(n_samples=0)


@pytest.mark.torx
@pytest.mark.skipif(not HAS_TORX, reason="requires the optional torx extra (extro-torx>=0.0.3)")
def test_torx_dfg_chain_sampler_matches_exact_joint():
    sampler = TorxDfgChainSampler(p0=0.35, p1_given_0=0.20, p1_given_1=0.85)
    res = sampler.sample(n_samples=4096, seed=7)
    assert res.samples.shape == (4096, 2)
    assert np.all(np.isin(res.samples, (0, 1)))
    assert res.n_samples == 4096
    assert res.seed == 7
    assert sum(res.empirical_joint.values()) == pytest.approx(1.0, abs=1e-9)
    assert res.max_abs_error < DFG_ABS_TOLERANCE
