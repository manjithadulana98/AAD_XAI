"""Oracle occlusion check (scripts/planted_oracle_occlusion.py)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("planted_oracle_occlusion",
                                               _ROOT / "scripts" / "planted_oracle_occlusion.py")
po = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(po)


def _toy(n=40, t=320, seed=0):
    rng = np.random.default_rng(seed)
    r_att, r_ign = rng.standard_normal((n, t)), rng.standard_normal((n, t))
    X = 0.5 * rng.standard_normal((n, 4, t))                    # (N, C, W)
    X[:, 0] += r_att                                             # channel 0 carries the attended response
    return X, r_att, r_ign


def test_occlusion_drops_signal_channel_first():
    X, ra, ri = _toy()
    w = np.array([1.0, 0.2, 0.2, 0.0])
    for mode in ("zero", "permute"):
        d = po.occlusion_drops(X, ra, ri, w, mode)
        assert d.shape == (4,)
        assert np.argmax(d) == 0
        assert d[3] == 0.0                                       # zero filter weight -> no effect


def test_suppressor_reference_has_a_cost():
    """A channel holding (r_att + r_ign), used as a reference, is needed by the detector."""
    X, ra, ri = _toy()
    X[:, 1] = 3.0 * (ra + ri)                                    # attention-blind decoy
    w = np.array([1.0, -1.0 / 6.0, 0.0, 0.0])                    # plant minus half the decoy
    d = po.occlusion_drops(X, ra, ri, w, "zero")
    assert d[1] > 0


def test_verdict_rules():
    hi, lo = 1.0, 20.0
    ranks = {"delta_T7": {-35.0: hi, -20.0: lo}, "theta_P8": {-40.0: hi, -20.0: lo}}
    assert po.verdict(ranks) == "SUPPORTED"
    ranks["theta_P8"][-20.0] = hi
    assert po.verdict(ranks) == "MIXED"
    ranks = {"delta_T7": {-35.0: lo, -20.0: lo}, "theta_P8": {-40.0: lo, -20.0: lo}}
    assert po.verdict(ranks) == "NOT SUPPORTED"


def test_run_small_high_snr():
    r = po.run("delta_T7", -10.0, 0, n_subjects=2, trials_per_story=1)
    assert r["acc"] > 0.9
    assert r["auroc_zero"] > 0.9
    assert 1 <= r["cz_rank_zero"] <= 64
