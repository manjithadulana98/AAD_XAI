"""5-seed CA-TCN-protocol analysis (scripts/analyse_catcn_seeds.py) on synthetic outputs."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("analyse_catcn_seeds", _ROOT / "scripts" / "analyse_catcn_seeds.py")
an = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(an)

SUBJ = {"A": ["S1", "S2"], "B": ["S3", "S4"]}
T = 3840                                                  # 60-s trials at 64 Hz


def _grid(win, hop, trials):
    rows = [(tid, st, y) for tid, y in trials for st in range(0, T - win + 1, hop)]
    return (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]))


def _meta(fid):
    trials = [(f"{fid}_T0", 0), (f"{fid}_T1", 1)]
    m = {"trial_ids": np.array([t for t, _ in trials]), "trial_lens": np.array([T, T])}
    for g, (win, hop) in {"test5": (320, 160), "test1": (64, 32), "test2": (128, 64)}.items():
        m[f"{g}_trial"], m[f"{g}_start"], m[f"{g}_label"] = _grid(win, hop, trials)
    return m


def _logits(labels, rng, signal, noise=1.0):
    d = signal * (2 * labels - 1) + noise * rng.standard_normal(len(labels))
    return np.stack([-d / 2, d / 2], axis=1)              # (N, 2); class 1 iff d > 0


def _arrays(meta, prefix, rng, signal, shuffled_signal=0.0):
    a = {f"{prefix}_{g}_logits": _logits(meta[f"{g}_label"], rng, signal) for g in ("test1", "test2", "test5")}
    for kind in ("shifted", "swapped"):
        a[f"{prefix}_test5_{kind}_logits"] = _logits(meta["test5_label"], rng, shuffled_signal)
    return a


def _write(tmp_path, *, drop=None, tree_b="tree1", bad_window=False, shuffled_signal=0.0):
    rng = np.random.default_rng(0)
    cal = tmp_path / "cal" / "results_calibration_ea"
    cal.mkdir(parents=True)
    folds = [f"loso_{s}_f{k}" for p in "AB" for s in SUBJ[p] for k in range(2)]
    json.dump({"folds": {"CT": [{"fold_id": f, "meta": {"test_subjects": [f.split("_")[1]]}} for f in folds]}},
              open(cal / "calibration_ea.json", "w"))
    for f in folds:
        m = _meta(f)
        np.savez(cal / f"ct_{f}.npz", **m, **_arrays(m, "st60_s42", rng, 0.3, shuffled_signal),
                 **_arrays(m, "full_s42", rng, 0.3))
    for p in "AB":
        for s in (1, 2, 3, 4):
            if drop == (p, s):
                continue
            d = tmp_path / "seeds" / f"k_{p}_{s}" / f"results_loso_catcn_seeds_{p}_s{s}"
            d.mkdir(parents=True)
            pf = [f for f in folds if f.split("_")[1] in SUBJ[p]]
            json.dump({"commit": "c", "src_tree": tree_b if (p, s) == ("B", 4) else "tree1", "part": p, "seed": s,
                       "folds": [{"fold_id": f} for f in pf]}, open(d / f"loso_catcn_seeds_{p}_s{s}.json", "w"))
            for f in pf:
                m = _meta(f)
                if bad_window and (p, s) == ("A", 2):
                    m["test5_start"] = m["test5_start"] + 1
                np.savez(d / f"{f}.npz", **m, **_arrays(m, f"st60_s{s}", rng, 0.3, shuffled_signal),
                         **_arrays(m, f"loso_ea_s{s}", rng, 0.3))
    return tmp_path / "cal", tmp_path / "seeds"


def _run(tmp_path, **kw):
    return an.analyse(*_write(tmp_path, **kw), out=lambda *_: None, expected_folds=8)


def test_outcome_rules():
    base = {L: "level" for L in an.LENGTHS}
    assert an.outcome(base) == "PARITY"
    assert an.outcome({**base, 50: "above"}) == "LEAD"
    assert an.outcome({**base, 1: "below", 25: "above"}) == "LEAD"      # 1 s not in the "below" test
    assert an.outcome({**base, 2: "below", 25: "above"}) == "BEHIND"


def test_ensemble_beats_single_seeds_and_gates_pass(tmp_path):
    r = _run(tmp_path)
    assert r["info"]["src_tree"] == "tree1"
    ens5, single5 = r["ensemble"][1][5][0], r["single_mean"][1][5][0]
    assert ens5 > single5                                     # independent noise averages out
    assert r["controls_clean"]
    assert set(r["full"]) == set(an.LENGTHS)


def test_missing_run_fails(tmp_path):
    with pytest.raises(AssertionError):
        _run(tmp_path, drop=("B", 3))


def test_src_tree_mismatch_fails(tmp_path):
    with pytest.raises(AssertionError):
        _run(tmp_path, tree_b="tree2")


def test_window_mismatch_fails(tmp_path):
    with pytest.raises(AssertionError):
        _run(tmp_path, bad_window=True)


def test_informative_control_flagged(tmp_path):
    assert not _run(tmp_path, shuffled_signal=1.0)["controls_clean"]
