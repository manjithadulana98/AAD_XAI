"""5-seed StimulusGAT ensemble with calibration EA under the AADNet / CA-TCN protocol.

usage: python -I scripts/analyse_catcn_seeds.py <calibration-EA output dir> <seeds output dir>

Inputs: the outputs of notebooks/kaggle_run_dtu_calibration_ea.py (seed 42: calibration_ea.json and
ct_<fold>.npz) and the 8 kernels of notebooks/kaggle_run_dtu_loso_catcn_protocol_seeds.py (seeds 1-4,
parts A and B: loso_catcn_seeds_<part>_s<seed>.json and <fold>.npz, one directory per kernel).
Rules: in the notebook header; written and tested on synthetic outputs before any of the 8 kernels
ran, not to be changed after them.
- Gates: each (part, seed) once; per seed the folds of seed 42; identical test windows across the
  five seeds; one src tree for all 8 kernels.
- PRIMARY: 5-seed st60 ensemble (mean logits) vs the published CA-TCN mean per length, 95% subject
  bootstrap CI: "above" / "level" / "below". Outcome LEAD / PARITY / BEHIND (see outcome()).
- Secondary: mean of the single-seed accuracies (like for like with CA-TCN's single model), same
  rule; ensemble minus seed 42, per-subject Wilcoxon, Holm over 6 ("helps" iff positive and
  Holm p < 0.05 at some length).
- Controls (ensemble, 5 s, shifted / swapped): subject Wilcoxon vs 0.5 p >= 0.05, no subject >= 0.6.
- Descriptive: transductive-EA ensemble, per-seed means.
"""
from __future__ import annotations

import glob
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location("analyse_calibration_ea",
                                               Path(__file__).resolve().parent / "analyse_calibration_ea.py")
ac = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ac)

LENGTHS = ac.CT_LENGTHS                     # [1, 2, 5, 10, 25, 50]
CATCN = ac.CATCN
NEW_SEEDS, PARTS = (1, 2, 3, 4), ("A", "B")
ALL_SEEDS = (42,) + NEW_SEEDS
CAL = "st60"
GRIDS = ("test1", "test2", "test5")
META = ("test5_trial", "test5_start", "test5_label", "test1_trial", "test1_label", "test2_trial", "test2_label",
        "trial_ids", "trial_lens")


def outcome(verdicts: dict) -> str:
    """verdicts {L: "above" | "level" | "below"} -> LEAD / PARITY / BEHIND (1 s not in the "below" test)."""
    if any(verdicts[L] == "below" for L in LENGTHS if L >= 2):
        return "BEHIND"
    return "LEAD" if any(v == "above" for v in verdicts.values()) else "PARITY"


def _load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def load(cal_dir, seeds_dir, expected_folds=144):
    """{fold_id: {"meta": ..., "subject": str, seed: {arm_grid_kind: logits}}} plus the run info."""
    cal_json = Path(glob.glob(str(Path(cal_dir) / "**" / "calibration_ea.json"), recursive=True)[0])
    folds42 = {f["fold_id"]: f for f in json.load(open(cal_json))["folds"]["CT"]}
    assert len(folds42) == expected_folds, len(folds42)
    runs = {}
    for js in glob.glob(str(Path(seeds_dir) / "**" / "loso_catcn_seeds_*_s*.json"), recursive=True):
        j = json.load(open(js))
        key = (j["part"], int(j["seed"]))
        assert key not in runs, f"duplicate run {key}"
        runs[key] = (Path(js).parent, j)
    assert set(runs) == {(p, s) for p in PARTS for s in NEW_SEEDS}, f"runs present: {sorted(runs)}"
    trees = {j["src_tree"] for _, j in runs.values()}
    assert len(trees) == 1 and "" not in trees, f"src trees differ: {trees}"

    data = {}
    for fid, f in folds42.items():
        z = _load(cal_json.parent / f"ct_{fid}.npz")
        data[fid] = {"subject": f["meta"]["test_subjects"][0], "meta": {k: z[k] for k in META},
                     42: {k.replace("_s42", ""): v for k, v in z.items() if k.endswith("_logits")}}
    for s in NEW_SEEDS:
        fids = set()
        for p in PARTS:
            d, j = runs[(p, s)]
            for rec in j["folds"]:
                fid = rec["fold_id"]
                assert fid in data and fid not in fids, (s, fid)
                fids.add(fid)
                z = _load(d / f"{fid}.npz")
                for k in META:
                    assert np.array_equal(z[k], data[fid]["meta"][k]), f"windows differ: seed {s} {fid} {k}"
                logits = {}
                for k, v in z.items():
                    if k.startswith(f"{CAL}_s{s}_"):
                        logits[k.replace(f"_s{s}", "")] = v
                    elif k.startswith(f"loso_ea_s{s}_"):
                        logits[k.replace(f"loso_ea_s{s}", "full")] = v
                data[fid][s] = logits
        assert fids == set(data), f"seed {s}: {len(fids)} folds, expected {len(data)}"
    return data, {"src_tree": trees.pop(), "commits": sorted({j["commit"] for _, j in runs.values()})}


def subject_acc(data, seeds, arm=CAL, L=5, kind="logits"):
    """Per-subject accuracy (mean over folds) of the mean-logit ensemble of ``seeds``; (n_subj,)."""
    acc = defaultdict(list)
    for fid, d in data.items():
        z = dict(d["meta"])
        for g in GRIDS:
            key = f"{arm}_{g}_{kind}"
            if all(key in d[s] for s in seeds):
                z[f"ens_{g}_{kind}"] = np.mean([d[s][key] for s in seeds], axis=0)
        a = ac.Outputs._fold_acc(z, "ens", L, kind)
        if not np.isnan(a):
            acc[d["subject"]].append(a)
    subj = sorted(acc, key=lambda s: int(s[1:]))
    return np.array([np.mean(acc[s]) for s in subj])


def _rule(x, out, label):
    verdicts, rows = {}, {}
    for L, xs in x.items():
        ci = ac.boot_ci(xs)
        verdicts[L] = ac.verdict(CATCN[L], ci)
        rows[L] = (float(xs.mean()), ci)
    out(f"  {label}: " + "  ".join(f"{L}s {rows[L][0]:.4f} [{rows[L][1][0]:.3f}, {rows[L][1][1]:.3f}] {verdicts[L]}"
                                 for L in LENGTHS))
    return verdicts, rows


def analyse(cal_dir, seeds_dir, out=print, expected_folds=144) -> dict:
    data, info = load(cal_dir, seeds_dir, expected_folds)
    res = {"info": info}
    out(f"gates passed: 8 runs, {len(data)} folds per seed, identical windows, src tree {info['src_tree']}")
    out(f"commits: {info['commits']}")
    out("  CA-TCN: " + ", ".join(f"{L} s {v:.3f}" for L, v in CATCN.items()))

    out("\n=== PRIMARY: 5-seed st60 ensemble vs CA-TCN ===")
    ens = {L: subject_acc(data, ALL_SEEDS, CAL, L) for L in LENGTHS}
    res["ensemble"] = _rule(ens, out, "ensemble")
    res["outcome"] = outcome(res["ensemble"][0])
    out(f"  OUTCOME: {res['outcome']}")

    out("\n=== Secondary: mean of single-seed accuracies (like for like) ===")
    single = {s: {L: subject_acc(data, (s,), CAL, L) for L in LENGTHS} for s in ALL_SEEDS}
    mean_single = {L: np.mean([single[s][L] for s in ALL_SEEDS], axis=0) for L in LENGTHS}
    res["single_mean"] = _rule(mean_single, out, "single-seed mean")
    res["single_outcome"] = outcome(res["single_mean"][0])
    out(f"  OUTCOME (like for like): {res['single_outcome']}")
    for L in LENGTHS:
        out(f"  {L:>2}s per-seed means: " + ", ".join(f"{s} {single[s][L].mean():.4f}" for s in ALL_SEEDS))

    out("\n=== Secondary: ensemble minus seed 42 (Holm over 6) ===")
    diffs = [float((ens[L] - single[42][L]).mean()) for L in LENGTHS]
    ps = [ac._wil(ens[L] - single[42][L]) for L in LENGTHS]
    hp = ac.holm(ps)
    res["vs_seed42"] = {L: {"diff": d, "p": p, "holm": h} for L, d, p, h in zip(LENGTHS, diffs, ps, hp)}
    res["helps"] = any(d > 0 and h < 0.05 for d, h in zip(diffs, hp))
    for L, d, h in zip(LENGTHS, diffs, hp):
        out(f"  {L:>2}s {100 * d:+.2f} points (Holm p {h:.3g}), higher in "
            f"{int((ens[L] > single[42][L]).sum())}/{len(ens[L])} subjects")
    out(f"  ensemble helps: {res['helps']}")

    out("\n=== Controls (ensemble, 5 s) ===")
    res["controls_clean"] = True
    for kind in ("shifted_logits", "swapped_logits"):
        a = subject_acc(data, ALL_SEEDS, CAL, 5, kind)
        p = ac._wil(a - 0.5)
        ok = p >= 0.05 and a.max() < 0.6
        res["controls_clean"] &= bool(ok)
        out(f"  {kind.split('_')[0]}: mean {a.mean():.4f}, p {p:.3g}, max subject {a.max():.3f} -> "
            f"{'clean' if ok else 'NOT CLEAN'}")

    out("\n=== Descriptive: transductive-EA ensemble ===")
    full = {L: subject_acc(data, ALL_SEEDS, "full", L) for L in LENGTHS}
    res["full"] = {L: float(v.mean()) for L, v in full.items()}
    out("  " + "  ".join(f"{L}s {v:.4f}" for L, v in res["full"].items()))
    return res


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    analyse(*sys.argv[1:3])
