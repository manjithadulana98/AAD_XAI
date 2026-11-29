"""Post hoc, descriptive (written after the level-3b analysis and the oracle occlusion check).

How much can the level-3b electrode test detect? The model's channel scores average over its 3 test
subjects (S4, S8, S9, fixed in every run). This applies the same zero-occlusion and the same rule
(median AUROC >= 0.9) to the matched-filter oracle of scripts/planted_oracle_occlusion.py on those
3 subjects, data seeds 0-9 at the main SNRs, paired with the model's runs (same data seed). The
oracle fits its filter on the data it is scored on, so the comparison is generous to it.
Does not change any level-3b verdict.
usage: python scripts/planted_oracle_3subj.py <xai_level3b_A.json> <xai_level3b_B.json>
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
_spec = importlib.util.spec_from_file_location("planted_oracle_occlusion", _ROOT / "scripts" / "planted_oracle_occlusion.py")
po = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(po)
from aad_xai.data.planted_sources import PlantedSpec, make_planted_trials  # noqa: E402

TEST = ("S4", "S8", "S9")


def oracle_on_subjects(cond, seed, subjects=TEST):
    """(accuracy, zero-occlusion planted AUROC, Cz rank) of the oracle on the given subjects."""
    center, band, snr = po.CONDITIONS[cond]
    trials, truth = make_planted_trials(PlantedSpec(center=center, band_hz=band, snr_db=snr, decoy="Cz",
                                                    decoy_snr_db=0.0), n_subjects=18, trials_per_story=4,
                                        trial_s=50.0, sfreq=po.SFREQ, seed=seed)
    subs = po.subject_windows([t for t in trials if t.subject_id in subjects], truth, band)
    mask = np.zeros(len(truth.names), bool)
    mask[truth.planted_idx] = True                                               # (C,)
    acc = np.mean(np.concatenate([po.margins(np.einsum("c,ncw->nw", w, X), ra, ri) > 0
                                  for X, ra, ri, w in subs.values()]))
    sc = po.zmean([po.occlusion_drops(X, ra, ri, w, "zero") for X, ra, ri, w in subs.values()])
    return float(acc), po.auroc(sc, mask), po.rank_of(sc, truth.decoy_idx)


def main(path_a, path_b):
    model = {}
    for p in (path_a, path_b):
        for r in json.load(open(p))["results"]:
            if r["stage"] in ("sweep", "main") and r["snr_db"] == po.CONDITIONS[r["condition"]][2]:
                assert tuple(s["subject"] for s in r["subjects"]) == TEST
                model[(r["condition"], r["seed"])] = r["metrics"]
    for cond, (_, _, snr) in po.CONDITIONS.items():
        o = [oracle_on_subjects(cond, s) for s in range(10)]
        m = [model[(cond, s)] for s in range(10)]
        o_auc = np.array([x[1] for x in o])
        print(f"{cond} {snr:+.1f} dB, test subjects {', '.join(TEST)}, data seeds 0-9")
        print(f"  oracle accuracy median {np.median([x[0] for x in o]):.3f}")
        print(f"  oracle zero-occlusion AUROC median {np.median(o_auc):.3f} (min {o_auc.min():.2f}); "
              f">= 0.9 in {(o_auc >= 0.9).sum()}/10; rule {'PASS' if np.median(o_auc) >= 0.9 else 'fail'}")
        for meth in ("occlusion_zero", "occlusion_permute", "ig"):
            a = np.array([x[f"auroc_{meth}"] for x in m])
            print(f"  model {meth:18s} AUROC median {np.median(a):.3f} (min {a.min():.2f}); "
                  f"below the oracle in {(a < o_auc).sum()}/10 paired seeds")
        print(f"  Cz zero-occlusion rank: oracle {[x[2] for x in o]}, model "
              f"{[x['decoy_rank_occlusion_zero'] for x in m]}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:3])
