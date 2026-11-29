"""Exploratory check after level 3b: does the matched-filter oracle itself depend on the decoy?

Level 3b (RESULTS_LOG 2026-11-29): at realistic accuracy every channel method ranks the
attention-blind decoy Cz in its top 6. Cz carries (r_A + r_B)/sqrt(2) through the plant's TRF and
band, so it shares the plant's attended component and a detector can use it as a reference (a
suppressor variable). If the near-optimal linear detector also depends on Cz, ranking Cz high
describes reliance correctly and the decoy test penalises it.

Oracle (as scripts/planted_oracle.py): per subject the matched filter w = Sigma^-1 a on the
band-passed EEG (a = planted indicator); per 5-s window the margin is corr(w'x, r_att) -
corr(w'x, r_ign), with r the TRF-filtered candidate envelopes. Occlusion as in the model harness:
zero (or replace from another window) one electrode, filter fixed; score = mean margin drop per
subject; z-scored per subject and averaged; rank 1 = largest drop.
Data as the level-3b notebook: 18 subjects, 4 trials per story, 50 s, decoy Cz at 0 dB; all 18
subjects (the oracle needs no training split). Seeds 0-2; the level-3b sweep SNRs.

Rule (written before this script was run; post hoc relative to level 3b, so exploratory):
- Statistic: median over seeds 0-2 of the zero-occlusion rank of Cz.
- SUPPORTED if, in both conditions, it is <= 6 at the main SNR (delta_T7 -35 dB, theta_P8 -40 dB)
  and > 6 at -20 dB (the model's own pattern).
- NOT SUPPORTED if it is > 6 at the main SNR in both conditions. Otherwise MIXED.
- Descriptive: permute-occlusion rank of Cz, the oracle's accuracy, and the oracle's planted-
  electrode AUROC (zero-occlusion) along the sweep.
- Whatever the outcome, the level-3b verdicts stand; this reads only the 4 decoy failures.
usage: python scripts/planted_oracle_occlusion.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aad_xai.data.planted_sources import (PlantedSpec, bandpass, make_planted_trials,  # noqa: E402
                                          neural_response, trf_kernel)

SFREQ, W = 64.0, 320                    # 5-s windows at 64 Hz
CONDITIONS = {"delta_T7": ("T7", (1.0, 4.0), -35.0), "theta_P8": ("P8", (4.0, 8.0), -40.0)}
SNRS = [-40.0, -35.0, -32.5, -30.0, -27.5, -25.0, -22.5, -20.0]
SEEDS = [0, 1, 2]


def _corr_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise Pearson correlation of (N, T) arrays -> (N,)."""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / (np.sqrt((a * a).sum(1) * (b * b).sum(1)) + 1e-12)


def subject_windows(trials, truth, band):
    """{subject: (X (N, C, W) band-passed windows, R_att (N, W), R_ign (N, W), w (C,))}."""
    out = {}
    a = np.zeros(len(truth.names))
    a[truth.planted_idx] = 1.0                                                   # (C,)
    for sid in sorted({t.subject_id for t in trials}):
        st = [t for t in trials if t.subject_id == sid]
        k = trf_kernel(truth.lags_s[sid], SFREQ)
        xs, ra, ri = [], [], []
        for t in st:
            x = bandpass(t.eeg, SFREQ, band)                                     # (C, T)
            r = [neural_response(e, k, SFREQ, band) for e in (t.audio_a, t.audio_b)]
            att, ign = (r[0], r[1]) if t.label == 0 else (r[1], r[0])
            for i in range(0, x.shape[1] - W + 1, W):
                xs.append(x[:, i:i + W]), ra.append(att[i:i + W]), ri.append(ign[i:i + W])
        X = np.stack(xs)                                                         # (N, C, W)
        S = np.cov(np.concatenate([bandpass(t.eeg, SFREQ, band) for t in st], axis=1)) + 1e-6 * np.eye(len(a))
        out[sid] = (X, np.stack(ra), np.stack(ri), np.linalg.solve(S, a))
    return out


def margins(y, r_att, r_ign):
    """(N,) correlation margins of filtered windows y (N, W)."""
    return _corr_rows(y, r_att) - _corr_rows(y, r_ign)


def occlusion_drops(X, r_att, r_ign, w, mode="zero", seed=0):
    """(C,) mean margin drop when each electrode is removed, filter w fixed."""
    y = np.einsum("c,ncw->nw", w, X)                                             # (N, W)
    base = margins(y, r_att, r_ign).mean()
    perm = np.random.default_rng(seed).permutation(len(X))
    fixed = perm == np.arange(len(X))
    perm[fixed] = (perm[fixed] + 1) % len(X)                                     # no window keeps its own
    drops = np.empty(X.shape[1])
    for c in range(X.shape[1]):
        yc = y - w[c] * X[:, c]
        if mode == "permute":
            yc = yc + w[c] * X[perm, c]
        drops[c] = base - margins(yc, r_att, r_ign).mean()
    return drops


def zmean(vectors):
    return np.mean([(v - v.mean()) / (v.std() + 1e-12) for v in vectors], axis=0)


def rank_of(scores, idx):
    """1 = highest score."""
    return int((np.asarray(scores) > scores[idx]).sum() + 1)


def auroc(scores, positive):
    r = rankdata(scores)
    n1, n0 = positive.sum(), (~positive).sum()
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def run(cond, snr, seed, n_subjects=18, trials_per_story=4):
    center, band, _ = CONDITIONS[cond]
    spec = PlantedSpec(center=center, band_hz=band, snr_db=snr, decoy="Cz", decoy_snr_db=0.0)
    trials, truth = make_planted_trials(spec, n_subjects=n_subjects, trials_per_story=trials_per_story,
                                        trial_s=50.0, sfreq=SFREQ, seed=seed)
    subs = subject_windows(trials, truth, band)
    acc = np.mean(np.concatenate([margins(np.einsum("c,ncw->nw", w, X), ra, ri) > 0
                                  for X, ra, ri, w in subs.values()]))
    mask = np.zeros(len(truth.names), bool)
    mask[truth.planted_idx] = True
    res = {"acc": float(acc)}
    for mode in ("zero", "permute"):
        sc = zmean([occlusion_drops(X, ra, ri, w, mode) for X, ra, ri, w in subs.values()])
        res[f"cz_rank_{mode}"] = rank_of(sc, truth.decoy_idx)
        res[f"auroc_{mode}"] = auroc(sc, mask)
    return res


def verdict(ranks: dict) -> str:
    """ranks: {cond: {snr: median Cz zero-occlusion rank}}."""
    at_main = {c: ranks[c][CONDITIONS[c][2]] for c in CONDITIONS}
    if all(at_main[c] <= 6 and ranks[c][-20.0] > 6 for c in CONDITIONS):
        return "SUPPORTED"
    if all(at_main[c] > 6 for c in CONDITIONS):
        return "NOT SUPPORTED"
    return "MIXED"


def main():
    ranks = {}
    for cond in CONDITIONS:
        ranks[cond] = {}
        for snr in SNRS:
            rs = [run(cond, snr, s) for s in SEEDS]
            ranks[cond][snr] = float(np.median([r["cz_rank_zero"] for r in rs]))
            print(f"{cond} {snr:+6.1f} dB  oracle acc {np.median([r['acc'] for r in rs]):.3f}  "
                  f"Cz rank zero {[r['cz_rank_zero'] for r in rs]} permute {[r['cz_rank_permute'] for r in rs]}  "
                  f"planted AUROC zero {np.median([r['auroc_zero'] for r in rs]):.3f} "
                  f"permute {np.median([r['auroc_permute'] for r in rs]):.3f}", flush=True)
    print("verdict:", verdict(ranks))


if __name__ == "__main__":
    main()
