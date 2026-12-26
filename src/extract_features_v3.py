"""
FEP EEG - FEATURE EXTRACTION v3  (brain-focused features for ICA-cleaned data)

v2 averaged everything into 14 whole-head numbers. v3 keeps WHERE and adds measures
that the psychosis EEG literature actually reports. Per 5-s window:

  Regional spectral power (5 regions x 6 = 30)
      frontal / central / temporal / parietal / occipital
      relative delta, theta, alpha, beta, gamma (share of 1-40 Hz power)
      log10 absolute alpha power
  Alpha rhythm (3)
      iaf_peak     individual alpha peak frequency (7-13 Hz, posterior channels)
      iaf_cog      alpha centre of gravity (7-13 Hz, posterior) - more robust than the peak
      post_theta_alpha_ratio   posterior theta / alpha power
  Aperiodic 1/f component (2)
      aperiodic_exponent, aperiodic_offset: straight-line fit of log-power vs log-frequency
      (2-40 Hz, 7-14 Hz alpha range excluded); a steeper spectrum = larger exponent
  Connectivity (10 region pairs x 3 bands = 30)
      debiased squared weighted phase-lag index (wPLI, Vinck 2011) between region-average
      signals in theta, alpha, beta (pooled over 1-s segments and band frequencies).
      wPLI ignores zero-lag coupling, so it is less affected by volume conduction.

Feature names use "<group>__<name>", e.g. occipital__alpha_relative, conn__alpha__frontal-parietal,
so subsets can be selected later with repeated_cv.py --feature-regex.

Input: a BrainVision/BIDS folder written by ica_clean.py (data/derivatives/ica).
Output: <out>/features_v3_w5s.csv (one row per window, same ID columns as v2).

Usage:
    python src/extract_features_v3.py --data data/derivatives/ica --out results/v3 --window 5 --max-windows 60
"""

import argparse
import itertools
import os
import re
import sys
import warnings

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch, stft

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_features_v2 import find_subject_id, load_channel_types  # noqa: E402

warnings.filterwarnings("ignore")
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 40)}
CONN_BANDS = ("theta", "alpha", "beta")
REGIONS = ("frontal", "central", "temporal", "parietal", "occipital")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/derivatives/ica")
    p.add_argument("--out", default="results/v3")
    p.add_argument("--window", type=float, default=5.0)
    p.add_argument("--max-windows", type=int, default=60)
    p.add_argument("--fmin", type=float, default=1.0)
    p.add_argument("--fmax", type=float, default=40.0)
    return p.parse_args()


def region_of(name):
    """10-05 label -> region (None for mastoids / unknown)."""
    n = name.upper()
    if n in ("M1", "M2", "A1", "A2"):
        return None
    if n.startswith(("FP", "AF")) or re.fullmatch(r"F(\d+|Z)", n):
        return "frontal"
    if n.startswith(("FT", "TP")) or re.fullmatch(r"T(\d+|Z)", n):
        return "temporal"
    if n.startswith("FC") or re.fullmatch(r"C(\d+|Z)", n):
        return "central"
    if n.startswith("CP") or re.fullmatch(r"P(\d+|Z)", n):
        return "parietal"
    if n.startswith(("PO", "O", "I")):
        return "occipital"
    return None


def band_power(freqs, psd, lo, hi):
    m = (freqs >= lo) & (freqs < hi)
    return float(np.trapezoid(psd[m], freqs[m])) if m.any() else 0.0


def spectral_features(freqs, psd_ch, groups, fmin, fmax):
    """psd_ch: (n_channels, n_freqs). groups: region -> channel indices."""
    f = {}
    for reg, idx in groups.items():
        psd = psd_ch[idx].mean(axis=0)
        pw = {b: band_power(freqs, psd, lo, hi) for b, (lo, hi) in BANDS.items()}
        tot = sum(pw.values())
        for b in BANDS:
            f[f"{reg}__{b}_relative"] = pw[b] / tot if tot > 0 else 0.0
        f[f"{reg}__log_alpha_power"] = np.log10(pw["alpha"] + 1e-30)

    post = np.concatenate([groups[r] for r in ("parietal", "occipital") if r in groups])
    psd = psd_ch[post].mean(axis=0)
    a = (freqs >= 7) & (freqs <= 13)
    f["alpha__iaf_peak"] = float(freqs[a][np.argmax(psd[a])])
    f["alpha__iaf_cog"] = float(np.sum(freqs[a] * psd[a]) / np.sum(psd[a]))
    f["alpha__post_theta_alpha_ratio"] = (band_power(freqs, psd, 4, 8)
                                          / max(band_power(freqs, psd, 8, 13), 1e-30))

    gpsd = psd_ch.mean(axis=0)
    m = (freqs >= 2) & (freqs <= min(40, fmax)) & ~((freqs >= 7) & (freqs <= 14))
    slope, intercept = np.polyfit(np.log10(freqs[m]), np.log10(gpsd[m] + 1e-30), 1)
    f["aperiodic__exponent"] = -slope
    f["aperiodic__offset"] = intercept
    return f


def wpli_features(region_signals, sfreq):
    """region_signals: dict region -> 1-D signal. 1-s STFT segments, 50% overlap."""
    names = list(region_signals)
    X = np.array([region_signals[r] for r in names])
    nper = int(sfreq)
    freqs, _, Z = stft(X, fs=sfreq, nperseg=nper, noverlap=nper // 2, boundary=None,
                       padded=False)                                   # (reg, freq, seg)
    f = {}
    for (i, ri), (j, rj) in itertools.combinations(enumerate(names), 2):
        im = np.imag(Z[i] * np.conj(Z[j]))                            # (freq, seg)
        for b in CONN_BANDS:
            lo, hi = BANDS[b]
            x = im[(freqs >= lo) & (freqs < hi)].ravel()               # pool bins x segments
            # debiased squared wPLI (Vinck et al., 2011): ~0 for unrelated signals
            s, s_abs, s_sq = x.sum(), np.abs(x).sum(), (x ** 2).sum()
            den = s_abs ** 2 - s_sq
            f[f"conn__{b}__{ri}-{rj}"] = float((s ** 2 - s_sq) / den) if den > 0 else 0.0
    return f


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    part = pd.read_csv(os.path.join(a.data, "participants.tsv"), sep="\t")
    labels = dict(zip(part["participant_id"].astype(str), part["type"].astype(str)))
    vhdrs = sorted(os.path.join(r, fn) for r, _, fs in os.walk(a.data) for fn in fs
                   if fn.lower().endswith(".vhdr"))
    print(f"recordings: {len(vhdrs)}")

    rows, failed = [], []
    for k, vhdr in enumerate(vhdrs, 1):
        sid = find_subject_id(vhdr)
        if sid not in labels:
            continue
        try:
            raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose=False)
            types = load_channel_types(vhdr, raw)
            eeg = [n for n in raw.ch_names if types[n] == "EEG" and n not in raw.info["bads"]]
            raw.pick(eeg).filter(a.fmin, a.fmax, verbose=False)
            sf = raw.info["sfreq"]
            groups = {}
            for i, n in enumerate(eeg):
                r = region_of(n)
                if r:
                    groups.setdefault(r, []).append(i)
            groups = {r: np.array(groups[r]) for r in REGIONS if r in groups}
            data = raw.get_data()
            win = int(round(a.window * sf))
            n_win = min(data.shape[1] // win, a.max_windows or 10 ** 9)
            for w in range(n_win):
                seg = data[:, w * win:(w + 1) * win]
                freqs, psd = welch(seg, fs=sf, nperseg=int(2 * sf), noverlap=int(sf))
                keep = (freqs >= a.fmin) & (freqs <= a.fmax)
                feats = spectral_features(freqs[keep], psd[:, keep], groups, a.fmin, a.fmax)
                feats.update(wpli_features({r: seg[idx].mean(axis=0)
                                            for r, idx in groups.items()}, sf))
                feats.update({"subject_id": sid, "type": labels[sid], "window": w + 1,
                              "ptp_max_uV": float(np.ptp(seg, axis=1).max() * 1e6)})
                rows.append(feats)
            print(f"[{k}/{len(vhdrs)}] {sid}: {n_win} windows, regions "
                  + ", ".join(f"{r}={len(i)}" for r, i in groups.items()))
        except Exception as e:
            print(f"[{k}/{len(vhdrs)}] {sid}: ERROR {e!r}")
            failed.append(sid)

    df = pd.DataFrame(rows)
    first = ["subject_id", "type", "window", "ptp_max_uV"]
    df = df[first + [c for c in df.columns if c not in first]]
    out = os.path.join(a.out, f"features_v3_w{a.window:g}s.csv")
    df.to_csv(out, index=False)
    print(f"\n{df['subject_id'].nunique()} recordings, {len(df)} windows, "
          f"{df.shape[1] - len(first)} features -> {out}")
    if failed:
        print("FAILED:", failed)


if __name__ == "__main__":
    main()
