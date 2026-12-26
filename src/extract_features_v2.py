"""
FEP EEG - FEATURE EXTRACTION v2  (Review 2)

* Only channels of type EEG are used; types are read from *_channels.tsv.
  If the tsv names differ from the recording names (EEG001...), rows are mapped
  by position (BIDS guarantees the same order) and channels are renamed to the
  real electrode labels.
* Window length is a command-line option (default 5 s).
* Welch PSD uses 2-s segments with 50 % overlap (0.5 Hz resolution).
* Per-window peak-to-peak amplitude is stored as a QC column.
* Outputs: features_long_*.csv, features_spatial_*.csv (Repr. B),
           features_global_*.csv (Repr. A), channel_audit_*.csv

Usage:  python src/extract_features_v2.py --data data/ds003944 --window 5 --max-windows 60
"""

import argparse
import os
import re
import sys

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 40)}
FEATURE_NAMES = (["mean", "std", "variance", "rms"]
                 + [f"{b}_power" for b in BANDS] + [f"{b}_relative" for b in BANDS])


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--window", type=float, default=5.0)
    p.add_argument("--fmin", type=float, default=1.0)
    p.add_argument("--fmax", type=float, default=40.0)
    p.add_argument("--reref", choices=["none", "average"], default="none")
    p.add_argument("--max-windows", type=int, default=None)
    return p.parse_args()


def find_subject_id(path):
    for part in os.path.normpath(path).split(os.sep):
        if part.startswith("sub-"):
            return part
    m = re.search(r"(sub-[A-Za-z0-9]+)", os.path.basename(path))
    return m.group(1) if m else None


def load_channel_types(vhdr_path, raw):
    """Return dict name -> type using BIDS channels.tsv; map by position if names differ."""
    tsv = vhdr_path.replace("_eeg.vhdr", "_channels.tsv")
    types = {}
    if os.path.exists(tsv):
        ch = pd.read_csv(tsv, sep="\t")
        if {"name", "type"} <= set(ch.columns):
            tsv_names = ch["name"].astype(str).tolist()
            tsv_types = ch["type"].astype(str).str.upper().tolist()
            if set(tsv_names) & set(raw.ch_names):
                types = dict(zip(tsv_names, tsv_types))
            elif len(tsv_names) == len(raw.ch_names):
                raw.rename_channels(dict(zip(raw.ch_names, tsv_names)))  # map by position
                types = dict(zip(tsv_names, tsv_types))
            else:
                print(f"  WARNING: channels.tsv has {len(tsv_names)} rows, recording has "
                      f"{len(raw.ch_names)} channels; using name heuristics")
        if "status" in ch.columns:
            bad = ch.loc[ch["status"].astype(str).str.lower() == "bad", "name"].astype(str).tolist()
            raw.info["bads"] = [b for b in bad if b in raw.ch_names]
    for name in raw.ch_names:
        if name not in types:
            up = name.upper()
            types[name] = ("EOG" if "EOG" in up else "ECG" if ("ECG" in up or "EKG" in up)
                           else "EMG" if "EMG" in up else "EEG")
    return types


def extract_features(signal, sfreq, fmin, fmax):
    f = {"mean": float(np.mean(signal)), "std": float(np.std(signal)),
         "variance": float(np.var(signal)), "rms": float(np.sqrt(np.mean(signal ** 2)))}
    nperseg = int(min(len(signal), 2 * sfreq))
    freqs, psd = welch(signal, fs=sfreq, nperseg=nperseg, noverlap=nperseg // 2)
    keep = (freqs >= fmin) & (freqs <= fmax)
    freqs, psd = freqs[keep], psd[keep]
    powers = {}
    for band, (lo, hi) in BANDS.items():
        m = (freqs >= lo) & (freqs < hi)
        powers[band] = float(np.trapezoid(psd[m], freqs[m])) if m.any() else 0.0
        f[f"{band}_power"] = powers[band]
    total = sum(powers.values())
    for band in BANDS:
        f[f"{band}_relative"] = powers[band] / total if total > 0 else 0.0
    return f


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    tag = f"w{args.window:g}s" + ("_avgref" if args.reref == "average" else "")

    part_file = os.path.join(args.data, "participants.tsv")
    if not os.path.exists(part_file):
        sys.exit(f"participants.tsv not found at {part_file}")
    participants = pd.read_csv(part_file, sep="\t")
    if "type" not in participants.columns:
        sys.exit(f"'type' column missing; columns = {list(participants.columns)}")
    labels = dict(zip(participants["participant_id"].astype(str), participants["type"].astype(str)))
    print("participants.tsv:", len(participants), "rows;", participants["type"].value_counts().to_dict())

    vhdr_files = sorted(os.path.join(r, f) for r, _, files in os.walk(args.data)
                        for f in files if f.lower().endswith(".vhdr"))
    print("BrainVision recordings found:", len(vhdr_files))
    if not vhdr_files:
        sys.exit("no .vhdr files under " + args.data)

    long_rows, audit_rows, failed = [], [], []

    for i, vhdr in enumerate(vhdr_files, 1):
        sid = find_subject_id(vhdr)
        print(f"\n[{i}/{len(vhdr_files)}] {sid}  {vhdr}")
        if sid is None or sid not in labels:
            print("  SKIP: subject not in participants.tsv")
            failed.append((vhdr, "no label"))
            continue
        try:
            raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose=False)
            sfreq = raw.info["sfreq"]
            ch_types = load_channel_types(vhdr, raw)
            counts = pd.Series(ch_types).value_counts().to_dict()
            eeg_names = [n for n in raw.ch_names if ch_types[n] == "EEG" and n not in raw.info["bads"]]
            print(f"  channels: total={len(raw.ch_names)} {counts} bads={raw.info['bads']} "
                  f"-> EEG used={len(eeg_names)}  sfreq={sfreq:g} Hz  duration={raw.n_times / sfreq:.1f} s")

            raw.pick(eeg_names)
            if args.reref == "average":
                raw.set_eeg_reference("average", projection=False, verbose=False)
            raw.filter(args.fmin, args.fmax, verbose=False)
            data = raw.get_data()

            win = int(round(args.window * sfreq))
            n_win = data.shape[1] // win
            if args.max_windows:
                n_win = min(n_win, args.max_windows)
            print(f"  windows: {n_win} x {args.window:g} s")

            for w in range(n_win):
                seg = data[:, w * win:(w + 1) * win]
                for c, name in enumerate(eeg_names):
                    feats = extract_features(seg[c], sfreq, args.fmin, args.fmax)
                    feats.update({"subject_id": sid, "type": labels[sid], "window": w + 1,
                                  "channel": c + 1, "channel_name": name,
                                  "ptp_uV": float(np.ptp(seg[c]) * 1e6)})
                    long_rows.append(feats)

            audit_rows.append({
                "subject_id": sid, "type": labels[sid], "sfreq": sfreq,
                "duration_s": round(raw.n_times / sfreq, 1), "n_channels_total": len(ch_types),
                **{f"n_{k.lower()}": v for k, v in counts.items()},
                "n_bad": len(raw.info["bads"]), "n_eeg_used": len(eeg_names), "n_windows": n_win})
        except Exception as e:
            print("  ERROR:", e)
            failed.append((vhdr, str(e)))

    if not long_rows:
        sys.exit("no features extracted")

    id_cols = ["subject_id", "type", "window", "channel", "channel_name"]
    long_df = pd.DataFrame(long_rows)[id_cols + FEATURE_NAMES + ["ptp_uV"]]
    long_df.to_csv(os.path.join(args.out, f"features_long_{tag}.csv"), index=False)

    spatial = long_df.pivot_table(index=["subject_id", "type", "window"],
                                  columns="channel_name", values=FEATURE_NAMES)
    spatial.columns = [f"{ch}__{feat}" for feat, ch in spatial.columns]
    spatial = spatial.reset_index()
    spatial["ptp_max_uV"] = long_df.groupby(["subject_id", "type", "window"])["ptp_uV"].max().values
    spatial.to_csv(os.path.join(args.out, f"features_spatial_{tag}.csv"), index=False)

    glob = long_df.groupby(["subject_id", "type", "window"])[FEATURE_NAMES].mean().reset_index()
    glob["ptp_max_uV"] = spatial["ptp_max_uV"].values
    glob.to_csv(os.path.join(args.out, f"features_global_{tag}.csv"), index=False)

    audit = pd.DataFrame(audit_rows)
    audit.to_csv(os.path.join(args.out, f"channel_audit_{tag}.csv"), index=False)

    print("\n" + "=" * 70)
    print(f"subjects processed: {len(audit)}   failed: {len(failed)}")
    print("class counts (subjects):", audit["type"].value_counts().to_dict())
    print("long rows:", len(long_df), " spatial rows:", len(spatial), " global rows:", len(glob))
    print("\nchannel audit:")
    print(audit.to_string(index=False))
    for f, why in failed:
        print("FAILED:", f, "-", why)


if __name__ == "__main__":
    main()