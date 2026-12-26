"""
FEP EEG - WHERE DID THE SIGNAL GO?  (follow-up to ica_clean.py)

Full ICA cleaning lowered classification from ~0.59 to ~0.55 balanced accuracy.
Two explanations:
  (a) the baseline result was partly driven by artifacts (eye / muscle)
  (b) ICA removed real brain signal along with the artifacts
This script builds two extra versions of every recording from the ICA already
fitted by ica_clean.py (no new ICA fit, same preprocessing, same bad channels):

  artifact  = preprocessed - fully cleaned
              ONLY the part ICA threw away. If features from this predict the
              diagnosis about as well as the baseline, (a) is supported.
  eyeheart  = only eye (blink / VEOG) and heart (ECG) components removed, muscle
              components kept. Diagnostic only: if accuracy recovers here, the
              group difference sat in the muscle components (a confound to report,
              or ICLabel calling brain components 'muscle').

Both are written in the same BIDS-like layout as ica_clean.py, so
extract_features_v2.py and repeated_cv.py run on them unchanged.

Usage (project root):
    python src/artifact_check.py --data data/ds003944 --ica data/derivatives/ica
then see the run list printed at the end.
"""

import argparse
import os
import shutil
import sys
import time

import mne
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_features_v2 import find_subject_id  # noqa: E402
from ica_clean import load_recording, write_outputs  # noqa: E402

EYE_HEART = ("eye blink", "heart beat", "veog_corr", "ecg_ctps")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/ds003944", help="raw BIDS root")
    p.add_argument("--ica", default="data/derivatives/ica", help="ica_clean.py output root")
    p.add_argument("--out-artifact", default="data/derivatives/ica_artifact")
    p.add_argument("--out-eyeheart", default="data/derivatives/ica_eyeheart")
    p.add_argument("--subjects", nargs="*", default=None)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def preprocess_like_ica_clean(vhdr, bads, params):
    """Exactly the steps ica_clean.py applied before fitting ICA."""
    raw, original_names = load_recording(vhdr)
    if abs(raw.info["sfreq"] - params["sfreq"]) > 1e-3:
        raw.resample(params["sfreq"], verbose=False)
    raw.info["bads"] = [b for b in bads if b in raw.ch_names]
    nyq = raw.info["sfreq"] / 2
    raw.filter(1.0, min(100.0, nyq - 1), picks=["eeg", "eog", "ecg"], verbose=False)
    notch = [f for f in (params["line_freq"], 2 * params["line_freq"]) if f < nyq - 1]
    raw.notch_filter(notch, picks=["eeg", "eog", "ecg"], verbose=False)
    raw.set_eeg_reference("average", projection=False, verbose=False)
    return raw, original_names


def main():
    a = parse_args()
    mne.set_log_level("ERROR")
    import warnings
    warnings.filterwarnings("ignore", message=".*non-voltage units.*")
    log_path = os.path.join(a.ica, "ica_log.csv")
    desc = os.path.join(a.ica, "dataset_description.json")
    if not os.path.exists(log_path):
        sys.exit(f"{log_path} not found - run ica_clean.py first")
    log = pd.read_csv(log_path).set_index("subject_id")
    params = {"sfreq": 250.0, "line_freq": 60.0}
    if os.path.exists(desc):
        import json
        p = json.load(open(desc)).get("Parameters", {})
        params.update({k: p[k] for k in ("sfreq", "line_freq") if k in p})

    outs = {"artifact": a.out_artifact, "eyeheart": a.out_eyeheart}
    for root in outs.values():
        os.makedirs(root, exist_ok=True)
        shutil.copy(os.path.join(a.data, "participants.tsv"), root)

    vhdrs = sorted(os.path.join(r, f) for r, _, fs in os.walk(a.data) for f in fs
                   if f.lower().endswith(".vhdr")
                   and "derivatives" not in os.path.relpath(r, a.data).split(os.sep))
    if a.subjects:
        vhdrs = [v for v in vhdrs if find_subject_id(v) in set(a.subjects)]

    rows, failed = [], []
    for i, vhdr in enumerate(vhdrs, 1):
        sid = find_subject_id(vhdr)
        base = f"{sid}_task-Rest_desc-ica"
        ica_dir = os.path.join(a.ica, sid, "eeg")
        ica_file = os.path.join(ica_dir, f"{base}_ica.fif")
        comp_file = os.path.join(ica_dir, f"{base}_components.csv")
        print(f"[{i}/{len(vhdrs)}] {sid}", end="  ")
        if sid not in log.index or not os.path.exists(ica_file):
            print("SKIP: no ICA for this recording")
            continue
        done = [os.path.join(root, sid, "eeg", f"{sid}_task-Rest_desc-{k}_eeg.vhdr")
                for k, root in outs.items()]
        if all(map(os.path.exists, done)) and not a.overwrite:
            print("already done")
            continue
        try:
            t0 = time.time()
            bads = str(log.loc[sid, "bads"]).split() if pd.notna(log.loc[sid, "bads"]) else []
            raw, original_names = preprocess_like_ica_clean(vhdr, bads, params)
            ica = mne.preprocessing.read_ica(ica_file, verbose=False)
            ica.exclude = []   # the saved ICA remembers its exclusions; apply() would add them
            comp = pd.read_csv(comp_file)
            full = comp.loc[comp["excluded"], "component"].astype(int).tolist()
            eyeheart = comp.loc[comp["excluded"] & comp["reason"].fillna("").str.contains(
                "|".join(EYE_HEART)), "component"].astype(int).tolist()

            clean_full = ica.apply(raw.copy(), exclude=full, verbose=False)
            clean_eh = ica.apply(raw.copy(), exclude=eyeheart, verbose=False)

            # removed part = preprocessed - cleaned, EEG channels only
            art = raw.copy()
            eeg = mne.pick_types(raw.info, eeg=True, exclude=[])
            art._data[eeg] = raw._data[eeg] - clean_full._data[eeg]

            versions = {"artifact": art, "eyeheart": clean_eh}
            for key, inst in versions.items():
                if inst.info["bads"]:
                    inst.interpolate_bads(reset_bads=True, verbose=False)
                eeg_dir = os.path.join(outs[key], sid, "eeg")
                os.makedirs(eeg_dir, exist_ok=True)
                write_outputs(inst, eeg_dir, f"{sid}_task-Rest_desc-{key}", dict(original_names))

            v_pre = raw.get_data(picks="eeg", exclude="bads").var()
            rows.append({"subject_id": sid, "type": log.loc[sid, "type"],
                         "n_removed_full": len(full), "n_removed_eyeheart": len(eyeheart),
                         "pct_var_artifact": round(100 * art.get_data(picks="eeg").var()
                                                   / v_pre, 2)})
            print(f"full={len(full)} eye/heart={len(eyeheart)}  {time.time() - t0:.0f}s")
        except Exception as e:
            print("ERROR:", repr(e))
            failed.append((sid, repr(e)))

    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(a.out_artifact, "artifact_check_log.csv"),
                                  index=False)
    for sid, why in failed:
        print("FAILED:", sid, "-", why)
    print("\nNext:\n"
          f"  python src/extract_features_v2.py --data {a.out_artifact} --out results/ica_artifact"
          " --window 5 --max-windows 60\n"
          f"  python src/extract_features_v2.py --data {a.out_eyeheart} --out results/ica_eyeheart"
          " --window 5 --max-windows 60\n"
          "  python src/repeated_cv.py --inputs results/features_global_w5s_avgref.csv "
          "results/ica/features_global_w5s.csv results/ica_artifact/features_global_w5s.csv "
          "results/ica_eyeheart/features_global_w5s.csv --names baseline ica artifact eyeheart "
          "--models LogisticRegression RandomForest --permutations 0 --out results/repeated_cv_check")


if __name__ == "__main__":
    main()
