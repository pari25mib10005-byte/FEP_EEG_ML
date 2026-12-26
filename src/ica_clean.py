"""
FEP EEG - ICA ARTIFACT CLEANING  (step 1 of the post-review upgrade)

For every BrainVision recording in a BIDS folder (OpenNeuro ds003944):

  1. load + rename channels / set types from *_channels.tsv
     (re-uses load_channel_types() from extract_features_v2.py, so both
      scripts see the channels the same way)
  2. resample to --sfreq (default 250 Hz; also fixes sub-2140A @ 3000 Hz)
  3. detect bad EEG channels (flat or extremely noisy, robust z-score)
  4. ICLabel-compatible preprocessing: 1-100 Hz band-pass, 60 Hz notch
     (+120 Hz if below Nyquist), common average reference
  5. extended-infomax ICA, fitted on data with gross artifacts (> --fit-ptp uV)
     masked out
  6. component classification with mne-icalabel (ICLabel), cross-checked with
     the recorded VEOG and ECG channels (find_bads_eog / find_bads_ecg)
  7. remove artifact components, interpolate the bad channels
  8. write a BIDS-like derivative that extract_features_v2.py reads unchanged:
        <out>/participants.tsv
        <out>/sub-XXXX/eeg/sub-XXXX_task-Rest_desc-ica_eeg.vhdr/.eeg/.vmrk
        <out>/sub-XXXX/eeg/sub-XXXX_task-Rest_desc-ica_channels.tsv
        <out>/sub-XXXX/eeg/sub-XXXX_task-Rest_desc-ica_ica.fif  (ICA object)
        <out>/sub-XXXX/eeg/sub-XXXX_task-Rest_desc-ica_components.csv
     plus a one-row-per-recording QC table <out>/ica_log.csv

Exclusion rule (all decisions are written to *_components.csv):
  * ICLabel says eye blink / heart beat / muscle / line noise / channel noise
    with probability >= --threshold                              -> remove
  * component correlates with VEOG (find_bads_eog) or ECG (find_bads_ecg)
    and ICLabel's top label is NOT brain                          -> remove
    (conservative: a reference-channel match alone never removes a brain IC)

Requirements (inside the project .venv):
    pip install mne-icalabel pybv
(torch is already installed, mne-icalabel uses it to run ICLabel)

Usage (from the project root, FEP_EEG_ML):
    python src/ica_clean.py --data data/ds003944 --out data/derivatives/ica
    python src/ica_clean.py --data data/ds003944 --out data/derivatives/ica --subjects sub-1448 sub-1824 --plots
Then extract features from the cleaned data exactly as before:
    python src/extract_features_v2.py --data data/derivatives/ica --out results/ica --window 5 --max-windows 60
"""

import argparse
import json
import os
import shutil
import sys
import time
import warnings

import mne
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_features_v2 import find_subject_id, load_channel_types  # noqa: E402

try:
    from mne_icalabel import label_components
except ImportError:
    sys.exit("mne-icalabel is not installed:  pip install mne-icalabel")

ARTIFACT_LABELS = ("eye blink", "heart beat", "muscle artifact", "line noise", "channel noise")
TYPE_MAP = {"EEG": "eeg", "EOG": "eog", "ECG": "ecg", "EMG": "emg", "MISC": "misc"}
FIT_ANNOT = "BAD_ica_fit"


def parse_args():
    p = argparse.ArgumentParser(description="ICA + ICLabel cleaning for ds003944")
    p.add_argument("--data", default="data/ds003944", help="raw BIDS root")
    p.add_argument("--out", default="data/derivatives/ica", help="output derivative root")
    p.add_argument("--subjects", nargs="*", default=None, help="only these IDs (e.g. sub-1448)")
    p.add_argument("--sfreq", type=float, default=250.0, help="resample to this rate (Hz)")
    p.add_argument("--line-freq", type=float, default=60.0, help="mains frequency (USA = 60)")
    p.add_argument("--n-components", type=int, default=30,
                   help="ICA components (capped at data rank)")
    p.add_argument("--threshold", type=float, default=0.80,
                   help="ICLabel probability needed to call a component artifact / brain")
    p.add_argument("--fit-ptp", type=float, default=500.0,
                   help="1-s segments with EEG peak-to-peak above this (uV) are ignored "
                        "when FITTING ICA (they are still cleaned)")
    p.add_argument("--bad-z", type=float, default=5.0,
                   help="robust z-score of log channel SD above which a channel is 'noisy'")
    p.add_argument("--max-bad-frac", type=float, default=0.15,
                   help="never mark more than this fraction of EEG channels bad")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-jobs", type=int, default=1, help="threads for filtering")
    p.add_argument("--plots", action="store_true",
                   help="save topomaps of the removed components (slower)")
    p.add_argument("--overwrite", action="store_true", help="redo recordings already cleaned")
    return p.parse_args()


# --------------------------------------------------------------------------- helpers
def standard_montage():
    """MNE 1.13 renamed standard_1005 -> colin27_1005; support both."""
    for name in ("colin27_1005", "standard_1005"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                return mne.channels.make_standard_montage(name)
        except ValueError:
            continue
    raise RuntimeError("no 10-05 montage available in this MNE version")


def load_recording(vhdr):
    raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose=False)
    ch_types = load_channel_types(vhdr, raw)          # also renames EEG001.. -> FP1..
    raw.set_channel_types({n: TYPE_MAP.get(t, "misc") for n, t in ch_types.items()},
                          on_unit_change="ignore", verbose=False)
    montage = standard_montage()
    lower = {c.lower(): c for c in montage.ch_names}
    # match case-insensitively (dataset uses FP1, montage uses Fp1)
    rename = {n: lower[n.lower()] for n in raw.ch_names
              if n not in montage.ch_names and n.lower() in lower}
    raw.rename_channels(rename)
    raw.set_montage(montage, on_missing="ignore", verbose=False)
    missing = [n for n in raw.copy().pick("eeg").ch_names if n not in montage.ch_names]
    if missing:
        print(f"  WARNING: no position for {missing}; marking them bad")
        raw.info["bads"] = sorted(set(raw.info["bads"]) | set(missing))
    return raw, {v: k for k, v in rename.items()}      # map back to original names


def find_bad_channels(raw, z_thresh, max_frac):
    """Flat or extremely noisy EEG channels from the robust z-score of log(SD), 1-40 Hz."""
    tmp = raw.copy().pick("eeg", exclude="bads").filter(1.0, 40.0, verbose=False)
    sd = tmp.get_data().std(axis=1)
    names = np.array(tmp.ch_names)
    flat = names[sd < 0.1 * np.median(sd)].tolist()
    log_sd = np.log(np.maximum(sd, 1e-15))
    mad = np.median(np.abs(log_sd - np.median(log_sd))) * 1.4826 or 1e-9
    z = (log_sd - np.median(log_sd)) / mad
    noisy = names[z > z_thresh].tolist()
    order = [n for n in names[np.argsort(-np.abs(z))] if n in set(flat) | set(noisy)]
    cap = int(max_frac * len(names))
    if len(order) > cap:
        print(f"  WARNING: {len(order)} bad candidates, keeping the worst {cap}")
        order = order[:cap]
    return (sorted(str(b) for b in set(raw.info["bads"]) | set(order)),
            [str(f) for f in flat], [str(n) for n in noisy])


def annotate_gross_artifacts(raw, ptp_uv):
    """Mark 1-s segments whose EEG peak-to-peak exceeds ptp_uv (for the ICA fit only)."""
    data = raw.get_data(picks="eeg", exclude="bads")
    sf = raw.info["sfreq"]
    step = int(sf)
    onsets = [i / sf for i in range(0, data.shape[1] - step + 1, step)
              if np.ptp(data[:, i:i + step], axis=1).max() * 1e6 > ptp_uv]
    if onsets:
        raw.set_annotations(raw.annotations + mne.Annotations(
            onsets, [1.0] * len(onsets), [FIT_ANNOT] * len(onsets),
            orig_time=raw.annotations.orig_time))
    return 100.0 * len(onsets) * step / data.shape[1]


def write_outputs(clean, eeg_dir, base, original_names):
    """BrainVision + channels.tsv in the layout extract_features_v2.py expects."""
    keep = [a for a in clean.annotations if not a["description"].startswith("BAD_ica")]
    clean.set_annotations(mne.Annotations([a["onset"] for a in keep],
                                          [a["duration"] for a in keep],
                                          [a["description"] for a in keep],
                                          orig_time=clean.annotations.orig_time))
    clean.rename_channels(original_names)               # Fp1 -> FP1 (original labels)
    vhdr = os.path.join(eeg_dir, f"{base}_eeg.vhdr")
    mne.export.export_raw(vhdr, clean, fmt="brainvision", overwrite=True, verbose=False)
    inv = {v: k for k, v in TYPE_MAP.items()}
    types = clean.get_channel_types()
    pd.DataFrame({"name": clean.ch_names,
                  "type": [inv.get(t, "MISC") for t in types],
                  "units": ["microV" if t == "eeg" else "n/a" for t in types],
                  "status": ["good"] * len(clean.ch_names)}
                 ).to_csv(os.path.join(eeg_dir, f"{base}_channels.tsv"), sep="\t", index=False)
    return vhdr


# --------------------------------------------------------------------------- one recording
def clean_recording(vhdr, sid, a, out_root):
    t0 = time.time()
    raw, original_names = load_recording(vhdr)
    sfreq_orig = raw.info["sfreq"]
    if abs(sfreq_orig - a.sfreq) > 1e-3:
        raw.resample(a.sfreq, n_jobs=a.n_jobs, verbose=False)

    bads, flat, noisy = find_bad_channels(raw, a.bad_z, a.max_bad_frac)
    raw.info["bads"] = bads
    print(f"  sfreq {sfreq_orig:g} -> {raw.info['sfreq']:g} Hz | bad EEG: {bads or 'none'}")

    # ICLabel was trained on 1-100 Hz, average-referenced data -> match that
    nyq = raw.info["sfreq"] / 2
    raw.filter(1.0, min(100.0, nyq - 1), picks=["eeg", "eog", "ecg"],
               n_jobs=a.n_jobs, verbose=False)
    notch = [f for f in (a.line_freq, 2 * a.line_freq) if f < nyq - 1]
    raw.notch_filter(notch, picks=["eeg", "eog", "ecg"], n_jobs=a.n_jobs, verbose=False)
    raw.set_eeg_reference("average", projection=False, verbose=False)

    pct_masked = annotate_gross_artifacts(raw, a.fit_ptp)
    n_good = len(mne.pick_types(raw.info, eeg=True, exclude="bads"))
    n_comp = min(a.n_components, n_good - 1)              # average ref removes one rank
    ica = mne.preprocessing.ICA(n_components=n_comp, method="infomax",
                                fit_params=dict(extended=True),
                                random_state=a.seed, max_iter="auto")
    ica.fit(raw, picks="eeg", reject_by_annotation=True, verbose=False)

    # --- ICLabel
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ic = label_components(raw, ica, method="iclabel")
    labels, probs = ic["labels"], ic["y_pred_proba"]

    # --- physiological reference channels
    eog_idx, eog_scores, ecg_idx, ecg_scores = [], None, [], None
    if "VEOG" in raw.ch_names:
        eog_idx, eog_scores = ica.find_bads_eog(raw, ch_name="VEOG", threshold=3.0,
                                                measure="zscore", verbose=False)
    if "ECG" in raw.ch_names:
        try:
            ecg_idx, ecg_scores = ica.find_bads_ecg(raw, ch_name="ECG", method="ctps",
                                                    threshold="auto", verbose=False)
        except Exception as e:                            # e.g. no R-peaks found
            print("  ECG check skipped:", e)

    rows, exclude = [], []
    for k in range(n_comp):
        is_brain = labels[k] == "brain"
        reasons = []
        if labels[k] in ARTIFACT_LABELS and probs[k] >= a.threshold:
            reasons.append(f"iclabel:{labels[k]}")
        if k in eog_idx and not is_brain:
            reasons.append("veog_corr")
        if k in ecg_idx and not is_brain:
            reasons.append("ecg_ctps")
        if reasons:
            exclude.append(k)
        rows.append({"component": k, "iclabel": labels[k], "prob": round(float(probs[k]), 3),
                     "veog_score": None if eog_scores is None else round(float(eog_scores[k]), 3),
                     "ecg_score": None if ecg_scores is None else round(float(ecg_scores[k]), 3),
                     "excluded": bool(reasons), "reason": ";".join(reasons)})
    ica.exclude = exclude

    # --- apply, measure how much signal was removed, interpolate bads
    before = raw.get_data(picks="eeg", exclude="bads")
    clean = ica.apply(raw.copy(), verbose=False)
    after = clean.get_data(picks="eeg", exclude="bads")
    var_removed = 100.0 * (1 - after.var() / before.var())
    if clean.info["bads"]:
        clean.interpolate_bads(reset_bads=True, verbose=False)

    # --- write
    base = f"{sid}_task-Rest_desc-ica"
    eeg_dir = os.path.join(out_root, sid, "eeg")
    os.makedirs(eeg_dir, exist_ok=True)
    ica.save(os.path.join(eeg_dir, f"{base}_ica.fif"), overwrite=True, verbose=False)
    comp = pd.DataFrame(rows)
    comp.to_csv(os.path.join(eeg_dir, f"{base}_components.csv"), index=False)
    if a.plots and exclude:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figs = ica.plot_components(picks=exclude, show=False)
        for j, fig in enumerate(figs if isinstance(figs, list) else [figs]):
            fig.savefig(os.path.join(eeg_dir, f"{base}_removed_{j}.png"), dpi=110)
            plt.close(fig)
    write_outputs(clean, eeg_dir, base, original_names)

    counts = comp.loc[comp["excluded"], "iclabel"].value_counts().to_dict()
    secs = time.time() - t0
    print(f"  ICA {n_comp} comps, removed {len(exclude)} {exclude} "
          f"({var_removed:.1f}% EEG variance) | fit-masked {pct_masked:.1f}% | {secs:.0f}s")
    return {"subject_id": sid, "sfreq_orig": sfreq_orig, "n_bad": len(bads),
            "bads": " ".join(bads), "flat": " ".join(flat), "noisy": " ".join(noisy),
            "pct_time_masked_for_fit": round(pct_masked, 2), "n_components": n_comp,
            "n_removed": len(exclude), "removed": " ".join(map(str, exclude)),
            **{f"n_{lab.replace(' ', '_')}": counts.get(lab, 0) for lab in
               ("eye blink", "heart beat", "muscle artifact", "line noise",
                "channel noise", "other", "brain")},
            "n_veog_matched": len(eog_idx), "n_ecg_matched": len(ecg_idx),
            "pct_var_removed": round(var_removed, 2), "seconds": round(secs, 1)}


# --------------------------------------------------------------------------- main
def main():
    a = parse_args()
    mne.set_log_level("ERROR")
    warnings.filterwarnings("ignore", message=".*non-voltage units.*")  # pybv: ECG/MISC
    os.makedirs(a.out, exist_ok=True)

    part = os.path.join(a.data, "participants.tsv")
    if not os.path.exists(part):
        sys.exit(f"participants.tsv not found at {part}")
    shutil.copy(part, os.path.join(a.out, "participants.tsv"))
    with open(os.path.join(a.out, "dataset_description.json"), "w") as f:
        json.dump({"Name": "ds003944 ICA-cleaned", "BIDSVersion": "1.8.0",
                   "DatasetType": "derivative",
                   "GeneratedBy": [{"Name": "ica_clean.py", "Description":
                                    "1-100 Hz, notch, avg ref, extended infomax, ICLabel"}],
                   "Parameters": vars(a)}, f, indent=2)
    labels = dict(pd.read_csv(part, sep="\t")[["participant_id", "type"]].astype(str).values)

    vhdrs = sorted(os.path.join(r, fn) for r, _, files in os.walk(a.data)
                   for fn in files if fn.lower().endswith(".vhdr")
                   and "derivatives" not in os.path.relpath(r, a.data).split(os.sep))
    if a.subjects:
        vhdrs = [v for v in vhdrs if find_subject_id(v) in set(a.subjects)]
    print(f"recordings to clean: {len(vhdrs)}  ->  {a.out}")

    log_path = os.path.join(a.out, "ica_log.csv")
    log = pd.read_csv(log_path) if os.path.exists(log_path) else pd.DataFrame()
    failed = []
    for i, vhdr in enumerate(vhdrs, 1):
        sid = find_subject_id(vhdr)
        print(f"\n[{i}/{len(vhdrs)}] {sid}")
        if sid not in labels:
            print("  SKIP: not in participants.tsv")
            continue
        done = os.path.join(a.out, sid, "eeg", f"{sid}_task-Rest_desc-ica_eeg.vhdr")
        if os.path.exists(done) and not a.overwrite:
            print("  already cleaned (use --overwrite to redo)")
            continue
        try:
            row = clean_recording(vhdr, sid, a, a.out)
            row["type"] = labels[sid]
            if len(log) and "subject_id" in log:
                log = log[log["subject_id"] != sid]
            log = pd.concat([log, pd.DataFrame([row])], ignore_index=True)
            log.sort_values("subject_id").to_csv(log_path, index=False)   # save as we go
        except Exception as e:
            print("  ERROR:", repr(e))
            failed.append((sid, repr(e)))

    print("\n" + "=" * 70)
    if len(log):
        cols = ["n_bad", "n_components", "n_removed", "n_eye_blink", "n_heart_beat",
                "n_muscle_artifact", "pct_var_removed", "pct_time_masked_for_fit"]
        print("summary by group (mean):")
        print(log.groupby("type")[cols].mean().round(2).to_string())
    for sid, why in failed:
        print("FAILED:", sid, "-", why)
    print("log:", log_path)


if __name__ == "__main__":
    main()
