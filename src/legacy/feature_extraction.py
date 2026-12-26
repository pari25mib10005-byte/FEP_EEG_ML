import os
import re
import numpy as np
import pandas as pd
import mne
from scipy.signal import welch

# ============================================================
# FEP EEG - FEATURE EXTRACTION
# ALL AVAILABLE SUBJECTS
# ============================================================

print("=" * 70)
print("FEP EEG FEATURE EXTRACTION - ALL AVAILABLE SUBJECTS")
print("=" * 70)


# ------------------------------------------------------------
# 1. PATHS
# ------------------------------------------------------------

DATA_DIRECTORY = "data"
PARTICIPANTS_FILE = os.path.join(
    DATA_DIRECTORY,
    "participants.tsv"
)

RESULTS_DIRECTORY = "results"

OUTPUT_FILE = os.path.join(
    RESULTS_DIRECTORY,
    "eeg_features_all.csv"
)


# ------------------------------------------------------------
# 2. CHECK PARTICIPANTS FILE
# ------------------------------------------------------------

if not os.path.exists(PARTICIPANTS_FILE):
    raise FileNotFoundError(
        f"participants.tsv not found:\n{PARTICIPANTS_FILE}"
    )

print("\nLoading participants information...")

participants_df = pd.read_csv(
    PARTICIPANTS_FILE,
    sep="\t"
)

print(
    "Participants in participants.tsv:",
    len(participants_df)
)

print("\nParticipant columns:")
print(list(participants_df.columns))


# ------------------------------------------------------------
# 3. CHECK REQUIRED COLUMNS
# ------------------------------------------------------------

required_columns = [
    "participant_id",
    "type"
]

for column in required_columns:

    if column not in participants_df.columns:

        raise ValueError(
            f"Required column '{column}' "
            f"not found in participants.tsv"
        )


# Create a dictionary:
# participant_id -> type

participant_labels = dict(
    zip(
        participants_df["participant_id"].astype(str),
        participants_df["type"].astype(str)
    )
)


# ------------------------------------------------------------
# 4. FIND ALL EEG FILES
# ------------------------------------------------------------

print("\nSearching for EEG files...")

vhdr_files = []

for root, directories, files in os.walk(DATA_DIRECTORY):

    for filename in files:

        if filename.lower().endswith(".vhdr"):

            full_path = os.path.join(
                root,
                filename
            )

            vhdr_files.append(full_path)


vhdr_files = sorted(vhdr_files)


print(
    "EEG files found:",
    len(vhdr_files)
)

for file_path in vhdr_files:
    print("-", file_path)


if len(vhdr_files) == 0:

    raise FileNotFoundError(
        "No .vhdr EEG files were found inside the data directory."
    )


# ------------------------------------------------------------
# 5. FREQUENCY BANDS
# ------------------------------------------------------------

bands = {

    "delta": (1, 4),

    "theta": (4, 8),

    "alpha": (8, 13),

    "beta": (13, 30),

    "gamma": (30, 40)
}


# ------------------------------------------------------------
# 6. FEATURE EXTRACTION FUNCTION
# ------------------------------------------------------------

def extract_features(signal, sfreq):

    features = {}

    # --------------------------------------------------------
    # TIME DOMAIN FEATURES
    # --------------------------------------------------------

    features["mean"] = np.mean(signal)

    features["std"] = np.std(signal)

    features["variance"] = np.var(signal)

    features["rms"] = np.sqrt(
        np.mean(signal ** 2)
    )


    # --------------------------------------------------------
    # POWER SPECTRAL DENSITY
    # --------------------------------------------------------

    frequencies, psd = welch(
        signal,
        fs=sfreq,
        nperseg=min(1024, len(signal))
    )


    # --------------------------------------------------------
    # KEEP ONLY 1-40 Hz
    # --------------------------------------------------------

    frequency_mask = (
        (frequencies >= 1) &
        (frequencies <= 40)
    )

    frequencies = frequencies[
        frequency_mask
    ]

    psd = psd[
        frequency_mask
    ]


    # --------------------------------------------------------
    # BAND POWER
    # --------------------------------------------------------

    band_powers = {}

    for band_name, (low, high) in bands.items():

        band_mask = (
            (frequencies >= low) &
            (frequencies < high)
        )

        if np.any(band_mask):

            power = np.trapezoid(
                psd[band_mask],
                frequencies[band_mask]
            )

        else:

            power = 0.0


        band_powers[band_name] = power

        features[
            f"{band_name}_power"
        ] = power


    # --------------------------------------------------------
    # RELATIVE BAND POWER
    # --------------------------------------------------------

    total_power = sum(
        band_powers.values()
    )


    for band_name, power in band_powers.items():

        if total_power > 0:

            relative_power = (
                power / total_power
            )

        else:

            relative_power = 0.0


        features[
            f"{band_name}_relative"
        ] = relative_power


    return features


# ------------------------------------------------------------
# 7. PROCESS ALL EEG FILES
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STARTING FEATURE EXTRACTION")
print("=" * 70)

all_features = []

processed_subjects = []

failed_subjects = []


for file_number, vhdr_path in enumerate(vhdr_files, start=1):

    print("\n")
    print("-" * 70)

    print(
        f"FILE {file_number}/{len(vhdr_files)}"
    )

    print(
        "EEG:",
        vhdr_path
    )


    # --------------------------------------------------------
    # IDENTIFY SUBJECT
    # --------------------------------------------------------

    subject_id = None

    for path_part in os.path.normpath(
        vhdr_path
    ).split(os.sep):

        if path_part.startswith("sub-"):

            subject_id = path_part

            break


    # If subject ID was not found in folder name,
    # try to find it in the filename.

    if subject_id is None:

        match = re.search(
            r"(sub-[A-Za-z0-9]+)",
            os.path.basename(vhdr_path)
        )

        if match:

            subject_id = match.group(1)


    if subject_id is None:

        print(
            "WARNING: Could not identify subject."
        )

        failed_subjects.append(
            vhdr_path
        )

        continue


    # --------------------------------------------------------
    # GET LABEL
    # --------------------------------------------------------

    if subject_id not in participant_labels:

        print(
            f"WARNING: {subject_id} "
            "not found in participants.tsv"
        )

        failed_subjects.append(
            vhdr_path
        )

        continue


    participant_type = participant_labels[
        subject_id
    ]


    print(
        "Subject:",
        subject_id
    )

    print(
        "Type:",
        participant_type
    )


    try:

        # ----------------------------------------------------
        # LOAD EEG
        # ----------------------------------------------------

        print("Loading EEG...")

        raw = mne.io.read_raw_brainvision(
            vhdr_path,
            preload=True,
            verbose=False
        )

        print(
            "EEG loaded successfully."
        )


        # ----------------------------------------------------
        # EEG INFORMATION
        # ----------------------------------------------------

        data = raw.get_data()

        sampling_frequency = (
            raw.info["sfreq"]
        )

        n_channels = data.shape[0]

        n_samples = data.shape[1]


        print(
            "Channels:",
            n_channels
        )

        print(
            "Samples:",
            n_samples
        )

        print(
            "Sampling frequency:",
            sampling_frequency,
            "Hz"
        )


        # ----------------------------------------------------
        # FILTER EEG
        # ----------------------------------------------------

        print(
            "Filtering EEG from 1-40 Hz..."
        )

        filtered_data = mne.filter.filter_data(
            data,
            sfreq=sampling_frequency,
            l_freq=1.0,
            h_freq=40.0,
            verbose=False
        )

        print(
            "Filtering complete."
        )


        # ----------------------------------------------------
        # WINDOWING
        # ----------------------------------------------------

        window_size = 5000

        n_windows = (
            n_samples // window_size
        )


        print(
            "Window size:",
            window_size,
            "samples"
        )

        print(
            "Window duration:",
            round(
                window_size /
                sampling_frequency,
                2
            ),
            "seconds"
        )

        print(
            "Complete windows:",
            n_windows
        )


        # ----------------------------------------------------
        # EXTRACT FEATURES
        # ----------------------------------------------------

        print(
            "Extracting features..."
        )


        subject_feature_count = 0


        for window_index in range(
            n_windows
        ):

            start = (
                window_index *
                window_size
            )

            end = (
                start +
                window_size
            )


            window = filtered_data[
                :,
                start:end
            ]


            print(
                f"  Window "
                f"{window_index + 1}/"
                f"{n_windows}"
            )


            for channel_index in range(
                n_channels
            ):

                signal = (
                    window[channel_index]
                )


                features = extract_features(
                    signal,
                    sampling_frequency
                )


                # ------------------------------------------------
                # IDENTIFICATION INFORMATION
                # ------------------------------------------------

                features["subject_id"] = (
                    subject_id
                )

                features["type"] = (
                    participant_type
                )

                features["window"] = (
                    window_index + 1
                )

                features["channel"] = (
                    channel_index + 1
                )

                features["channel_name"] = (
                    raw.ch_names[channel_index]
                )


                all_features.append(
                    features
                )


                subject_feature_count += 1


        print(
            f"Rows generated for "
            f"{subject_id}: "
            f"{subject_feature_count}"
        )


        processed_subjects.append(
            subject_id
        )


    except Exception as error:

        print(
            f"ERROR processing "
            f"{subject_id}:"
        )

        print(error)

        failed_subjects.append(
            vhdr_path
        )


# ------------------------------------------------------------
# 8. CHECK EXTRACTION RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FEATURE EXTRACTION FINISHED")
print("=" * 70)


print(
    "Subjects successfully processed:",
    len(processed_subjects)
)

print(
    "Total feature rows:",
    len(all_features)
)


if len(all_features) == 0:

    raise RuntimeError(
        "No features were extracted."
    )


# ------------------------------------------------------------
# 9. CREATE DATAFRAME
# ------------------------------------------------------------

print(
    "\nCreating combined feature table..."
)


features_df = pd.DataFrame(
    all_features
)


# ------------------------------------------------------------
# 10. COLUMN ORDER
# ------------------------------------------------------------

identifier_columns = [

    "subject_id",

    "type",

    "window",

    "channel",

    "channel_name"
]


feature_columns = [

    column

    for column in features_df.columns

    if column not in identifier_columns
]


features_df = features_df[
    identifier_columns +
    feature_columns
]


# ------------------------------------------------------------
# 11. CREATE RESULTS DIRECTORY
# ------------------------------------------------------------

os.makedirs(
    RESULTS_DIRECTORY,
    exist_ok=True
)


# ------------------------------------------------------------
# 12. SAVE COMBINED FEATURES
# ------------------------------------------------------------

features_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ------------------------------------------------------------
# 13. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FEATURE EXTRACTION SUMMARY")
print("=" * 70)


print(
    "EEG files found:",
    len(vhdr_files)
)


print(
    "Subjects processed:",
    len(processed_subjects)
)


print(
    "Subjects failed:",
    len(failed_subjects)
)


print(
    "Total rows:",
    len(features_df)
)


print(
    "Features per row:",
    len(feature_columns)
)


print(
    "Total columns:",
    len(features_df.columns)
)


print("\nProcessed subjects:")

for subject in processed_subjects:

    print(
        "-",
        subject,
        "|",
        participant_labels[subject]
    )


if failed_subjects:

    print(
        "\nFailed files:"
    )

    for file_path in failed_subjects:

        print(
            "-",
            file_path
        )


print("\nClass distribution:")

print(
    features_df["type"].value_counts()
)


print("\nOutput file:")

print(
    OUTPUT_FILE
)


print("\nFirst 5 rows:")

print(
    features_df.head()
)


print("\n" + "=" * 70)
print("FEATURE EXTRACTION COMPLETE")
print("=" * 70)