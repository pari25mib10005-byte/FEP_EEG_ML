import os
import numpy as np
import mne

# ============================================================
# FEP EEG DATASET - LOCAL TEST
# ============================================================

print("=" * 60)
print("FEP EEG DATASET")
print("=" * 60)

# ------------------------------------------------------------
# 1. FILE PATH
# ------------------------------------------------------------

vhdr_path = os.path.join(
    "data",
    "on003944",
    "sub-1824",
    "eeg",
    "sub-1824_task-Rest_eeg.vhdr"
)

if not os.path.exists(vhdr_path):
    raise FileNotFoundError(
        f"\nBrainVision file not found:\n{vhdr_path}\n"
    )

print("\nLoading local EEG file...")
print("File:", vhdr_path)

# ------------------------------------------------------------
# 2. LOAD EEG DATA
# ------------------------------------------------------------

raw = mne.io.read_raw_brainvision(
    vhdr_path,
    preload=True,
    verbose=False
)

print("\nEEG loaded successfully!")

# ------------------------------------------------------------
# 3. BASIC INFORMATION
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("EEG INFORMATION")
print("=" * 60)

print("Number of channels:", len(raw.ch_names))
print("Sampling frequency:", raw.info["sfreq"], "Hz")
print("Number of samples:", raw.n_times)
print("Duration:", raw.n_times / raw.info["sfreq"], "seconds")

print("\nChannel names:")
print(raw.ch_names)

# ------------------------------------------------------------
# 4. GET EEG DATA
# ------------------------------------------------------------

data = raw.get_data()

print("\nRaw data shape:")
print(data.shape)

# Expected:
# (channels, samples)
# Example:
# (64, 300000)

# ------------------------------------------------------------
# 5. DISPLAY FIRST 10 SAMPLES
# ------------------------------------------------------------

print("\nFirst 10 samples of first channel:")
print(data[0, :10])

# ------------------------------------------------------------
# 6. CREATE WINDOWS
# ------------------------------------------------------------

window_size = 5000

print("\n" + "=" * 60)
print("CREATING EEG WINDOWS")
print("=" * 60)

print("Window size:", window_size, "samples")

windows = []

for start in range(0, data.shape[1] - window_size + 1, window_size):

    window = data[:, start:start + window_size]

    windows.append(window)

    print(
        "Window",
        len(windows),
        "shape:",
        window.shape
    )

# Convert list to NumPy array
windows = np.array(windows)

# ------------------------------------------------------------
# 7. WINDOWS INFORMATION
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("WINDOW INFORMATION")
print("=" * 60)

print("All windows shape:")
print(windows.shape)

print("Number of windows:", len(windows))

if len(windows) > 0:
    print("Each window shape:", windows[0].shape)

# Expected:
# (60, 64, 5000)

# ------------------------------------------------------------
# 8. FILTER EEG DATA
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("FILTERING EEG WINDOWS")
print("=" * 60)

filtered_windows = []

for i, window in enumerate(windows):

    print("Filtering window", i + 1, "...")

    # Make a copy so original window is not changed
    filtered_window = mne.filter.filter_data(
        window,
        sfreq=raw.info["sfreq"],
        l_freq=1.0,
        h_freq=40.0,
        verbose=False
    )

    filtered_windows.append(filtered_window)

# Convert to NumPy array
filtered_windows = np.array(filtered_windows)

# ------------------------------------------------------------
# 9. FILTERED WINDOWS INFORMATION
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("FILTERED WINDOWS")
print("=" * 60)

print("Filtered windows shape:")
print(filtered_windows.shape)

print("Number of filtered windows:", len(filtered_windows))

if len(filtered_windows) > 0:
    print(
        "Each filtered window shape:",
        filtered_windows[0].shape
    )

# ------------------------------------------------------------
# 10. CHECK FIRST FILTERED WINDOW
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("FIRST FILTERED WINDOW")
print("=" * 60)

if len(filtered_windows) > 0:

    print("First filtered window shape:")
    print(filtered_windows[0].shape)

    print("\nFirst 10 samples of first channel:")
    print(filtered_windows[0][0, :10])

# ------------------------------------------------------------
# 11. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)

print("Channels:", data.shape[0])
print("Total samples:", data.shape[1])
print("Sampling frequency:", raw.info["sfreq"], "Hz")
print("Window size:", window_size)
print("Number of windows:", len(windows))
print("Windows shape:", windows.shape)
print("Filtered windows shape:", filtered_windows.shape)

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)