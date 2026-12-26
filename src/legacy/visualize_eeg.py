import os
import numpy as np
import matplotlib.pyplot as plt
import mne

# ============================================================
# FEP EEG - VISUALIZE RAW VS FILTERED EEG
# ============================================================

print("=" * 60)
print("FEP EEG VISUALIZATION")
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
        f"EEG file not found:\n{vhdr_path}"
    )

# ------------------------------------------------------------
# 2. LOAD EEG
# ------------------------------------------------------------

print("\nLoading EEG...")

raw = mne.io.read_raw_brainvision(
    vhdr_path,
    preload=True,
    verbose=False
)

print("EEG loaded successfully.")

# ------------------------------------------------------------
# 3. GET RAW DATA
# ------------------------------------------------------------

data = raw.get_data()

sampling_frequency = raw.info["sfreq"]

print("\nEEG information:")
print("Channels:", data.shape[0])
print("Samples:", data.shape[1])
print("Sampling frequency:", sampling_frequency, "Hz")

# ------------------------------------------------------------
# 4. CREATE FIRST 5-SECOND WINDOW
# ------------------------------------------------------------

window_size = 5000

raw_window = data[:, :window_size]

print("\nRaw window shape:")
print(raw_window.shape)

# ------------------------------------------------------------
# 5. FILTER FIRST WINDOW
# ------------------------------------------------------------

print("\nFiltering 1-40 Hz...")

filtered_window = mne.filter.filter_data(
    raw_window,
    sfreq=sampling_frequency,
    l_freq=1.0,
    h_freq=40.0,
    verbose=False
)

print("Filtering complete.")

print("Filtered window shape:")
print(filtered_window.shape)

# ------------------------------------------------------------
# 6. SELECT CHANNEL
# ------------------------------------------------------------

channel_number = 0

channel_name = raw.ch_names[channel_number]

raw_channel = raw_window[channel_number]
filtered_channel = filtered_window[channel_number]

# ------------------------------------------------------------
# 7. TIME AXIS
# ------------------------------------------------------------

time = np.arange(window_size) / sampling_frequency

# ------------------------------------------------------------
# 8. RAW EEG PLOT
# ------------------------------------------------------------

plt.figure(figsize=(14, 5))

plt.plot(time, raw_channel)

plt.title(
    f"Raw EEG - Channel {channel_number + 1} ({channel_name})"
)

plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude (V)")

plt.grid(True)

plt.tight_layout()

plt.show()

# ------------------------------------------------------------
# 9. FILTERED EEG PLOT
# ------------------------------------------------------------

plt.figure(figsize=(14, 5))

plt.plot(time, filtered_channel)

plt.title(
    f"Filtered EEG (1-40 Hz) - Channel {channel_number + 1} ({channel_name})"
)

plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude (V)")

plt.grid(True)

plt.tight_layout()

plt.show()

# ------------------------------------------------------------
# 10. RAW VS FILTERED COMPARISON
# ------------------------------------------------------------

plt.figure(figsize=(14, 6))

plt.plot(
    time,
    raw_channel,
    label="Raw EEG"
)

plt.plot(
    time,
    filtered_channel,
    label="Filtered EEG (1-40 Hz)"
)

plt.title(
    f"Raw vs Filtered EEG - Channel {channel_number + 1} ({channel_name})"
)

plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude (V)")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()

# ------------------------------------------------------------
# 11. FINAL INFORMATION
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("VISUALIZATION COMPLETE")
print("=" * 60)

print("Channel:", channel_name)
print("Window duration:", window_size / sampling_frequency, "seconds")
print("Filter:", "1-40 Hz")

print("\nDONE")
print("=" * 60)