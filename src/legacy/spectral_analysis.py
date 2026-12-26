import os
import numpy as np
import matplotlib.pyplot as plt
import mne

# ============================================================
# FEP EEG - SPECTRAL ANALYSIS
# ============================================================

print("=" * 60)
print("FEP EEG SPECTRAL ANALYSIS")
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
# 3. EEG INFORMATION
# ------------------------------------------------------------

data = raw.get_data()

sampling_frequency = raw.info["sfreq"]

print("\nEEG information:")
print("Channels:", data.shape[0])
print("Samples:", data.shape[1])
print("Sampling frequency:", sampling_frequency, "Hz")

# ------------------------------------------------------------
# 4. FIRST 5-SECOND WINDOW
# ------------------------------------------------------------

window_size = 5000

raw_window = data[:, :window_size]

print("\nRaw window shape:")
print(raw_window.shape)

# ------------------------------------------------------------
# 5. FILTER 1-40 Hz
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

print("\nSelected channel:")
print(channel_name)

# ------------------------------------------------------------
# 7. TIME AXIS
# ------------------------------------------------------------

time = np.arange(window_size) / sampling_frequency

# ------------------------------------------------------------
# 8. RAW VS FILTERED EEG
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
# 9. POWER SPECTRAL DENSITY
# ------------------------------------------------------------

print("\nCalculating Power Spectral Density...")

psd, frequencies = mne.time_frequency.psd_array_welch(
    filtered_channel,
    sfreq=sampling_frequency,
    fmin=1,
    fmax=40,
    n_fft=4096,
    verbose=False
)

print("PSD calculation complete.")

# ------------------------------------------------------------
# 10. PSD PLOT
# ------------------------------------------------------------

plt.figure(figsize=(14, 6))

plt.plot(
    frequencies,
    psd
)

plt.title(
    f"Power Spectral Density - Channel {channel_number + 1} ({channel_name})"
)

plt.xlabel("Frequency (Hz)")
plt.ylabel("Power Spectral Density")

plt.grid(True)

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 11. EEG FREQUENCY BANDS
# ------------------------------------------------------------

bands = {
    "Delta": (1, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30),
    "Gamma": (30, 40)
}

# ------------------------------------------------------------
# 12. CALCULATE BAND POWER
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("EEG FREQUENCY BAND POWER")
print("=" * 60)

band_powers = {}

for band_name, (low_frequency, high_frequency) in bands.items():

    frequency_mask = (
        (frequencies >= low_frequency) &
        (frequencies < high_frequency)
    )

    band_power = np.trapezoid(
        psd[frequency_mask],
        frequencies[frequency_mask]
    )

    band_powers[band_name] = band_power

    print(
        f"{band_name:8s}: "
        f"{band_power:.6e}"
    )

# ------------------------------------------------------------
# 13. RELATIVE BAND POWER
# ------------------------------------------------------------

total_power = sum(band_powers.values())

print("\n" + "=" * 60)
print("RELATIVE BAND POWER")
print("=" * 60)

for band_name, band_power in band_powers.items():

    relative_power = band_power / total_power

    print(
        f"{band_name:8s}: "
        f"{relative_power:.4f} "
        f"({relative_power * 100:.2f}%)"
    )

# ------------------------------------------------------------
# 14. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)

print("Channel:", channel_name)
print("Sampling frequency:", sampling_frequency, "Hz")
print("Window duration:", window_size / sampling_frequency, "seconds")
print("Window shape:", raw_window.shape)
print("Filter:", "1-40 Hz")
print("PSD range:", "1-40 Hz")

print("\nDONE")
print("=" * 60)

