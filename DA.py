import mne
import numpy as np
from matplotlib import pyplot as plt
from scipy import signal

SEED = 42
np.random.seed(SEED)

fs = 500
window_times = 5  
bands = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13)}
perturbations = {
    'alpha': {'normal': 0.02, 'mild': 0.05, 'moderate': 0.10, 'moderate_major': 0.14, 'major': 0.16},
    'theta': {'normal': 0.01, 'mild': 0.03, 'moderate': 0.07, 'moderate_major': 0.09, 'major': 0.12},
    'delta': {'normal': 0.01, 'mild': 0.03, 'moderate': 0.07, 'moderate_major': 0.09, 'major': 0.12},
}


left_channels = [0, 3, 5, 6, 7, 8, 14, 15, 16, 17, 23, 24, 25, 26, 32, 33, 34, 35, 41, 42, 43, 44, 50, 51, 52, 57, 1, 9,
                 18]
right_channels = [2, 4, 13, 12, 11, 10, 22, 21, 20, 19, 31, 30, 29, 28, 40, 39, 38, 37, 49, 48, 47, 46, 56, 55, 54, 59,
                  36, 45, 53, 58]


left_indices_alpha = [0, 3, 5, 6, 7, 8]
right_indices_alpha = [2, 4, 13, 12, 11, 10]


left_indices_FC = [0, 7, 25, 27]  # Fp1, F3, C3,Cz
right_indices_FC = [2, 11, 29]  # Fp2, F4, C4



def get_depression_level(score, scale="PHQ9"):
    if scale.upper() == "PHQ9":
        return ('major' if score >= 20 else 'moderate_major' if score >= 15 else
        'moderate' if score >= 10 else 'mild' if score >= 5 else 'normal')
    elif scale.upper() == "BDI":
        return ('major' if score >= 29 else 'moderate' if score >= 20 else
        'mild' if score >= 14 else 'normal')


level_scale = {
    'normal': 0.02,
    'mild': 0.05,
    'moderate': 0.10,
    'moderate_major': 0.12,
    'major': 0.15
}


def adjust_intensity(level, label):
    return level_scale[level] * (0.5 if label == 1 else 1.0)


def bandpass_filter_mne(data, low_freq, high_freq, sampling_rate):


    if data.ndim == 1:
        data = data[np.newaxis, :]
    ch_names = [f'ch{i}' for i in range(data.shape[0])]
    ch_types = ['eeg'] * data.shape[0] 
    info = mne.create_info(ch_names=ch_names, sfreq=sampling_rate, ch_types=ch_types)
    raw = mne.io.RawArray(data, info)
    raw.filter(low_freq, high_freq, fir_design='firwin', verbose=False)
    return raw.get_data()


def compute_baseline_stats(X, n_resamples=100):
   
    faa_vals, plv_diffs, topo_corrs, band_power_diffs = [], [], [], []

    for eeg in X:
        C, T = eeg.shape
        for _ in range(n_resamples):

            idx1 = np.random.randint(0, T, T) 
            idx2 = np.random.randint(0, T, T)
            eeg1 = eeg[:, idx1]
            eeg2 = eeg[:, idx2]


            faa1, faa2 = compute_faa(eeg1), compute_faa(eeg2)
            if faa1 and faa2:
                faa_vals.append(abs((faa2 - faa1) / (faa1 + 1e-8)))


            plv1, plv2 = compute_plv(eeg1), compute_plv(eeg2)
            plv_diffs.append(np.mean(np.abs(plv2 - plv1)))


            r = np.corrcoef(eeg1.flatten(), eeg2.flatten())[0, 1]
            topo_corrs.append(r)

            f, Pxx1 = signal.welch(eeg1.mean(axis=0), fs=fs, nperseg=fs * 2)
            f, Pxx2 = signal.welch(eeg2.mean(axis=0), fs=fs, nperseg=fs * 2)
            band_diff = {}
            for band, (fmin, fmax) in bands.items():
                idx = (f >= fmin) & (f <= fmax)
                p1 = np.trapz(Pxx1[idx], f[idx])
                p2 = np.trapz(Pxx2[idx], f[idx])
                band_diff[band] = abs(p2 - p1) / (p1 + 1e-8)
            band_power_diffs.append(band_diff)


    baseline_stats = {
       
        "FAA": {"mean": np.mean(faa_vals), "sd": np.std(faa_vals), "p90": np.percentile(faa_vals, 90)},
        "PLV": {"mean": np.mean(plv_diffs), "sd": np.std(plv_diffs), "p90": np.percentile(plv_diffs, 90)},
      
        "Topo": {"mean": np.mean(topo_corrs), "p10": np.percentile(topo_corrs, 10)},
        "Power": {}
    }
    for band in bands:
        vals = [d[band] for d in band_power_diffs]
        baseline_stats["Power"][band] = {
            "mean": np.mean(vals), "sd": np.std(vals), "p90": np.percentile(vals, 90)
        }

    return baseline_stats


def compute_faa(eeg, band='alpha', sampling_rate=500):
    

    fmin, fmax = bands[band]
    faa_values = []
    n_pairs = min(len(left_indices_alpha), len(right_indices_alpha))
    for i in range(n_pairs):
        idx_L = left_indices_alpha[i]
        idx_R = right_indices_alpha[i]

        eeg_L = eeg[idx_L]
        eeg_R = eeg[idx_R]


        filtered_L = bandpass_filter_mne(eeg_L, fmin, fmax, sampling_rate)[0]
        filtered_R = bandpass_filter_mne(eeg_R, fmin, fmax, sampling_rate)[0]


        power_L = np.mean(filtered_L ** 2)
        power_R = np.mean(filtered_R ** 2)


        faa = np.log(power_R + 1e-10) - np.log(power_L + 1e-10)
        faa_values.append(faa)
    if faa_values:
        return np.mean(faa_values)
    else:
        return None  


def compute_plv(eeg):

    analytic = signal.hilbert(eeg, axis=1)
    phase = np.angle(analytic)
    ch = phase.shape[0]
    plv = np.zeros((ch, ch))
    for i in range(ch):
        for j in range(ch):
            plv[i, j] = np.abs(np.mean(np.exp(1j * (phase[i] - phase[j]))))
    return plv


def check_label_consistency_time_domain(eeg_orig, eeg_aug, baseline_stats):


    faa_o, faa_a = compute_faa(eeg_orig), compute_faa(eeg_aug)
    faa_diff = abs((faa_a - faa_o) / (faa_o + 1e-8))
    if np.sign(faa_o) != np.sign(faa_a):  
        return False
    if faa_diff > baseline_stats["FAA"]["p90"]:
        return False

    # PLV
    plv_o, plv_a = compute_plv(eeg_orig), compute_plv(eeg_aug)
    plv_diff = np.mean(np.abs(plv_a - plv_o))
    if plv_diff > baseline_stats["PLV"]["p90"]:
        return False

    # Topography
    r = np.corrcoef(eeg_orig.flatten(), eeg_aug.flatten())[0, 1]
    if r < baseline_stats["Topo"]["p10"]:
        return False

    # Band Power
    f, Pxx_o = signal.welch(eeg_orig.mean(axis=0), fs=fs, nperseg=fs * 2)
    f, Pxx_a = signal.welch(eeg_aug.mean(axis=0), fs=fs, nperseg=fs * 2)
    for band, (fmin, fmax) in bands.items():
        idx = (f >= fmin) & (f <= fmax)
        p_o, p_a = np.trapz(Pxx_o[idx], f[idx]), np.trapz(Pxx_a[idx], f[idx])
        diff = abs(p_a - p_o) / (p_o + 1e-8)
        if diff > baseline_stats["Power"][band]["p90"]:
            return False

    return True


def fahp_time_domain(eeg, level, scale, sampling_rate):

    eeg_aug = eeg.copy()

    fmin, fmax = bands['alpha']
    alpha_band = bandpass_filter_mne(eeg, fmin, fmax, sampling_rate)
    base_alpha = perturbations['alpha'][level]

    for lch, rch in zip(left_indices_alpha, right_indices_alpha):
        perturb = np.random.uniform(0, base_alpha) * scale
        eeg_aug[lch] += alpha_band[lch] * perturb
        eeg_aug[rch] -= alpha_band[rch] * perturb  

    for band_name in ['delta', 'theta']:
        fmin, fmax = bands[band_name]
        band_signal = bandpass_filter_mne(eeg, fmin, fmax, sampling_rate)
        base = perturbations[band_name][level]
        for ch in left_indices_FC + right_indices_FC:  
            perturb = np.random.uniform(-base, base) * scale
            eeg_aug[ch] += band_signal[ch] * perturb

    all_channels = set(left_channels + right_channels)
    key_channels = set(left_indices_alpha + right_indices_alpha + left_indices_FC + right_indices_FC)
    other_channels = list(all_channels - key_channels)

    for band, (fmin, fmax) in bands.items():
        base = perturbations[band][level]

        band_signal = bandpass_filter_mne(eeg, fmin, fmax, sampling_rate)

        for ch in other_channels:
            eeg_aug[ch] += band_signal[ch] * np.random.uniform(-base * 0.3, base * 0.3) * scale
    return eeg_aug


def augment_dataset_windowed(X, scores, labels, baseline_stats, mode="dataset1", max_attempts=5, sampling_rate=500):

    X_aug, y_aug, idx_orig = [], [], []
    for i, eeg in enumerate(X):
        score = scores[i]
        level = get_depression_level(score, scale="PHQ9" if mode == "dataset1" else "BDI")
        label = labels[i]
        scale_factor = adjust_intensity(level, label)

        C, T = eeg.shape
        window_size = window_times * fs  
        n_windows = T // window_size
        eeg_recon = []
        aug_num = 0
        org_num = 0
        for w in range(n_windows + 1):  
            start = w * window_size
            end = start + window_size
            if start >= T:
                break
            if end > T:
                end = T  
            eeg_win = eeg[:, start:end]

            success = False
            attempts = 0
            window_scale = scale_factor  
            while not success and attempts < max_attempts:
                eeg_aug_win = fahp_time_domain(eeg_win, level, window_scale, sampling_rate)
                if check_label_consistency_time_domain(eeg_win, eeg_aug_win, baseline_stats):
                    success = True
                    eeg_recon.append(eeg_aug_win)
                    aug_num += 1
                else:
                    attempts += 1
                    window_scale *= 0.1  
            if not success:
                eeg_recon.append(eeg_win)  
                org_num += 1
        print(f"\033[91m{label}: {aug_num} augmented, {org_num} original\033[0m")
        eeg_recon = np.concatenate(eeg_recon, axis=1)
        X_aug.append(eeg_recon)
        y_aug.append(label)
        idx_orig.append(i)

    return np.array(X_aug), np.array(y_aug), idx_orig



def load_eeg_from_fif(fif_path, picks=None, crop=None):
    raw = mne.io.read_raw_fif(fif_path, preload=True)
    if picks:
        raw.pick_channels(picks)
    if crop:
        raw.crop(tmin=crop[0], tmax=crop[1])
    data = raw.get_data()  # shape = (n_channels, n_times)
    return data


def plot_eeg_comparison_with_band_energy(eeg_orig, eeg_aug, ch_idx=0, duration=3):

    t = np.arange(eeg_orig.shape[1]) / fs
    n_samples = min(fs * duration, eeg_orig.shape[1])

    fig, axes = plt.subplots(3, 1, figsize=(12, 12))

-
    axes[0].plot(t[:n_samples], eeg_orig[ch_idx, :n_samples], label='Original', alpha=0.8)
    axes[0].plot(t[:n_samples], eeg_aug[ch_idx, :n_samples], label='Augmented', alpha=0.8)
    axes[0].set_xlabel('Time (s)')
    axes[0].set_ylabel('Amplitude')
    axes[0].set_title(f'EEG Channel {ch_idx} - Time Domain')
    axes[0].legend()


    f_orig, Pxx_orig = signal.welch(eeg_orig[ch_idx], fs=fs, nperseg=fs * 2)
    f_aug, Pxx_aug = signal.welch(eeg_aug[ch_idx], fs=fs, nperseg=fs * 2)

    axes[1].semilogy(f_orig, Pxx_orig, label='Original PSD')
    axes[1].semilogy(f_aug, Pxx_aug, label='Augmented PSD')
    axes[1].set_xlabel('Frequency (Hz)')
    axes[1].set_ylabel('Power Spectral Density')
    axes[1].set_title(f'EEG Channel {ch_idx} - Frequency Domain')

    for band, (fmin, fmax) in bands.items():
        axes[1].axvspan(fmin, fmax, color='gray', alpha=0.2)
        axes[1].text((fmin + fmax) / 2, max(Pxx_orig) * 0.5, band, ha='center', va='center', fontsize=9, color='black')

    axes[1].legend()


    band_energies_orig = []
    band_energies_aug = []
    for band, (fmin, fmax) in bands.items():
        idx_band_orig = (f_orig >= fmin) & (f_orig <= fmax)
        idx_band_aug = (f_aug >= fmin) & (f_aug <= fmax)
        band_energies_orig.append(np.trapz(Pxx_orig[idx_band_orig], f_orig[idx_band_orig]))
        band_energies_aug.append(np.trapz(Pxx_aug[idx_band_aug], f_aug[idx_band_aug]))

    x = np.arange(len(bands))
    width = 0.35
    axes[2].bar(x - width / 2, band_energies_orig, width, label='Original')
    axes[2].bar(x + width / 2, band_energies_aug, width, label='Augmented')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(list(bands.keys()))
    axes[2].set_ylabel('Band Energy')
    axes[2].set_title(f'EEG Channel {ch_idx} - Band Energy Difference')
    axes[2].legend()

    plt.tight_layout()
    plt.show()


