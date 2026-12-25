import mne
import numpy as np
from matplotlib import pyplot as plt
from scipy import signal

# ===================== 参数与配置 =====================
# 固定随机种子以保证可重复性
SEED = 42
np.random.seed(SEED)

fs = 500
window_times = 5  # 每个窗口时间步数
bands = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13)}
perturbations = {
    'alpha': {'normal': 0.02, 'mild': 0.05, 'moderate': 0.10, 'moderate_major': 0.14, 'major': 0.16},
    'theta': {'normal': 0.01, 'mild': 0.03, 'moderate': 0.07, 'moderate_major': 0.09, 'major': 0.12},
    'delta': {'normal': 0.01, 'mild': 0.03, 'moderate': 0.07, 'moderate_major': 0.09, 'major': 0.12},
}

# -----------------pred_ct数据左右半球数据划分---------------------------
left_channels = [0, 3, 5, 6, 7, 8, 14, 15, 16, 17, 23, 24, 25, 26, 32, 33, 34, 35, 41, 42, 43, 44, 50, 51, 52, 57, 1, 9,
                 18]
right_channels = [2, 4, 13, 12, 11, 10, 22, 21, 20, 19, 31, 30, 29, 28, 40, 39, 38, 37, 49, 48, 47, 46, 56, 55, 54, 59,
                  36, 45, 53, 58]

# 定义常见前额通道对
left_indices_alpha = [0, 3, 5, 6, 7, 8]
right_indices_alpha = [2, 4, 13, 12, 11, 10]

# 定义常见的额叶 + 中央区关键通道
left_indices_FC = [0, 7, 25, 27]  # Fp1, F3, C3,Cz
right_indices_FC = [2, 11, 29]  # Fp2, F4, C4


# ===================== 临床等级划分 =====================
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


# ===================== 增强核心模块 =====================
def bandpass_filter_mne(data, low_freq, high_freq, sampling_rate):
    """
    支持单通道或多通道的 MNE FIR 带通滤波
    data: (n_channels, n_times) 或 (n_times,) 单通道
    """
    # 如果是一维，转成二维
    if data.ndim == 1:
        data = data[np.newaxis, :]
    ch_names = [f'ch{i}' for i in range(data.shape[0])]
    ch_types = ['eeg'] * data.shape[0]  # 明确告诉 MNE 这是 EEG 通道
    info = mne.create_info(ch_names=ch_names, sfreq=sampling_rate, ch_types=ch_types)
    raw = mne.io.RawArray(data, info)
    raw.filter(low_freq, high_freq, fir_design='firwin', verbose=False)
    return raw.get_data()


def compute_baseline_stats(X, n_resamples=100):
    """
    基于原始数据EEG 数据计算自然波动的阈值：自助法 bootstrap
    参数：
        X: np.array, shape=(N, C, T), 训练集 EEG 数据
        n_resamples: int, 每个 trial 自助重采样次数
    返回：
        baseline_stats: dict, 各指标自然波动的统计值（mean, sd, p90/p10）
    """
    faa_vals, plv_diffs, topo_corrs, band_power_diffs = [], [], [], []

    for eeg in X:
        C, T = eeg.shape
        for _ in range(n_resamples):
            # 自助法随机采样时间点，生成两个 bootstrap sample
            idx1 = np.random.randint(0, T, T)  # 生成一个长度为 T 的整数数组
            idx2 = np.random.randint(0, T, T)
            eeg1 = eeg[:, idx1]
            eeg2 = eeg[:, idx2]

            # 1、FAA 波动
            faa1, faa2 = compute_faa(eeg1), compute_faa(eeg2)
            if faa1 and faa2:
                faa_vals.append(abs((faa2 - faa1) / (faa1 + 1e-8)))

            # 2️、PLV 波动
            plv1, plv2 = compute_plv(eeg1), compute_plv(eeg2)
            plv_diffs.append(np.mean(np.abs(plv2 - plv1)))

            # 3️、拓扑相关
            r = np.corrcoef(eeg1.flatten(), eeg2.flatten())[0, 1]
            topo_corrs.append(r)

            # 4️、频段功率波动
            f, Pxx1 = signal.welch(eeg1.mean(axis=0), fs=fs, nperseg=fs * 2)
            f, Pxx2 = signal.welch(eeg2.mean(axis=0), fs=fs, nperseg=fs * 2)
            band_diff = {}
            for band, (fmin, fmax) in bands.items():
                idx = (f >= fmin) & (f <= fmax)
                p1 = np.trapz(Pxx1[idx], f[idx])
                p2 = np.trapz(Pxx2[idx], f[idx])
                band_diff[band] = abs(p2 - p1) / (p1 + 1e-8)
            band_power_diffs.append(band_diff)

    # 转换为统计阈值
    baseline_stats = {
        # 如果增强导致 FAA 或 PLV 的变化大于这个值（p90），就认为超出了自然波动范围 → 可能破坏原标签
        "FAA": {"mean": np.mean(faa_vals), "sd": np.std(faa_vals), "p90": np.percentile(faa_vals, 90)},
        "PLV": {"mean": np.mean(plv_diffs), "sd": np.std(plv_diffs), "p90": np.percentile(plv_diffs, 90)},
        # 确保增强后的拓扑相关性 r 不低于自然波动分布的低端，避免拓扑结构破坏:增强后 Topo r ≥ p10，就算安全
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
    """
    根据多个额叶通道对计算平均FAA（Frontal Alpha Asymmetry）
    参数:
        eeg: shape = (n_channels, n_times)，EEG原始信号
        left_indices: 左半球通道索引列表，比如 [0,2,5]
        right_indices: 右半球通道索引列表，比如 [1,3,6]
    返回:
        平均FAA值（对数右减左）
    """
    # 频段定义
    fmin, fmax = bands[band]
    faa_values = []
    n_pairs = min(len(left_indices_alpha), len(right_indices_alpha))
    for i in range(n_pairs):
        idx_L = left_indices_alpha[i]
        idx_R = right_indices_alpha[i]

        eeg_L = eeg[idx_L]
        eeg_R = eeg[idx_R]

        # MNE 带通滤波
        filtered_L = bandpass_filter_mne(eeg_L, fmin, fmax, sampling_rate)[0]
        filtered_R = bandpass_filter_mne(eeg_R, fmin, fmax, sampling_rate)[0]

        # 功率估计（时域能量）
        power_L = np.mean(filtered_L ** 2)
        power_R = np.mean(filtered_R ** 2)

        # FAA 值
        faa = np.log(power_R + 1e-10) - np.log(power_L + 1e-10)
        faa_values.append(faa)
    if faa_values:
        return np.mean(faa_values)
    else:
        return None  # 没有有效对


def compute_plv(eeg):
    """利用Hilbert变换计算PLV"""
    analytic = signal.hilbert(eeg, axis=1)
    phase = np.angle(analytic)
    ch = phase.shape[0]
    plv = np.zeros((ch, ch))
    for i in range(ch):
        for j in range(ch):
            plv[i, j] = np.abs(np.mean(np.exp(1j * (phase[i] - phase[j]))))
    return plv


def check_label_consistency_time_domain(eeg_orig, eeg_aug, baseline_stats):
    """基于FAA、PLV、功率、拓扑验证增强后trial是否保持标签一致"""
    # FAA
    faa_o, faa_a = compute_faa(eeg_orig), compute_faa(eeg_aug)
    faa_diff = abs((faa_a - faa_o) / (faa_o + 1e-8))
    if np.sign(faa_o) != np.sign(faa_a):  # 方向翻转 → 不通过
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
    """
    时域 FAHP 增强：
    - α 波 FAA → 仅前额常见通道对增强
    - δ/θ → 仅额叶+中央区通道增强，其余通道微扰： ±2%
    """
    eeg_aug = eeg.copy()
    # ===== α 波增强：保证 FAA 方向 =====
    fmin, fmax = bands['alpha']
    alpha_band = bandpass_filter_mne(eeg, fmin, fmax, sampling_rate)
    base_alpha = perturbations['alpha'][level]

    for lch, rch in zip(left_indices_alpha, right_indices_alpha):
        perturb = np.random.uniform(0, base_alpha) * scale
        eeg_aug[lch] += alpha_band[lch] * perturb
        eeg_aug[rch] -= alpha_band[rch] * perturb  # 保持 FAA 方向

    # ===== δ/θ 低频增强：额叶+中央区 =====
    for band_name in ['delta', 'theta']:
        fmin, fmax = bands[band_name]
        band_signal = bandpass_filter_mne(eeg, fmin, fmax, sampling_rate)
        base = perturbations[band_name][level]
        for ch in left_indices_FC + right_indices_FC:  # 仅关键通道
            perturb = np.random.uniform(-base, base) * scale
            eeg_aug[ch] += band_signal[ch] * perturb

    # ===== 其余通道微扰 =====
    all_channels = set(left_channels + right_channels)
    key_channels = set(left_indices_alpha + right_indices_alpha + left_indices_FC + right_indices_FC)
    other_channels = list(all_channels - key_channels)

    for band, (fmin, fmax) in bands.items():
        base = perturbations[band][level]
        # 使用 MNE 滤波器
        band_signal = bandpass_filter_mne(eeg, fmin, fmax, sampling_rate)
        # 左右半球分别扰动
        for ch in other_channels:
            eeg_aug[ch] += band_signal[ch] * np.random.uniform(-base * 0.3, base * 0.3) * scale
    return eeg_aug


def augment_dataset_windowed(X, scores, labels, baseline_stats, mode="dataset1", max_attempts=5, sampling_rate=500):
    """
    对原始EEG按窗口切分，每个窗口独立增强+检测，通过后拼接
    """
    X_aug, y_aug, idx_orig = [], [], []
    for i, eeg in enumerate(X):
        score = scores[i]
        level = get_depression_level(score, scale="PHQ9" if mode == "dataset1" else "BDI")
        label = labels[i]
        scale_factor = adjust_intensity(level, label)

        C, T = eeg.shape
        window_size = window_times * fs  # 5秒 × 500Hz = 2500 个采样点
        n_windows = T // window_size
        eeg_recon = []
        aug_num = 0
        org_num = 0
        for w in range(n_windows + 1):  # 多加一个窗口处理剩余部分
            start = w * window_size
            end = start + window_size
            if start >= T:
                break
            if end > T:
                end = T  # 剩余部分窗口
            eeg_win = eeg[:, start:end]

            success = False
            attempts = 0
            window_scale = scale_factor  # 每个窗口独立缩放
            while not success and attempts < max_attempts:
                eeg_aug_win = fahp_time_domain(eeg_win, level, window_scale, sampling_rate)
                if check_label_consistency_time_domain(eeg_win, eeg_aug_win, baseline_stats):
                    success = True
                    eeg_recon.append(eeg_aug_win)
                    aug_num += 1
                else:
                    # 增强失败 -> 自适应缩小扰动
                    attempts += 1
                    window_scale *= 0.1  # 每失败一次，缩小0.1，只影响当前窗口
            if not success:
                eeg_recon.append(eeg_win)  # 所有尝试都失败则回退到原始数据
                org_num += 1
        print(f"\033[91m{label}: {aug_num} augmented, {org_num} original\033[0m")
        eeg_recon = np.concatenate(eeg_recon, axis=1)
        X_aug.append(eeg_recon)
        y_aug.append(label)
        idx_orig.append(i)

    return np.array(X_aug), np.array(y_aug), idx_orig


# ===================== 读取 .fif 文件 =====================
def load_eeg_from_fif(fif_path, picks=None, crop=None):
    raw = mne.io.read_raw_fif(fif_path, preload=True)
    if picks:
        raw.pick_channels(picks)
    if crop:
        raw.crop(tmin=crop[0], tmax=crop[1])
    data = raw.get_data()  # shape = (n_channels, n_times)
    return data


# ===================== 可视化对比 =====================
def plot_eeg_comparison_with_band_energy(eeg_orig, eeg_aug, ch_idx=0, duration=3):
    """
    绘制EEG增强前后的对比：
    1. 时域波形
    2. 频谱功率密度 (PSD)
    3. 各频段能量差值
    """
    t = np.arange(eeg_orig.shape[1]) / fs
    n_samples = min(fs * duration, eeg_orig.shape[1])

    fig, axes = plt.subplots(3, 1, figsize=(12, 12))

    # -------- 1. 时域波形对比 --------
    axes[0].plot(t[:n_samples], eeg_orig[ch_idx, :n_samples], label='Original', alpha=0.8)
    axes[0].plot(t[:n_samples], eeg_aug[ch_idx, :n_samples], label='Augmented', alpha=0.8)
    axes[0].set_xlabel('Time (s)')
    axes[0].set_ylabel('Amplitude')
    axes[0].set_title(f'EEG Channel {ch_idx} - Time Domain')
    axes[0].legend()

    # -------- 2. 频谱对比 (Welch PSD) --------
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

    # -------- 3. 各频段能量差值柱状图 --------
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


# ===================== 测试流程 =====================
if __name__ == "__main__":
    # 1. 读取 EEG 数据
    fif_file = r"E:\pycharm\Project\pythonProject\code_no_data\MSHAF-Net\MODMA\eeg_data\sub_01.fif"
    eeg_data = load_eeg_from_fif(fif_file)
    eeg_data = np.expand_dims(eeg_data, axis=0)  # 变为 (1, C, T)

    print(f"Original EEG shape: {eeg_data.shape}")  # (channels, time)
    # 2. 设置假设标签和分数
    scores = [18]  # 例：PHQ-9分数
    labels = [0]

    # 3. 增强
    X_aug, y_aug, idx_orig = augment_dataset_windowed(eeg_data, scores, labels)
    print(f"Augmented EEG shape: {X_aug.shape}")
    eeg_aug = X_aug[0]

    # 4. 可视化对比
    plot_eeg_comparison_with_band_energy(eeg_data, eeg_aug, ch_idx=0, duration=3)
