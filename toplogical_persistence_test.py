import numpy as np
import matplotlib.pyplot as plt

def topological_peak_segmentation(freqs, psd, min_persistence):
    """
    Identifies and segments peaks in a 1D PSD using 0D superlevel-set persistence,
    with half-prominence skirt trimming for the dominant (elder) peak.
    """
    n = len(psd)
    order = np.argsort(psd)[::-1]

    parent = np.arange(n)
    birth_idx = np.arange(n)
    comp_min = np.arange(n)
    comp_max = np.arange(n)
    active = np.zeros(n, dtype=bool)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    raw_peaks = []

    for idx in order:
        active[idx] = True
        left_active = (idx > 0) and active[idx - 1]
        right_active = (idx < n - 1) and active[idx + 1]

        if not left_active and not right_active:
            pass  # Birth of a new local maximum
        elif left_active and not right_active:
            root = find(idx - 1)
            parent[idx] = root
            comp_max[root] = idx
        elif right_active and not left_active:
            root = find(idx + 1)
            parent[idx] = root
            comp_min[root] = idx
        else:
            # Merge at local minimum (valley)
            root_l = find(idx - 1)
            root_r = find(idx + 1)
            peak_l, peak_r = birth_idx[root_l], birth_idx[root_r]

            if psd[peak_l] >= psd[peak_r]:
                elder, younger = root_l, root_r
                younger_peak = peak_r
            else:
                elder, younger = root_r, root_l
                younger_peak = peak_l

            persistence = psd[younger_peak] - psd[idx]
            raw_peaks.append({
                "peak_freq": freqs[younger_peak],
                "peak_idx": younger_peak,
                "birth": psd[younger_peak],
                "death": psd[idx],
                "persistence": persistence,
                "seg_start_idx": comp_min[younger],
                "seg_end_idx": comp_max[younger],
                "is_global": False
            })

            parent[younger] = elder
            parent[idx] = elder
            comp_min[elder] = min(comp_min[elder], comp_min[younger], idx)
            comp_max[elder] = max(comp_max[elder], comp_max[younger], idx)

    # Global maximum (survives until global minimum)
    global_root = find(order[0])
    global_peak = birth_idx[global_root]
    global_death = np.min(psd)
    raw_peaks.append({
        "peak_freq": freqs[global_peak],
        "peak_idx": global_peak,
        "birth": psd[global_peak],
        "death": global_death,
        "persistence": psd[global_peak] - global_death,
        "seg_start_idx": 0,
        "seg_end_idx": n - 1,
        "is_global": True
    })

    # Filter significant peaks and trim the global elder peak to its half-prominence width
    # so its segment does not span the entire frequency axis
    significant_peaks = []
    for p in raw_peaks:
        if p["persistence"] >= min_persistence:
            if p["is_global"]:
                # Find local prominence relative to nearest major valleys
                half_height = p["birth"] - 0.5 * min_persistence * 2.5
                idx = p["peak_idx"]
                left = idx
                while left > 0 and psd[left] > half_height:
                    left -= 1
                right = idx
                while right < n - 1 and psd[right] > half_height:
                    right += 1
                p["seg_start_idx"] = left
                p["seg_end_idx"] = right
            significant_peaks.append(p)

    return sorted(significant_peaks, key=lambda x: x["peak_freq"]), raw_peaks


# 1. Generate Synthetic 1/f PSD with Overlapping Peaks & Noise
rng = np.random.default_rng(42)
freqs = np.linspace(2, 100, 1000)

aperiodic = 2.2 - 0.85 * np.log10(freqs)
peak1 = 1.25 * np.exp(-0.5 * ((freqs - 30.0) / 2.4) ** 2)   # Primary peak
peak2 = 0.65 * np.exp(-0.5 * ((freqs - 35.5) / 1.1) ** 2)   # Overlapping shoulder
peak3 = 0.90 * np.exp(-0.5 * ((freqs - 70.0) / 1.0) ** 2)   # High-freq harmonic
noise = rng.normal(0, 0.045, size=freqs.shape)

log_psd = aperiodic + peak1 + peak2 + peak3 + noise
tau = 0.25  # Persistence threshold

sig_peaks, all_crit_points = topological_peak_segmentation(freqs, log_psd, min_persistence=tau)

# 2. Plot Segmented PSD + Persistence Diagram
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.45, 1]})
colors = ["#2b8cbe", "#e34a33", "#31a354"]

# --- Left Panel: PSD with Segmented Regions ---
ax1.plot(freqs, log_psd, color="#222222", lw=1.2, alpha=0.85, label="Noisy Log-PSD")

for i, p in enumerate(sig_peaks):
    c = colors[i % len(colors)]
    s, e = p["seg_start_idx"], p["seg_end_idx"]
    ax1.fill_between(freqs[s:e+1], log_psd[s:e+1], np.min(log_psd),
                     color=c, alpha=0.28, label=f"Peak {i+1}: {p['peak_freq']:.1f} Hz")
    ax1.scatter(p["peak_freq"], p["birth"], color=c, s=70, zorder=5, edgecolor="black")
    
    # Draw vertical persistence drop line from Birth to Death
    ax1.vlines(p["peak_freq"], p["death"], p["birth"], color=c, linestyle="--", lw=1.8)
    if not p["is_global"]:
        ax1.hlines(p["death"], freqs[s], freqs[e], color=c, linestyle=":", lw=1.5)

ax1.set_title("1. Segmented PSD & Persistence Lifespans", fontsize=12, fontweight="bold")
ax1.set_xlabel("Frequency (Hz)")
ax1.set_ylabel("Log Power (dB/Hz)")
ax1.legend(loc="upper right", frameon=True)
ax1.grid(True, alpha=0.25)

# --- Right Panel: Birth-Death Persistence Diagram ---
births = np.array([p["birth"] for p in all_crit_points])
deaths = np.array([p["death"] for p in all_crit_points])
pers = births - deaths

noise_mask = pers < tau
ax2.scatter(births[noise_mask], deaths[noise_mask], color="gray", alpha=0.5, s=25, label="Noise Ripples (p < τ)")

for i, p in enumerate(sig_peaks):
    c = colors[i % len(colors)]
    ax2.scatter(p["birth"], p["death"], color=c, s=90, edgecolor="black", zorder=5,
                label=f"Peak {i+1} (p = {p['persistence']:.2f})")

# Diagonal (Birth = Death) and Persistence Threshold Line (Death = Birth - tau)
lims = [np.min(deaths) - 0.1, np.max(births) + 0.1]
ax2.plot(lims, lims, "k-", lw=1.2, label="Diagonal (Birth = Death)")
ax2.plot(lims, [l - tau for l in lims], "r--", lw=1.2, label=f"Threshold (p = {tau})")
ax2.fill_between(lims, [l - tau for l in lims], lims, color="gray", alpha=0.12)

ax2.set_xlim(lims)
ax2.set_ylim(lims)
ax2.set_title("2. Birth–Death Persistence Diagram", fontsize=12, fontweight="bold")
ax2.set_xlabel("Birth Level (Peak Power)")
ax2.set_ylabel("Death Level (Merge Valley Power)")
ax2.legend(loc="lower right", fontsize=9, frameon=True)
ax2.grid(True, alpha=0.25)

plt.tight_layout()
plt.show()