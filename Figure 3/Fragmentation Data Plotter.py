import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import cmocean

# === Settings ===
combine_spectra = False  # If True, will overlay two spectra from file1 and file2
normalize = True  # Normalizes to a max of 1 within the xlim range
file1 = r"Figure 3\9ClPF3ONS Fragmentation Data.csv"
file2 = r"Figure 3\9ClPF3ONS Fragmentation Data.csv"  # if you have a second spectrum (e.g. high CE), put it here and select to combine_spectra = True
points_of_interest = [
    350.9408,
    352.9398,
    530.8950,
    532.8934,
]  # the mass-to-charge ratios of the POIs - these are the masses from browser - you do not need to be exact, within 0.1 is fine
drift_times = [22.76, 22.64, 23.00, 22.99]  # the drift times corresponding to the POIs
xlim_min, xlim_max = 300, 570  # the minimum and maximum m/z values for the plot

cmap = cmocean.cm.thermal  # type: ignore
colors = [cmap(i / len(points_of_interest)) for i in range(len(points_of_interest))]


# === Load and clean a single spectrum file ===
def load_and_clean(file):
    try:
        df = pd.read_csv(file, engine="python")
    except Exception as e:
        raise ValueError(f"Could not read {file}: {e}")

    print("Columns in file:", df.columns.tolist())

    # Try flexible matching
    col_map = {}
    for col in df.columns:
        if "mass" in col.lower():
            col_map[col] = "X(MassToCharge)"
        elif "count" in col.lower() or "intensity" in col.lower():
            col_map[col] = "Y(Counts)"

    if len(col_map) < 2:
        raise ValueError(
            f"Could not find Mass/Count columns in {file}. Found {df.columns.tolist()}"
        )

    df = df.rename(columns=col_map)
    df["X(MassToCharge)"] = pd.to_numeric(df["X(MassToCharge)"], errors="coerce")
    df["Y(Counts)"] = pd.to_numeric(df["Y(Counts)"], errors="coerce")
    return df.dropna(subset=["X(MassToCharge)", "Y(Counts)"])


# === Load and prepare spectra ===
df1 = load_and_clean(file1)
x = df1["X(MassToCharge)"].values
y = df1["Y(Counts)"].values

# Normalize based on values within xlim range
if normalize:
    mask_xlim = (x >= xlim_min) & (x <= xlim_max)  # type: ignore
    y_max_within_xlim = y[mask_xlim].max()  # type: ignore
    y_plot = y / y_max_within_xlim if y_max_within_xlim > 0 else y
else:
    y_plot = y

# === Plotting setup ===
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "font.weight": "bold"})
fig, ax = plt.subplots(figsize=(7, 2.3))

# Plot full spectrum in grey
ax.plot(x, y_plot, linewidth=0.8, color="lightgray", zorder=1)


# Round to 2 sig figs
def round_sig(x, sig=2):
    if x == 0:
        return 0
    return round(x, sig - int(np.floor(np.log10(abs(x)))) - 1)


# Plot POI peaks and labels
label_y_values = []
for idx, (poi, dt) in enumerate(zip(points_of_interest, drift_times)):
    window_mask = (x >= poi - 0.1) & (x <= poi + 0.1)  # type: ignore
    if np.any(window_mask):
        peak_idx = np.argmax(y[window_mask])  # type: ignore
        peak_x = x[window_mask][peak_idx]
        peak_y = y_plot[window_mask][peak_idx]
        raw_intensity = y[window_mask][peak_idx]
    else:
        peak_x = poi
        peak_y = np.interp(poi, x, y_plot)  # type: ignore
        raw_intensity = np.interp(poi, x, y)  # type: ignore

    label_y = peak_y + (0.05 if normalize else 0.05 * y_plot.max())  # type: ignore
    label_y_values.append(label_y)

    display_val = peak_y if normalize else raw_intensity
    intensity_label = f"{round_sig(display_val, 2)}"

    ax.vlines(peak_x, 0, peak_y, color=colors[idx], linewidth=2.5, zorder=2)


# Axis labels and limits
ax.set_xlabel("$\\it{{m/z}}$")
ax.set_ylabel(
    "Normalized Intensity" if normalize else "Intensity", fontweight="bold", fontsize=8
)
ax.set_xlim(xlim_min, xlim_max)
ax.set_ylim(0, 1.1 if normalize else y_plot.max() * 1.1)  # type: ignore

# Axis styling
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)
ax.spines["bottom"].set_position("zero")
ax.spines["bottom"].set_linewidth(2)
ax.spines["left"].set_position(("axes", 0))
ax.spines["left"].set_linewidth(2)
ax.tick_params(axis="both", width=2)

# Adjust top margin
max_label_y = max(label_y_values)
if normalize and max_label_y > 1:
    margin_reduction = min((max_label_y - 1) * 0.1, 0.2)
    top_margin = 0.95 - margin_reduction
    top_margin = max(top_margin, 0.3)
    plt.subplots_adjust(top=top_margin)

plt.tight_layout()
plt.savefig(r"Figure 3/9-ClPF3ONS_spectrum.svg", format="svg", dpi=300)
plt.show()
