import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, label
import pandas as pd
import numpy as np

# === Load Data ===
file_path = r"Figure 5\282 B4 7436.d.DeMP.csv"
df = pd.read_csv(file_path)
df = df[["Mass", "Drift", "Abundance"]].dropna()

# === Extract data ===
x = df["Mass"].values
y = df["Drift"].values
z = df["Abundance"].values

# === Define bin sizes ===
x_bin_width = 0.05
y_bin_height = 0.1
x_edges = np.arange(x.min(), x.max() + x_bin_width, x_bin_width)
y_edges = np.arange(y.min(), y.max() + y_bin_height, y_bin_height)

# === Prepare full zero heatmap ===
heatmap_full = np.zeros((len(x_edges) - 1, len(y_edges) - 1))

# === Compute 2D binned abundance ===
heatmap, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges], weights=z)
heatmap_full[: heatmap.shape[0], : heatmap.shape[1]] = heatmap

# === Smooth and normalize ===
smoothed = gaussian_filter(heatmap_full, sigma=2)
normalized = smoothed / smoothed.max()

# === Bin centers ===
X_centers = (x_edges[:-1] + x_edges[1:]) / 2
Y_centers = (y_edges[:-1] + y_edges[1:]) / 2
X, Y = np.meshgrid(X_centers, Y_centers)

# === Mask to include only values between 564.4 and 567.2 ===
x_mask = (X_centers >= 564.4) & (X_centers <= 567.2)
X_sub = X[:, x_mask]
Y_sub = Y[:, x_mask]
Z_sub = normalized.T[:, x_mask]

# === Renormalize within trimmed range ===
Z_sub = Z_sub / np.max(Z_sub)

# === Identify connected regions (peaks) ===
structure = np.ones((3, 3), dtype=int)
labeled, num_features = label(Z_sub > 0, structure=structure)

# === Mask for tight peaks (≥50% of each peak max) and baseline < 0.05 ===
peak_mask = np.zeros_like(Z_sub, dtype=bool)
baseline_mask = Z_sub < 0.05  # baseline: any point below 0.05

structure = np.ones((3, 3), dtype=int)
labeled, num_features = label(Z_sub > 0, structure=structure)

for region_idx in range(1, num_features + 1):
    region = labeled == region_idx
    region_max = Z_sub[region].max()
    if region_max > 0.2:  # ignore very small features
        tight_region = region & (Z_sub >= 0.01 * region_max)
        peak_mask |= tight_region

# === Build facecolors ===
facecolors = np.empty(Z_sub.shape + (4,))
light_blue = (0.6, 0.8, 1.0, 1.0)  # peak
black = (0, 0, 0, 1.0)  # baseline
transparent = (0, 0, 0, 0)  # elsewhere

facecolors[peak_mask] = light_blue
facecolors[baseline_mask & ~peak_mask] = black
facecolors[~(peak_mask | baseline_mask)] = transparent


# === Plot ===
fig = plt.figure(figsize=(5, 4), dpi=300, facecolor="none")
ax = fig.add_subplot(111, projection="3d", facecolor="none")
ax.plot_surface(
    X_sub,
    Y_sub,
    Z_sub,
    facecolors=facecolors,
    edgecolor="black",
    linewidth=0.5,
    antialiased=False,
    shade=False,
)

# === Set x-axis limits and ticks ===
ax.set_xlim(564.4, 567.2)
ax.set_xticks([565, 565.5, 566, 566.5, 567])
ax.set_yticks([23, 24, 25, 26, 27])
ax.set_zticks([0.2, 0.4, 0.6, 0.8, 1.0])

# === Tick label formatting ===
tick_font = {"fontsize": 8, "fontname": "Arial", "fontweight": "bold"}
ax.set_xticklabels([f"{tick:.1f}" for tick in ax.get_xticks()], **tick_font)
ax.set_yticklabels([f"{tick:.1f}" for tick in ax.get_yticks()], **tick_font)
ax.set_zticklabels([f"{tick:.1f}" for tick in ax.get_zticks()], **tick_font)

# === Clean visual style ===
ax.tick_params(pad=0)
ax.set_xlabel("")
ax.set_ylabel("")
ax.set_zlabel("")
for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
    for tick in axis.get_major_ticks():
        tick.tick1line.set_linewidth(2)
        tick.tick2line.set_linewidth(2)

ax.xaxis.pane.set_visible(False)
ax.yaxis.pane.set_visible(False)
ax.zaxis.pane.set_visible(False)
ax.grid(False)
ax.set_facecolor((0, 0, 0, 0))
fig.patch.set_alpha(0.7)

ax.view_init(elev=21, azim=-40)

plt.savefig(
    "Figure 5\PFOPA_browser_image.png",
    format="png",
    bbox_inches="tight",
    pad_inches=0.1,
)
plt.show()
