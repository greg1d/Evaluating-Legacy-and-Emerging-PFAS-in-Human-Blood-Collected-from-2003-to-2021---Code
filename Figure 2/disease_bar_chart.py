import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import ticker
from matplotlib.ticker import FixedFormatter, FixedLocator

# Load data
df = pd.read_excel(
    r"All abundance data, absolute quant, suspect screening, non target analysis.xlsx",
    sheet_name="All abundance data",
)

# Define analytes
analytes = [
    "PFOS (ng/mL)",
    "PFOA (ng/mL)",
    "PFHxS (ng/mL)",
    "PFNA (ng/mL)",
    "PFDA (ng/mL)",
    "PFBS (ng/mL)",
    "8:2 FTS (ng/mL)",
    "PFHpA (ng/mL)",
    "N-MeFOSAA (ng/mL)",
    "N-EtFOSAA (ng/mL)",
]

# -------------------------------
# Z-SCORE FILTERING
# -------------------------------
# Calculate the sum of PFAS for each row
df["PFAS_sum"] = df[analytes].sum(axis=1)

# Number of standard deviations for filtering
z_threshold = 2


# Function to filter within each DX1 group and report removals
def filter_by_zscore(group):
    z_scores = (group["PFAS_sum"] - group["PFAS_sum"].mean()) / group["PFAS_sum"].std(
        ddof=0
    )
    mask = np.abs(z_scores) <= z_threshold
    removed_count = (~mask).sum()
    if removed_count > 0:
        print(
            f"Removed {removed_count} outlier(s) from group '{group.name}' (z > {z_threshold})"
        )
    return group[mask]


# Apply filtering per group
df = df.groupby("DX1", group_keys=False).apply(filter_by_zscore)
# -------------------------------

# Group by disease group and calculate mean and std dev for analytes
group_stats = df.groupby("DX1")[analytes].agg(["mean", "std"])
means_sum = group_stats.xs("mean", axis=1, level=1).sum(axis=1)

stds = group_stats.xs("std", axis=1, level=1)
variances_sum = (stds**2).sum(axis=1)
combined_std = np.sqrt(variances_sum)
error_bars = 1.96 * combined_std

# Disease labels (main groups)
disease_labels = ["ADM", "JDM", "RA", "SLE", "SSC"]

# Spacing configuration
vertical_gap_between_groups = 3
vertical_gap_within_group = 1

y_positions = []
bar_heights = []
error_vals = []
colors = []
group_labels = []
group_tick_positions = []
group_tick_labels = []

base_y = 0

for disease in disease_labels:
    group_names = [f"HC for {disease}", disease, f"Sibling for {disease}"]

    y_hc = base_y
    y_disease = base_y + vertical_gap_within_group
    y_sibling = base_y + 2 * vertical_gap_within_group

    for group, y in zip(group_names, [y_hc, y_disease, y_sibling]):
        y_positions.append(y)
        bar_heights.append(means_sum[group])
        error_vals.append(error_bars[group])
        group_labels.append(group)

        if "HC" in group:
            colors.append("#D35400")
        elif "Sibling" in group:
            colors.append("#1B7837")
        else:
            colors.append("#5E3C99")

    group_tick_positions.append((y_hc + y_sibling) / 2)
    group_tick_labels.append(disease)

    base_y = y_sibling + vertical_gap_between_groups

# Plot
fig, ax = plt.subplots(figsize=(3.35, 3))

bars = ax.barh(
    y_positions,
    bar_heights,
    color=colors,
    edgecolor="black",
    linewidth=1,
    height=1,
    zorder=2,
)

# Draw error bars manually
ax.errorbar(
    bar_heights,
    y_positions,
    xerr=error_vals,
    fmt="none",
    ecolor="black",
    elinewidth=2,
    capsize=3,
    zorder=3,
)

ax.set_xscale("log")

# Blue gradient: from 20 to 34.14
gradient_blue = np.linspace(1, 0, 256)
gradient_blue = np.vstack((gradient_blue, gradient_blue))
ax.imshow(
    gradient_blue,
    aspect="auto",
    cmap=plt.get_cmap("Blues"),
    extent=[0, 34.14, -2, 27],
    alpha=0.2,
    zorder=0,
)

# Red gradient: from 36.78 to 120
gradient_red = np.linspace(0, 1, 256)
gradient_red = np.vstack((gradient_red, gradient_red))
ax.imshow(
    gradient_red,
    aspect="auto",
    cmap=plt.get_cmap("Reds"),
    extent=[34.14, 125, -2, 27],
    alpha=0.2,
    zorder=0,
)

# Custom ticks
custom_ticks = [10, 30, 50, 70, 90]
tick_labels = ["10", "30", "50", "70", "90"]

# Vertical line at 34.14
ax.plot(
    [34.14, 34.14], [-2, 24], color="#D35400", linestyle="--", linewidth=1.5, zorder=1
)
ax.set_xticks(custom_ticks)
ax.set_xticklabels(tick_labels, fontsize=8, fontweight="bold", fontname="Arial")
ax.xaxis.set_major_locator(FixedLocator(custom_ticks))
ax.xaxis.set_major_formatter(FixedFormatter(tick_labels))
ax.xaxis.set_minor_locator(ticker.NullLocator())
ax.xaxis.set_minor_formatter(ticker.NullFormatter())

# Y-axis ticks
ax.set_yticks(group_tick_positions)
ax.set_yticklabels(group_tick_labels, fontsize=8, fontweight="bold", fontname="Arial")

ax.set_xlim(10, 100)

ax.set_ylim(-2, 27)

# Global HC mean (post-filtering)
hc_mask = df["DX1"].str.startswith("HC for ")
hc_df = df[hc_mask]
hc_sums = hc_df[analytes].sum(axis=1)
global_hc_mean = hc_sums.mean()

print(
    f"Global mean PFAS concentration across all HC samples: {global_hc_mean:.2f} ng/mL"
)

plt.tight_layout()
plt.savefig("Figure 2/disease_bar_chart.png", dpi=300)
plt.show()
