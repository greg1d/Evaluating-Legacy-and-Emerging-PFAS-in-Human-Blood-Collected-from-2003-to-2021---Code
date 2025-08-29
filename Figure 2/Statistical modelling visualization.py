import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# === Load data ===
data = pd.DataFrame(
    {
        "Group": [
            "HC",
            "ADM",
            "Sibling for ADM",
            "JDM",
            "Sibling for JDM",
            "RA",
            "Sibling for RA",
            "SLE",
            "Sibling for SLE",
            "SSC",
            "Sibling for SSC",
        ],
        "FoldChange": [
            1.000000,
            0.932278,
            0.960295,
            0.814195,
            1.028983,
            1.136181,
            1.094487,
            0.923269,
            0.845588,
            0.859651,
            1.019869,
        ],
        "CI_lower": [
            0.570916,
            0.502805,
            0.519679,
            0.478397,
            0.611527,
            0.636098,
            0.595176,
            0.478576,
            0.436311,
            0.439660,
            0.522415,
        ],
        "CI_upper": [
            1.751571,
            1.728587,
            1.774492,
            1.385700,
            1.731413,
            2.029414,
            2.012684,
            1.781171,
            1.638783,
            1.680844,
            1.991008,
        ],
    }
)

# === Convert fold changes to percentage change from HC baseline ===
data["PercentChange"] = (data["FoldChange"] - 1) * 100
data["CI_lower_pct"] = (data["CI_lower"] - 1) * 100
data["CI_upper_pct"] = (data["CI_upper"] - 1) * 100

# === Separate HC and others ===
hc_point = data[data["Group"] == "HC"]
comparison_points = data[data["Group"] != "HC"]

# === Group pairs with spacing ===
disease_labels = ["ADM", "JDM", "RA", "SLE", "SSC"]
groups_ordered = []
y_positions = []
labels_for_yticks = []

vertical_gap_between_groups = 3  # space between disease groups
vertical_gap_within_group = 1  # distance between sibling and disease points

base_y = 0
for disease in disease_labels:
    disease_idx = comparison_points[comparison_points["Group"] == disease].index[0]
    sibling_idx = comparison_points[
        comparison_points["Group"] == f"Sibling for {disease}"
    ].index[0]

    # sibling lower, disease higher
    y_sibling = base_y + vertical_gap_within_group
    y_disease = base_y

    # sibling comes first (green, lower), disease second (purple, higher)
    y_positions.extend([y_sibling, y_disease])
    groups_ordered.append(comparison_points.loc[sibling_idx])
    groups_ordered.append(comparison_points.loc[disease_idx])

    # Label centered between sibling and disease points
    center_y = (y_sibling + y_disease) / 2
    labels_for_yticks.append((center_y, disease))

    # Move base_y up for next group
    base_y += vertical_gap_between_groups

comparison_ordered_df = pd.DataFrame(groups_ordered)

# HC at the top with gap
gap = 0.5
hc_y = base_y + gap

# === Plotting ===
fig, ax = plt.subplots(figsize=(3.35, 3))

ax.set_xlim(-75, 125)
ax.set_ylim(-1, hc_y + 0.5)

# Background gradients
gradient_red = np.linspace(0, 1, 256)
gradient_red = np.vstack((gradient_red, gradient_red))
ax.imshow(
    gradient_red,
    aspect="auto",
    cmap=plt.get_cmap("Reds"),
    extent=[0, 125, -1, hc_y + 0.5],
    alpha=0.2,
    zorder=0,
)

gradient_blue = np.linspace(1, 0, 256)
gradient_blue = np.vstack((gradient_blue, gradient_blue))
ax.imshow(
    gradient_blue,
    aspect="auto",
    cmap=plt.get_cmap("Blues"),
    extent=[-100, 0, -1, hc_y + 0.5],
    alpha=0.2,
    zorder=0,
)

# Plot HC on top
ax.errorbar(
    hc_point["PercentChange"],
    hc_y,
    xerr=[
        [hc_point["PercentChange"].values[0] - hc_point["CI_lower_pct"].values[0]],
        [hc_point["CI_upper_pct"].values[0] - hc_point["PercentChange"].values[0]],
    ],
    fmt="o",
    markerfacecolor="#D35400",
    markeredgecolor="black",
    markeredgewidth=1.2,
    ecolor="black",
    elinewidth=2,
    capsize=3,
    label="HC (Reference)",
    zorder=5,
    markersize=7,
)

# Plot siblings (green) and diseases (purple)
for i, (_, row) in enumerate(comparison_ordered_df.iterrows()):
    if "Sibling" in row["Group"]:
        marker = "o"
        facecolor = "#1B7837"  # green
    else:
        marker = "o"
        facecolor = "#5E3C99"  # purple

    ax.errorbar(
        row["PercentChange"],
        y_positions[i],
        xerr=[
            [row["PercentChange"] - row["CI_lower_pct"]],
            [row["CI_upper_pct"] - row["PercentChange"]],
        ],
        fmt=marker,
        markerfacecolor=facecolor,
        markeredgecolor="black",
        markeredgewidth=1.2,
        ecolor="black",
        capsize=3,
        elinewidth=2,
        zorder=5,
        label=None,
        markersize=7,
    )

# Set y-axis labels
yticks_positions = [pos for pos, lbl in labels_for_yticks]
yticks_labels = [lbl for pos, lbl in labels_for_yticks]

# Add HC label at top
yticks_positions = [hc_y] + yticks_positions
yticks_labels = ["HC"] + yticks_labels

ax.set_yticks(yticks_positions)
ax.set_yticklabels(yticks_labels)
ax.axvline(0.1, color="#D35400", linestyle="--", zorder=4, linewidth=1.5)

# Common font properties
for label in ax.get_yticklabels():
    label.set_fontname("Arial")
    label.set_fontsize(8)
    label.set_fontweight("bold")

for label in ax.get_xticklabels():
    label.set_fontname("Arial")
    label.set_fontsize(8)
    label.set_fontweight("bold")

ax.set_xticks(np.arange(-75, 126, 25))
ax.grid(axis="x", linestyle="--", alpha=0.5, zorder=3)

plt.tight_layout()
plt.savefig(
    r"Figure 2\statistical_modelling_visualization.png",
    dpi=300,
)
plt.show()
