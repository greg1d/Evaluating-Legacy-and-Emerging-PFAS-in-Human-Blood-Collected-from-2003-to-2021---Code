import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from matplotlib.lines import Line2D
from sklearn.cluster import DBSCAN
import os

# === File paths and settings ===
data_path = (
    r"All abundance data, absolute quant, suspect screening, non target analysis.xlsx"
)
zip_lookup_url = "https://gist.githubusercontent.com/erichurst/7882666/raw/"
shapefile_path = r"cb_2022_us_state_20m.shp"
zip_column = "Sample Zip"
radius_miles = 100
earth_radius_km = 6371.0
radius_km = radius_miles * 1.60934

# === Load sample and ZIP coordinate data ===
print("[INFO] Loading input data...")
df = pd.read_excel(data_path, sheet_name="All abundance data")
df[zip_column] = df[zip_column].astype(str).str[:5].str.zfill(5)

zip_lookup = pd.read_csv(zip_lookup_url)
zip_lookup["ZIP"] = zip_lookup["ZIP"].astype(str).str.zfill(5)
df = df.merge(zip_lookup, left_on=zip_column, right_on="ZIP", how="left")
df = df.dropna(subset=["LAT", "LNG"])
print(f"[INFO] Total valid samples after merge and dropna: {len(df)}")

# === Compute coordinates for clustering ===
coords_rad = np.radians(df[["LAT", "LNG"]])

# Cluster samples based on spatial proximity
clustering = DBSCAN(
    eps=radius_km / earth_radius_km, min_samples=1, metric="haversine"
).fit(coords_rad)
df["Cluster"] = clustering.labels_
print(f"[INFO] Number of clusters found: {df['Cluster'].nunique()}")

# === Summarize counts per cluster ===
summary = []
for cluster_id, group in df.groupby("Cluster"):
    summary.append(
        {
            "Cluster": cluster_id,
            "LAT": group["LAT"].mean(),
            "LNG": group["LNG"].mean(),
            "Total": int(len(group)),
        }
    )
summary_df = pd.DataFrame(summary)

# === Define bins, sizes, and colors ===
bins = [0, 3, 7, 20, float("inf")]
labels = ["0–3", "4–7", "8-19", "20+"]
marker_sizes = [20, 100, 250, 700]
custom_colors = {
    "0–3": "#C7DBE6",
    "4–7": "#FFC785",
    "8-19": "#B56969",
    "20+": "#3E5F41",
}

# Assign bins
summary_df["BinLabel"] = pd.cut(
    summary_df["Total"], bins=bins, labels=labels, right=True, include_lowest=True
)
summary_df["MarkerSize"] = pd.cut(
    summary_df["Total"], bins=bins, labels=marker_sizes, right=True, include_lowest=True
).astype(int)
summary_df["Color"] = summary_df["BinLabel"].astype(str).map(custom_colors)

# === Load US shapefile ===
os.environ["SHAPE_RESTORE_SHX"] = "YES"
us_map = gpd.read_file(shapefile_path)

# === Layout: map | legend ===
map_width = 5.5
total_width = 7
aspect_ratio = (50 - 24) / (125 - 66)
map_height = map_width * aspect_ratio

fig = plt.figure(figsize=(total_width, map_height))
gs = gridspec.GridSpec(
    1, 2, width_ratios=[map_width, total_width - map_width], wspace=0.05
)
ax_map = fig.add_subplot(gs[0])
ax_legend = fig.add_subplot(gs[1])

# === Plot map and cluster points ===
us_map.plot(ax=ax_map, color="white", edgecolor="black")
for _, row in summary_df.iterrows():
    ax_map.scatter(
        row["LNG"],
        row["LAT"],
        s=row["MarkerSize"],
        color=row["Color"],
        edgecolor="black",
        alpha=0.9,
        zorder=5,
    )

# Style map
ax_map.set_xlim(-125, -66)
ax_map.set_ylim(24, 50)
ax_map.set_aspect("equal")
ax_map.set_xticks([])
ax_map.set_yticks([])
for spine in ax_map.spines.values():
    spine.set_visible(False)

# === Legend ===
ax_legend.axis("off")
legend_elements = [
    Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        label=f"{label} samples",
        markerfacecolor=custom_colors[label],
        markeredgecolor="black",
        markersize=np.sqrt(size),
    )
    for label, size in zip(labels, marker_sizes)
]
ax_legend.legend(
    handles=legend_elements,
    title="Samples per Cluster",
    loc="center",
    fontsize=8,
    title_fontsize=9,
    borderpad=1.5,
    labelspacing=1.5,
    handletextpad=1.5,
    frameon=False,
)

# === Save and show ===
output_path = r"SI Figure 1 - Map\sampling_map_colored_clusters.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
print(f"[INFO] Clustered sample map saved to: {output_path}")
plt.show()
