import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load the Excel file
file_path = (
    r"All abundance data, absolute quant, suspect screening, non target analysis.xlsx"
)
df = pd.read_excel(file_path, sheet_name="All abundance data")

# Filter out any missing values in the Participant Age column
df_filtered = df[df["Participant Age"].notna()]

# Define bin edges and labels
bin_edges = list(range(0, 90, 10))
bin_labels = [
    f"{start + 1}-{end}" if start != 0 else f"{start}-{end}"
    for start, end in zip(bin_edges[:-1], bin_edges[1:])
]

# Plot histogram
plt.figure(figsize=(7, 4))
counts, bins, patches = plt.hist(
    df_filtered["Participant Age"], bins=bin_edges, edgecolor="black", alpha=0.7
)

# Set custom x-tick labels at the center of each bin
bin_centers = 0.5 * (np.array(bin_edges[:-1]) + np.array(bin_edges[1:]))
plt.xticks(
    bin_centers,
    bin_labels,
    rotation=45,
    fontsize=8,
    fontweight="bold",
    fontname="Arial",
)
plt.yticks(fontsize=8, fontweight="bold", fontname="Arial")

# Customize plot
plt.title(
    "Histogram of Participant Ages",
    fontsize=12,
    fontweight="bold",
    fontname="Arial",
)
plt.xlabel("Participant Age (years)", fontsize=10, fontweight="bold", fontname="Arial")
plt.ylabel("Frequency", fontsize=10, fontweight="bold", fontname="Arial")
plt.grid(False)
plt.tight_layout()
plt.savefig(r"Histogram_of_participant_ages.png")
plt.show()
