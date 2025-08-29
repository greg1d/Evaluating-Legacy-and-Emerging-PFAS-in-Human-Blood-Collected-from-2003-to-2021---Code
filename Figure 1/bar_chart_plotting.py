import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    master_file_path = r"All abundance data, absolute quant, suspect screening, non target analysis.xlsx"
    nhanes_file_path = r"Figure 1\NHANES_data.csv"

    core_pfas = [
        "PFOS (ng/mL)",
        "PFOA (ng/mL)",
        "PFHxS (ng/mL)",
        "PFNA (ng/mL)",
        "PFDA (ng/mL)",
    ]
    others_list = [
        "PFBS (ng/mL)",
        "8:2 FTS (ng/mL)",
        "PFHpA (ng/mL)",
        "N-MeFOSAA (ng/mL)",
        "N-EtFOSAA (ng/mL)",
    ]
    columns_to_read = (
        ["Visit Date Year", "DX1", "Participant Age", "GENDER", "RACE"]
        + core_pfas
        + others_list
    )

    # === Read and process main dataset ===
    df = pd.read_excel(
        master_file_path, usecols=columns_to_read, sheet_name="All abundance data"
    )
    for column in columns_to_read[5:]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["Others"] = df[others_list].sum(axis=1)
    filtered_pfas_columns = core_pfas + ["Others"]

    df["Sum of PFAS"] = df[filtered_pfas_columns].sum(axis=1)
    df["Binned Year"] = (df["Visit Date Year"] // 2) * 2
    grouped_df = (
        df.groupby("Binned Year")[filtered_pfas_columns + ["Sum of PFAS"]]
        .median()
        .reset_index()
    )

    # Precomputed exponential fit
    t = grouped_df["Binned Year"].to_numpy() - 2003
    y = grouped_df["Sum of PFAS"].to_numpy()
    y_fit = 63.73 * np.exp(-0.06 * t) + (-14.78)

    # === Set up plot ===
    plt.figure(figsize=(3.5, 5.34))
    ind = np.arange(len(grouped_df))

    color_palette = [
        "#89C2D9",  # light blue (similar brightness to #A3B18A)
        "#61A5C2",  # sky blue (analogous to #769768)
        "#468FAF",  # mid-blue (like #588157)
        "#2C7DA0",  # deeper blue (like #476B4E)
        "#1D5C74",  # dark teal-blue (similar to #3A5A40)
        "black",
    ]

    # === Plot main stacked bars ===
    bottom = np.zeros(len(grouped_df))
    for col, color in zip(filtered_pfas_columns, color_palette):
        plt.bar(
            ind,
            grouped_df[col],
            bottom=bottom,
            color=color,
            edgecolor="black",
            label=col.replace(" (ng/mL)", ""),
        )
        bottom += grouped_df[col]

    # === Plot NHANES stacked bars ===
    nhanes_df = pd.read_csv(nhanes_file_path, delimiter="\t")
    nhanes_df.columns = nhanes_df.columns.str.strip().str.replace(
        r"\s+", " ", regex=True
    )
    nhanes_years = nhanes_df["Visit Date Year"].to_numpy()
    nhanes_df = nhanes_df.set_index("Visit Date Year")

    # Clean NHANES columns to match "PFOS", not "PFOS (ng/mL)"
    nhanes_df.columns = nhanes_df.columns.str.replace(" ", "").str.replace(
        "(ng/mL)", "", regex=False
    )

    # Add "Others" to NHANES only if there are unexpected columns
    extra_cols = [
        col
        for col in nhanes_df.columns
        if col not in [c.replace(" (ng/mL)", "") for c in core_pfas]
    ]
    if extra_cols:
        nhanes_df["Others"] = nhanes_df[extra_cols].sum(axis=1)
    else:
        nhanes_df["Others"] = 0

    # Offset NHANES bars to the right
    nhanes_x = ((nhanes_years - 2003) // 2) + 0.2
    nhanes_bottom = np.zeros(len(nhanes_df))

    for col, color in zip(filtered_pfas_columns, color_palette):
        nhanes_key = col.replace(" (ng/mL)", "").replace(" ", "")
        if nhanes_key not in nhanes_df.columns:
            continue
        data = nhanes_df[nhanes_key]
        plt.bar(
            nhanes_x,
            data,
            width=0.5,
            bottom=nhanes_bottom,
            color=color,
            edgecolor="black",
            hatch="...",
            label=f"NHANES: {nhanes_key}",
        )
        nhanes_bottom += data.to_numpy()

    # === Plot exponential fit ===
    plt.plot(
        ind,
        y_fit,
        "k--",
        label="Fit: $y = 61.88e^{-0.06t} - 13.10$\n$R^2 = 0.94$",
    )

    # === Final formatting ===
    # Custom x-axis labels, with last bin labeled as "2021"
    xtick_labels = [f"{2003 + 2 * i}-{2004 + 2 * i}" for i in range(len(ind))]
    if len(xtick_labels) > 0:
        xtick_labels[-1] = "2021"

    plt.xticks(
        ind,
        xtick_labels,
        rotation=45,
        ha="right",
        fontsize=8,
        fontweight="bold",
        fontname="Arial",
    )
    plt.ylabel(
        "Median serum concentration of PFAS (ng/ml)", fontweight="bold", fontsize=8
    )
    plt.yticks(fontweight="bold", fontsize=8)

    ax = plt.gca()
    ax.spines["top"].set_linewidth(0)
    ax.spines["right"].set_linewidth(0)
    ax.spines["left"].set_linewidth(2)
    ax.spines["bottom"].set_linewidth(2)
    ax.set_ylim(0, 55)

    plt.tight_layout()
    plt.savefig(
        r"Figure 1\bar_chart_with_stacked_NHANES.png",
        dpi=300,
        transparent=True,
    )
    plt.show()

    # === Calculate and display percentages and sums for experimental data ===
    print("\n--- Experimental Data: PFAS Contribution per Year ---\n")
    grouped_df["Sum of PFAS"] = grouped_df[filtered_pfas_columns].sum(axis=1)
    for _, row in grouped_df.iterrows():
        year = int(row["Binned Year"])
        total = row["Sum of PFAS"]
        print(f"Year: {year}")
        print(f"  Total PFAS (ng/mL): {total:.2f}")
        for col in filtered_pfas_columns:
            value = row[col]
            percent = (value / total) * 100 if total != 0 else 0
            print(
                f"    {col.replace(' (ng/mL)', '')}: {value:.2f} ng/mL ({percent:.1f}%)"
            )
        print()

    # === NHANES Data: compute totals and percent contributions ===
    print("\n--- NHANES Data: PFAS Contribution per Year ---\n")
    for i, year in enumerate(nhanes_years):
        nhanes_total = nhanes_df.iloc[i][
            [
                col.replace(" (ng/mL)", "").replace(" ", "")
                for col in filtered_pfas_columns
            ]
        ].sum()
        print(f"Year: {year}")
        print(f"  Total PFAS (ng/mL): {nhanes_total:.2f}")
        for col in filtered_pfas_columns:
            nhanes_col = col.replace(" (ng/mL)", "").replace(" ", "")
            if nhanes_col not in nhanes_df.columns:
                continue
            value = nhanes_df.iloc[i][nhanes_col]
            percent = (value / nhanes_total) * 100 if nhanes_total != 0 else 0
            print(f"    {nhanes_col}: {value:.2f} ng/mL ({percent:.1f}%)")
        print()

    # === Export Experimental Data ===
    percent_exp_df = grouped_df[["Binned Year"]].copy()
    for col in filtered_pfas_columns:
        percent_exp_df[col.replace(" (ng/mL)", "") + " (%)"] = (
            grouped_df[col] / grouped_df["Sum of PFAS"] * 100
        )
        percent_exp_df[col.replace(" (ng/mL)", "") + " (ng/mL)"] = grouped_df[col]
    percent_exp_df["Total PFAS (ng/mL)"] = grouped_df["Sum of PFAS"]
    percent_exp_df.to_csv(r"Figure 1\Experimental_PFAS_Summary.csv", index=False)

    # === Export NHANES Data ===
    nhanes_export = pd.DataFrame({"Visit Date Year": nhanes_years})
    nhanes_totals = []
    for i in range(len(nhanes_df)):
        total = nhanes_df.iloc[i][
            [
                col.replace(" (ng/mL)", "").replace(" ", "")
                for col in filtered_pfas_columns
            ]
        ].sum()
        nhanes_totals.append(total)
        for col in filtered_pfas_columns:
            short_col = col.replace(" (ng/mL)", "").replace(" ", "")
            if short_col not in nhanes_df.columns:
                continue
            value = nhanes_df.iloc[i][short_col]
            nhanes_export.loc[i, short_col + " (ng/mL)"] = value
            nhanes_export.loc[i, short_col + " (%)"] = (
                (value / total * 100) if total != 0 else 0
            )
    nhanes_export["Total PFAS (ng/mL)"] = nhanes_totals
    nhanes_export.to_csv(r"Figure 1\NHANES_PFAS_Summary.csv", index=False)
    # === Compute median total PFAS: Experimental vs NHANES ===
    exp_median_total = grouped_df["Sum of PFAS"].median()
    nhanes_median_total = np.median(nhanes_totals)

    fold_change = (
        exp_median_total / nhanes_median_total if nhanes_median_total != 0 else np.nan
    )
    print("\n=== Summary Comparison ===")
    print(
        f"📈 Median experimental total PFAS across all years: {exp_median_total:.2f} ng/mL"
    )
    print(
        f"📉 Median NHANES total PFAS across all years: {nhanes_median_total:.2f} ng/mL"
    )
    print(f"➡️  Experimental is {fold_change:.2f}× higher than NHANES median.\n")

    # === Compute percentage drop from 2003–2004 to 2021 in experimental data ===
    try:
        val_2003 = grouped_df.loc[
            grouped_df["Binned Year"] == 2003, "Sum of PFAS"
        ].values[0]
        val_2021 = grouped_df.loc[
            grouped_df["Binned Year"] == 2021, "Sum of PFAS"
        ].values[0]
        percent_drop = (
            ((val_2003 - val_2021) / val_2003) * 100 if val_2003 != 0 else np.nan
        )
        print(f"📅 Experimental PFAS total in 2003–2004: {val_2003:.2f} ng/mL")
        print(f"📅 Experimental PFAS total in 2021: {val_2021:.2f} ng/mL")
        print(f"📉 2021 levels are {percent_drop:.1f}% lower than 2003–2004.\n")
    except IndexError:
        print("⚠️ Year 2003 or 2021 not found in experimental data.")


if __name__ == "__main__":
    main()
