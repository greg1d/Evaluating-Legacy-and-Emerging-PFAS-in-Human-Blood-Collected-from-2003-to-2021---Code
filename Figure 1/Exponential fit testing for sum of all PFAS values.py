import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.optimize as sp


def main():
    # Define the path to the Excel file
    file_path = r"All abundance data, absolute quant, suspect screening, non target analysis.xlsx"

    # Define the columns to read
    columns_to_read = [
        "Visit Date Year",
        "DX1",
        "Participant Age",
        "GENDER",
        "RACE",
        "PFBS (ng/mL)",
        "8:2 FTS (ng/mL)",
        "PFHpA (ng/mL)",
        "N-MeFOSAA (ng/mL)",
        "N-EtFOSAA (ng/mL)",
        "PFOS (ng/mL)",
        "PFOA (ng/mL)",
        "PFHxS (ng/mL)",
        "PFNA (ng/mL)",
        "PFDA (ng/mL)",
    ]

    # Read the specified columns from the Excel file
    df = pd.read_excel(
        file_path, usecols=columns_to_read, sheet_name="All abundance data"
    )

    # Convert PFAS columns to numeric, forcing errors to NaN
    for column in columns_to_read[5:]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # List of PFAS columns
    pfas_columns = [
        "PFBS (ng/mL)",
        "8:2 FTS (ng/mL)",
        "PFHpA (ng/mL)",
        "N-MeFOSAA (ng/mL)",
        "N-EtFOSAA (ng/mL)",
        "PFOS (ng/mL)",
        "PFOA (ng/mL)",
        "PFHxS (ng/mL)",
        "PFNA (ng/mL)",
        "PFDA (ng/mL)",
    ]

    # Filter out PFAS columns with fewer than 16 non-zero values
    filtered_pfas_columns = [col for col in pfas_columns if (df[col] != 0).sum() >= 16]
    print(f"Filtered PFAS columns: {filtered_pfas_columns}")
    # Create a new column for the sum of the filtered PFAS columns
    df["Sum of PFAS"] = df[filtered_pfas_columns].sum(axis=1)

    # Create a new column for binned years
    df["Binned Year"] = (df["Visit Date Year"] // 2) * 2

    # Group by 'Binned Year' and calculate the median for each PFAS column and the sum column
    grouped_df = (
        df.groupby("Binned Year")[filtered_pfas_columns + ["Sum of PFAS"]]
        .median()
        .reset_index()
    )

    # Define the exponential decay function
    def exp_decay(t, A, K, C):
        return A * np.exp(K * t) + C

    # Extract the binned year and median PFAS concentration for the sum column
    t = grouped_df["Binned Year"].to_numpy() - 2003  # Adjust the year
    y = grouped_df["Sum of PFAS"].to_numpy()

    # Fit the exponential decay model to the median values
    initial_params = [70.61, -0.05, -19.98]
    popt, pcov = sp.curve_fit(exp_decay, t, y, p0=initial_params)
    y_fit = exp_decay(t, *popt)

    # Calculate R^2 value
    residuals = y - y_fit
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - (ss_res / ss_tot)

    # Plotting
    plt.figure(figsize=(3, 5.34))
    n_groups = len(grouped_df)
    bar_width = 0.45
    ind = np.arange(n_groups)
    width = 0.17

    # Custom colors for each chemical
    colors = plt.cm.tab20(np.linspace(0, 1, len(filtered_pfas_columns)))  # type: ignore

    # Plotting the stacked bar chart for the sum of PFAS
    bottom = np.zeros(len(grouped_df))
    for col, color in zip(filtered_pfas_columns, colors):
        bars = plt.bar(
            ind,
            grouped_df[col],
            bottom=bottom,
            color=color,
            edgecolor="black",
            label=col,
        )
        bottom += grouped_df[col]

    # Plot the fitted exponential decay curve
    plt.plot(
        ind,
        y_fit,
        "k--",
        label=f"Fit: $y = {popt[0]:.2f}e^{{{popt[1]:.2f}t}} + {popt[2]:.2f}$\n$R^2 = {r_squared:.2f}$",
    )
    print(
        f"Fitted parameters: A={popt[0]:.2f}, K={popt[1]:.2f}, C={popt[2]:.2f}"
        + f"\n$R^2 = {r_squared:.2f}$"
    )
    # Adding labels and title
    plt.xticks(
        ind,
        [f"{2003 + 2 * i}-{2004 + 2 * i}" for i in range(len(t))],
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

    # Remove top and right spines
    ax = plt.gca()
    ax.spines["top"].set_linewidth(0)
    ax.spines["right"].set_linewidth(0)
    ax.set_ylim(0, 65)
    # Increase line width of left and bottom spines
    ax.spines["left"].set_linewidth(2)
    ax.spines["bottom"].set_linewidth(2)

    # Add legend
    plt.tight_layout()
    plt.savefig(
        r"bar chart.png",
        format="png",
        dpi=300,
        transparent=True,
    )  # Adjust dpi for higher resolution as needed
    plt.show()


def model_func(t, A, K, C):
    return A * np.exp(K * t) + C


def fit_exp_nonlinear(t, y):
    # Provide initial parameter estimates: A, K, C
    initial_params = [30, -0.15, 4]
    opt_parms, parm_cov = sp.optimize.curve_fit(
        model_func, t, y, p0=initial_params, maxfev=5000
    )  # type: ignore
    A, K, C = opt_parms
    print(A, K, C)
    return A, K, C


if __name__ == "__main__":
    main()
