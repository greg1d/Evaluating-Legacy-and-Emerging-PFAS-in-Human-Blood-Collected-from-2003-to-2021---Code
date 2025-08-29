import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import shapiro, zscore
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.multitest import multipletests

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")


def plot_log_residual_diagnostics(df, model):
    residuals = model.resid
    fitted = model.fittedvalues

    # Residuals vs Fitted Values
    plt.figure(figsize=(8, 5))
    plt.scatter(fitted, residuals, alpha=0.6)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Fitted Values")
    plt.ylabel("Residuals")
    plt.title("Residuals vs Fitted Values (Log Transformed)")
    plt.grid(True)
    plt.show()

    # Histogram of Residuals
    plt.figure(figsize=(8, 5))
    plt.hist(residuals, bins=30, color="blue", alpha=0.7)
    plt.xlabel("Residuals")
    plt.ylabel("Frequency")
    plt.title("Histogram of Residuals (Log Transformed)")
    plt.grid(True)
    plt.show()

    # Shapiro-Wilk Test for Normality
    stat, p = shapiro(residuals)
    print(f"Shapiro-Wilk Test for Normality: W={stat:.4f}, p={p:.4f}")

    # Breusch-Pagan Test for Heteroscedasticity
    _, p_value, _, _ = het_breuschpagan(residuals, model.model.exog)
    print(f"Breusch-Pagan Test for Heteroscedasticity: p={p_value:.4f}")


def apply_bh_correction(model):
    p_values = model.pvalues
    _, p_values_bh, _, _ = multipletests(p_values, method="fdr_bh")

    # Create a DataFrame to display coefficients, original p-values, and adjusted p-values
    results_df = pd.DataFrame(
        {
            "Coefficient": model.params,
            "Original P-Value": p_values,
            "BH-Adjusted P-Value": p_values_bh,
        }
    )
    print("\nModel Results with BH-Adjusted P-Values:\n")
    print(results_df)


def cross_validate_model(df, formula, groups_col, k=5):
    # Prepare for cross-validation
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    mse_scores = []

    for train_idx, test_idx in kf.split(df):
        # Split data into training and testing sets
        train_data = df.iloc[train_idx]
        test_data = df.iloc[test_idx]

        # Fit the model on the training set
        model_cv = sm.MixedLM.from_formula(
            formula, groups=groups_col, data=train_data
        ).fit()

        # Predict on the test set
        predictions = model_cv.predict(test_data)
        mse = mean_squared_error(test_data["Log_Sum_of_PFAS"], predictions)
        mse_scores.append(mse)

    # Report cross-validation results
    print("\nCross-Validation Results (Log-Transformed Model):")
    print(f"Mean MSE: {np.mean(mse_scores):.4f}")
    print(f"Standard Deviation of MSE: {np.std(mse_scores):.4f}")


def summarize_results(mse_mean, mse_std, shapiro_stat, shapiro_p, bp_p):
    print("\nModel Evaluation Metrics:\n")
    print("1. Cross-Validation Results (Log-Transformed Model):")
    print(f"   - Mean MSE: {mse_mean:.4f}")
    print(f"   - Standard Deviation of MSE: {mse_std:.4f}\n")
    print("2. Shapiro-Wilk Test for Residual Normality:")
    print(f"   - W-statistic: {shapiro_stat:.4f}")
    print(
        f"   - p-value: {shapiro_p:.4f} {'(Residuals are normal)' if shapiro_p > 0.05 else '(Residuals deviate from normality)'}\n"
    )
    print("3. Breusch-Pagan Test for Heteroscedasticity:")
    print(
        f"   - p-value: {bp_p:.4f} {'(No heteroscedasticity)' if bp_p > 0.05 else '(Heteroscedasticity detected)'}\n"
    )


def get_group_coefficients_with_ci(model):
    """
    Extract coefficients and 95% CIs for DX1 groups from a mixed model.
    HC is baseline (intercept).
    Returns a DataFrame with group names, estimates, and CIs.
    """
    params = model.params
    cov = model.cov_params()

    intercept = params["Intercept"]
    intercept_se = np.sqrt(cov.loc["Intercept", "Intercept"])
    z = 1.96  # 95% CI

    intercept_ci_lower = intercept - z * intercept_se
    intercept_ci_upper = intercept + z * intercept_se

    records = []

    # Add HC baseline (intercept)
    records.append(
        {
            "Group": "HC",
            "Estimate": intercept,
            "CI_lower": intercept_ci_lower,
            "CI_upper": intercept_ci_upper,
        }
    )

    # Extract DX1 coefficients (skip intercept)
    dx1_coefs = {k: v for k, v in params.items() if k.startswith("DX1")}

    for coef_name, coef_val in dx1_coefs.items():
        # Calculate combined estimate = intercept + coef
        var_intercept = cov.loc["Intercept", "Intercept"]
        var_coef = cov.loc[coef_name, coef_name]
        cov_intercept_coef = cov.loc["Intercept", coef_name]

        est = intercept + coef_val
        se = np.sqrt(var_intercept + var_coef + 2 * cov_intercept_coef)

        ci_lower = est - z * se
        ci_upper = est + z * se

        # Extract group name from coefficient label, e.g. 'DX1[T.ADM]' -> 'ADM'
        group_name = coef_name.split("[")[1].strip("T.]")

        records.append(
            {
                "Group": group_name,
                "Estimate": est,
                "CI_lower": ci_lower,
                "CI_upper": ci_upper,
            }
        )

    return pd.DataFrame(records)


def export_fold_change_results(model, output_csv_path="fold_change_vs_HC.csv"):
    """
    Generate a CSV file with fold-change estimates vs HC (baseline),
    including 95% confidence intervals.
    """

    # Get parameter estimates and covariance matrix
    params = model.params
    cov = model.cov_params()

    intercept = params["Intercept"]
    intercept_se = np.sqrt(cov.loc["Intercept", "Intercept"])
    z = 1.96  # for 95% CI

    # HC (baseline)
    records = []
    records.append(
        {
            "Group": "HC",
            "FoldChange": np.exp(intercept),
            "CI_lower": np.exp(intercept - z * intercept_se),
            "CI_upper": np.exp(intercept + z * intercept_se),
        }
    )

    # All DX1 group effects
    dx1_coefs = {k: v for k, v in params.items() if k.startswith("DX1")}

    for coef_name, coef_val in dx1_coefs.items():
        # Estimate = intercept + group effect
        var_intercept = cov.loc["Intercept", "Intercept"]
        var_coef = cov.loc[coef_name, coef_name]
        cov_ic = cov.loc["Intercept", coef_name]
        combined_se = np.sqrt(var_intercept + var_coef + 2 * cov_ic)

        est = intercept + coef_val
        group_name = coef_name.split("[")[-1].strip("T.]")

        records.append(
            {
                "Group": group_name,
                "FoldChange": np.exp(est),
                "CI_lower": np.exp(est - z * combined_se),
                "CI_upper": np.exp(est + z * combined_se),
            }
        )

    # Convert to DataFrame and save
    df_out = pd.DataFrame(records)
    df_out.to_csv(output_csv_path, index=False)
    print(f"\n✅ Fold-change results saved to: {output_csv_path}")
    return df_out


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
        "Trios#",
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

    # Load and preprocess
    df = pd.read_excel(file_path, usecols=columns_to_read)
    for column in columns_to_read[7:]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df.dropna(
        subset=[
            "Visit Date Year",
            "Participant Age",
            "GENDER",
            "RACE",
            "DX1",
            "Trios#",
        ],
        inplace=True,
    )
    df["GENDER"] = df["GENDER"].astype("category")

    # Filter PFAS columns with enough non-zero values
    pfas_columns = columns_to_read[7:]
    filtered_pfas_columns = [col for col in pfas_columns if (df[col] != 0).sum() >= 16]
    df["Sum_of_PFAS"] = df[filtered_pfas_columns].sum(axis=1)
    df["Log_Sum_of_PFAS"] = np.log(df["Sum_of_PFAS"] + 1)
    df["Year_Since_2003"] = df["Visit Date Year"] - 2003
    # === Z-score filtering (absolute z ≤ 2) ===
    df["zscore"] = zscore(df["Sum_of_PFAS"], nan_policy="omit")
    df = df[abs(df["zscore"]) <= 2].copy()

    # Collapse 'HC for ...' to just 'HC'
    df["DX1"] = df["DX1"].replace(
        {dx: "HC" for dx in df["DX1"].unique() if str(dx).startswith("HC for")}
    )
    other_levels = sorted([x for x in df["DX1"].unique() if x != "HC"])
    df["DX1"] = pd.Categorical(
        df["DX1"], categories=["HC"] + other_levels, ordered=True
    )

    print("DX1 levels after reordering:", df["DX1"].cat.categories)

    # Calculate exponential decay
    df["Exp_Decay"] = 63.73 * np.exp(-0.06 * df["Year_Since_2003"]) - 14.78

    # Fit model
    formula = (
        'Log_Sum_of_PFAS ~ Exp_Decay + Q("Participant Age") + C(GENDER) + RACE + DX1'
    )
    model = sm.MixedLM.from_formula(formula, groups="Trios#", data=df).fit()

    print("\nModel Summary with HC as reference:\n")
    print(model.summary())

    # === Get coefficients ===
    group_coefs_df = get_group_coefficients_with_ci(model)
    print("\nGroup Coefficients with 95% Confidence Intervals:\n")
    print(group_coefs_df)

    # === Compute relative fold change vs HC ===
    hc_estimate = group_coefs_df.loc[
        group_coefs_df["Group"] == "HC", "Estimate"
    ].values[0]
    group_coefs_df["Fold_Change_vs_HC"] = np.exp(
        group_coefs_df["Estimate"] - hc_estimate
    )
    group_coefs_df["Fold_CI_lower"] = np.exp(group_coefs_df["CI_lower"] - hc_estimate)
    group_coefs_df["Fold_CI_upper"] = np.exp(group_coefs_df["CI_upper"] - hc_estimate)

    print("\nFold Change vs HC with 95% CI:\n")
    print(
        group_coefs_df[["Group", "Fold_Change_vs_HC", "Fold_CI_lower", "Fold_CI_upper"]]
    )

    # === Plot (excluding HC itself) ===
    df_plot = group_coefs_df[group_coefs_df["Group"] != "HC"]

    plt.figure(figsize=(10, 6))
    plt.errorbar(
        df_plot["Group"],
        df_plot["Fold_Change_vs_HC"],
        yerr=[
            df_plot["Fold_Change_vs_HC"] - df_plot["Fold_CI_lower"],
            df_plot["Fold_CI_upper"] - df_plot["Fold_Change_vs_HC"],
        ],
        fmt="o",
        capsize=5,
        color="black",
    )
    plt.axhline(1, color="red", linestyle="--", label="HC Baseline")
    plt.ylabel("Fold Change vs HC (Adjusted PFAS Load)")
    plt.title("Relative PFAS Burden Compared to Healthy Controls")
    plt.xticks(rotation=45, ha="right")
    plt.grid(True, axis="y")
    plt.legend()
    plt.tight_layout()

    # === Other model assessments ===
    apply_bh_correction(model)
    plot_log_residual_diagnostics(df, model)
    cross_validate_model(df, formula, groups_col="Trios#")

    # === Gender count ===
    print(
        f"\nNumber of results for GENDER = FEMALE: {df[df['GENDER'] == 'FEMALE'].shape[0]}"
    )
    print(f"Number of results for GENDER = MALE: {df[df['GENDER'] == 'MALE'].shape[0]}")
    group_fc_df = export_fold_change_results(model)
    print("\nFold-change table:\n", group_fc_df)


if __name__ == "__main__":
    main()
