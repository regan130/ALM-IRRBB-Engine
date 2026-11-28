import numpy as np
import pandas as pd
import statsmodels.api as sm


def fit_behavioral_models(hist_df: pd.DataFrame) -> dict:
    """
    Melatih model ekonometrika perilaku DPK (NMD) dan pelunasan kredit (CPR)
    menggunakan data historis suku bunga Indonesia.
    """
    # 1. Pass-Through Beta CASA (Tabungan & Giro) terhadap BI-Rate
    X_casa = sm.add_constant(hist_df["bi_rate_pct"])
    model_casa = sm.OLS(hist_df["casa_rate_pct"], X_casa).fit()
    beta_casa = float(model_casa.params["bi_rate_pct"])

    # 2. Pass-Through Beta Deposito Berjangka 3M terhadap Interbank 3M Rate
    X_td = sm.add_constant(hist_df["rate_3m_pct"])
    model_td = sm.OLS(hist_df["td_3m_rate_pct"], X_td).fit()
    beta_td = float(model_td.params["rate_3m_pct"])

    # 3. Estimasi Core Deposit Ratio (Saldo stabil minimum relatif terhadap saldo akhir)
    trend = np.linspace(hist_df["casa_balance_bn"].iloc[0], hist_df["casa_balance_bn"].iloc[-1], len(hist_df))
    rel_stability = hist_df["casa_balance_bn"] / trend
    core_casa_ratio = float(np.clip(np.percentile(rel_stability, 5) * 0.72, 0.55, 0.85))

    # 4. Model Sensitivitas Prepayment Kredit (CPR) terhadap Refinancing Incentive
    df_cpr = hist_df.copy()
    df_cpr["refi_incentive"] = np.maximum(0.0, 10.65 - df_cpr["sbn_5y_pct"])
    X_cpr = sm.add_constant(df_cpr["refi_incentive"])
    model_cpr = sm.OLS(df_cpr["cpr_annual_pct"], X_cpr).fit()

    cpr_base = float(model_cpr.params["const"])
    cpr_slope = float(model_cpr.params["refi_incentive"])

    return {
        "beta_casa": round(beta_casa, 4),
        "r2_casa": round(float(model_casa.rsquared), 4),
        "beta_td": round(beta_td, 4),
        "r2_td": round(float(model_td.rsquared), 4),
        "core_casa_ratio": round(core_casa_ratio, 4),
        "non_core_casa_ratio": round(1.0 - core_casa_ratio, 4),
        "cpr_base_pct": round(cpr_base, 4),
        "cpr_slope": round(cpr_slope, 4),
        "r2_cpr": round(float(model_cpr.rsquared), 4),
    }
