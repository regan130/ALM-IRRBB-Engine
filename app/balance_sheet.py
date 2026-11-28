import numpy as np
import pandas as pd
from app.yield_curve import IRRBB_BUCKETS


def map_balance_sheet_to_buckets(
    pos_df: pd.DataFrame,
    core_casa_ratio: float = 0.70,
    cpr_annual_pct: float = 6.5,
) -> pd.DataFrame:
    """
    Memetakan instrumen neraca Banking Book ke dalam 19 Repricing Time Buckets
    dengan penyesuaian Behavioral Core/Non-Core CASA dan Loan Prepayment (CPR).
    """
    buckets = [b["bucket"] for b in IRRBB_BUCKETS]
    mid_years = [b["mid_y"] for b in IRRBB_BUCKETS]

    w_liquid = np.array([0.45, 0.30, 0.15, 0.10] + [0.0] * 15)
    w_sbn = np.array([0.0, 0.02, 0.03, 0.05, 0.04, 0.06, 0.07, 0.08, 0.12, 0.12, 0.11, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01, 0.01])
    w_corp = np.array([0.05, 0.15, 0.25, 0.20, 0.10, 0.10, 0.05, 0.04, 0.03, 0.02, 0.01] + [0.0] * 8)

    prepay_boost = np.clip((cpr_annual_pct - 5.0) / 100.0, -0.03, 0.12)
    w_retail_base = np.array([0.01, 0.03, 0.05, 0.06, 0.05, 0.08, 0.10, 0.10, 0.14, 0.12, 0.10, 0.06, 0.04, 0.03, 0.02, 0.01] + [0.0] * 3)
    w_retail = w_retail_base.copy()
    w_retail[1:6] += prepay_boost / 5.0
    w_retail[8:13] -= prepay_boost / 5.0
    w_retail = np.maximum(w_retail, 0.0)
    w_retail /= w_retail.sum()

    non_core = 1.0 - core_casa_ratio
    w_casa = np.zeros(19)
    w_casa[0] = non_core * 0.60
    w_casa[1] = non_core * 0.40
    core_slots = np.array([0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.14, 0.12, 0.08])
    w_casa[2:11] = core_casa_ratio * (core_slots / core_slots.sum())

    w_td = np.array([0.05, 0.34, 0.28, 0.17, 0.09, 0.05, 0.01, 0.01] + [0.0] * 11)
    w_wholesale = np.array([0.02, 0.05, 0.08, 0.10, 0.08, 0.12, 0.10, 0.10, 0.12, 0.10, 0.08, 0.05] + [0.0] * 7)

    weight_map = {
        "AST-01": w_liquid,
        "AST-02": w_sbn,
        "AST-03": w_corp,
        "AST-04": w_retail,
        "LIA-01": w_casa,
        "LIA-02": w_td,
        "LIA-03": w_wholesale,
    }

    records = []
    for _, row in pos_df.iterrows():
        w = weight_map[row["position_id"]]
        for idx, b_name in enumerate(buckets):
            bal = row["nominal_bn"] * w[idx]
            if bal > 0:
                records.append({
                    "position_id": row["position_id"],
                    "side": row["side"],
                    "category": row["category"],
                    "instrument_name": row["instrument_name"],
                    "rate_type": row["rate_type"],
                    "hqla_level": row["hqla_level"],
                    "bucket_idx": idx,
                    "bucket": b_name,
                    "mid_years": mid_years[idx],
                    "balance_bn": round(bal, 2),
                    "coupon_pct": row["coupon_pct"],
                })

    return pd.DataFrame(records)


def compute_repricing_gap(mapped_bs: pd.DataFrame) -> pd.DataFrame:
    """Menghitung Repricing Gap, Cumulative Gap, dan RSA/RSL Ratio di 19 Buckets."""
    bucket_order = [b["bucket"] for b in IRRBB_BUCKETS]
    mid_map = {b["bucket"]: b["mid_y"] for b in IRRBB_BUCKETS}

    rsa = mapped_bs[mapped_bs["side"] == "Asset"].groupby("bucket")["balance_bn"].sum()
    rsl = mapped_bs[mapped_bs["side"] == "Liability"].groupby("bucket")["balance_bn"].sum()

    gap_df = pd.DataFrame({"bucket": bucket_order})
    gap_df["mid_years"] = gap_df["bucket"].map(mid_map)
    gap_df["RSA_bn"] = gap_df["bucket"].map(rsa).fillna(0.0)
    gap_df["RSL_bn"] = gap_df["bucket"].map(rsl).fillna(0.0)
    gap_df["Periodic_Gap_bn"] = gap_df["RSA_bn"] - gap_df["RSL_bn"]
    gap_df["Cumulative_Gap_bn"] = gap_df["Periodic_Gap_bn"].cumsum()
    gap_df["RSA_RSL_Ratio"] = np.where(gap_df["RSL_bn"] > 0, gap_df["RSA_bn"] / gap_df["RSL_bn"], np.nan)
    return gap_df
