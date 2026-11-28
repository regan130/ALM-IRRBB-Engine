import numpy as np
import pandas as pd

SCENARIO_COLUMNS = [
    "1. Parallel Up (+400 bps)",
    "2. Parallel Down (-400 bps)",
    "3. Steepener",
    "4. Flattener",
    "5. Short Rate Up (+500 bps)",
    "6. Short Rate Down (-500 bps)",
]


def _interp_rate_dec(t: np.ndarray, curve_t: np.ndarray, curve_r_pct: np.ndarray) -> np.ndarray:
    """Interpolasi kurva zero-coupon (% -> desimal) pada tenor t (tahun)."""
    return np.interp(t, curve_t, curve_r_pct) / 100.0


def _cashflow_pv_and_duration(
    principal: float,
    coupon_pct: float,
    maturity_y: float,
    curve_t: np.ndarray,
    curve_r_pct: np.ndarray,
) -> tuple[float, float]:
    """
    Menghitung Present Value (PV) dan Modified Duration (tahun) untuk sebuah posisi
    dengan arus kas kupon tahunan dan pelunasan pokok pada maturity_y.
    """
    c = coupon_pct / 100.0
    if maturity_y <= 1.0:
        t_arr = np.array([max(maturity_y, 1.0 / 365.0)])
        cf_arr = np.array([principal * (1.0 + c * maturity_y)])
    else:
        n_full = int(np.floor(maturity_y))
        rem = maturity_y - n_full
        if rem > 1e-6:
            t_arr = np.concatenate([np.arange(1, n_full + 1, dtype=float), [maturity_y]])
            cf_arr = np.full(len(t_arr), principal * c, dtype=float)
            cf_arr[-1] = principal * (1.0 + c * rem)
        else:
            t_arr = np.arange(1, n_full + 1, dtype=float)
            cf_arr = np.full(len(t_arr), principal * c, dtype=float)
            cf_arr[-1] += principal

    r_arr = _interp_rate_dec(t_arr, curve_t, curve_r_pct)
    df_arr = (1.0 + r_arr) ** (-t_arr)
    pv_arr = cf_arr * df_arr
    pv_total = float(np.sum(pv_arr))

    if pv_total <= 0.0:
        return 0.0, 0.0

    # Modified duration berbasis sensitivitas faktor diskonto per arus kas
    mod_dur = float(np.sum((t_arr / (1.0 + r_arr)) * pv_arr) / pv_total)
    return pv_total, mod_dur


def price_pay_fixed_irs(
    notional_bn: float,
    tenor_years: float,
    curve_t: np.ndarray,
    base_r_pct: np.ndarray,
    shock_r_pct: np.ndarray,
) -> tuple[float, float, float]:
    """
    Menghitung nilai Mark-to-Market (PV) dari Interest Rate Swap (IRS) Pay-Fixed / Receive-Floating
    pada skenario shock, beserta par swap rate (%) dan selisih Modified Duration (fixed - float).

    Pada kurva Baseline, par swap rate dikalibrasi sehingga PV_IRS_Baseline = 0.
    Saat suku bunga naik, nilai PV kaki Pay-Fixed turun -> nilai bersih IRS menjadi positif (+),
    sehingga meredam penurunan EVE pada bank dengan Duration Gap positif.
    """
    if notional_bn <= 0.0 or tenor_years <= 0.0:
        return 0.0, 0.0, 0.0

    n_periods = max(1, int(round(tenor_years)))
    pay_times = np.arange(1, n_periods + 1, dtype=float)

    r_base = _interp_rate_dec(pay_times, curve_t, base_r_pct)
    df_base = (1.0 + r_base) ** (-pay_times)
    annuity_base = float(np.sum(df_base))
    par_rate = (1.0 - float(df_base[-1])) / annuity_base if annuity_base > 0 else 0.0

    # Nilai kaki Pay-Fixed pada kurva shock
    r_shock = _interp_rate_dec(pay_times, curve_t, shock_r_pct)
    df_shock = (1.0 + r_shock) ** (-pay_times)
    cf_fixed = np.full(n_periods, notional_bn * par_rate, dtype=float)
    cf_fixed[-1] += notional_bn
    pv_fixed_shock = float(np.sum(cf_fixed * df_shock))

    # Nilai kaki Receive-Floating (repricing 3M)
    t_float = np.array([0.25])
    r_float_base = float(_interp_rate_dec(t_float, curve_t, base_r_pct)[0])
    r_float_shock = float(_interp_rate_dec(t_float, curve_t, shock_r_pct)[0])
    pv_float_shock = notional_bn * (1.0 + r_float_base * 0.25) / ((1.0 + r_float_shock) ** 0.25)

    pv_irs_shock = pv_float_shock - pv_fixed_shock

    # Modified Duration kaki Fixed vs Floating pada kurva Baseline
    pv_fixed_base_arr = cf_fixed * df_base
    pv_fixed_base = float(np.sum(pv_fixed_base_arr))
    dur_fixed = (
        float(np.sum((pay_times / (1.0 + r_base)) * pv_fixed_base_arr) / pv_fixed_base)
        if pv_fixed_base > 0
        else 0.0
    )
    dur_float = 0.25 / (1.0 + r_float_base)
    net_swap_dur = dur_fixed - dur_float

    return pv_irs_shock, par_rate * 100.0, net_swap_dur


def compute_duration_metrics(
    mapped_bs: pd.DataFrame,
    shock_curves_df: pd.DataFrame,
    irs_notional_bn: float = 0.0,
    irs_tenor_years: float = 5.0,
) -> dict:
    """
    Menghitung Present Value & Modified Duration portofolio Aset (D_A), Liabilitas (D_L),
    serta Leverage-Adjusted Duration Gap (sebelum dan sesudah IRS Hedging).
    """
    curve_t = shock_curves_df["tenor_years"].values
    base_r_pct = shock_curves_df["Baseline"].values

    asset_pv_sum, asset_pv_dur = 0.0, 0.0
    liab_pv_sum, liab_pv_dur = 0.0, 0.0
    sbn_pv_sum, sbn_pv_dur = 0.0, 0.0

    for _, row in mapped_bs.iterrows():
        pv, mod_dur = _cashflow_pv_and_duration(
            principal=float(row["balance_bn"]),
            coupon_pct=float(row["coupon_pct"]),
            maturity_y=float(row["mid_years"]),
            curve_t=curve_t,
            curve_r_pct=base_r_pct,
        )
        if row["side"] == "Asset":
            asset_pv_sum += pv
            asset_pv_dur += pv * mod_dur
            if row["position_id"] == "AST-02":
                sbn_pv_sum += pv
                sbn_pv_dur += pv * mod_dur
        else:
            liab_pv_sum += pv
            liab_pv_dur += pv * mod_dur

    dur_assets = asset_pv_dur / asset_pv_sum if asset_pv_sum > 0 else 0.0
    dur_liabilities = liab_pv_dur / liab_pv_sum if liab_pv_sum > 0 else 0.0
    dur_sbn = sbn_pv_dur / sbn_pv_sum if sbn_pv_sum > 0 else 4.5
    leverage_ratio = liab_pv_sum / asset_pv_sum if asset_pv_sum > 0 else 0.0

    duration_gap_unhedged = dur_assets - leverage_ratio * dur_liabilities

    _, par_swap_rate_pct, net_swap_dur = price_pay_fixed_irs(
        notional_bn=irs_notional_bn,
        tenor_years=irs_tenor_years,
        curve_t=curve_t,
        base_r_pct=base_r_pct,
        shock_r_pct=base_r_pct,
    )
    hedge_dur_impact = (irs_notional_bn / asset_pv_sum) * net_swap_dur if asset_pv_sum > 0 else 0.0
    duration_gap_hedged = duration_gap_unhedged - hedge_dur_impact

    return {
        "pv_assets_bn": round(asset_pv_sum, 2),
        "pv_liabilities_bn": round(liab_pv_sum, 2),
        "eve_baseline_bn": round(asset_pv_sum - liab_pv_sum, 2),
        "duration_assets_y": round(dur_assets, 4),
        "duration_liabilities_y": round(dur_liabilities, 4),
        "duration_sbn_y": round(dur_sbn, 4),
        "leverage_ratio": round(leverage_ratio, 4),
        "duration_gap_unhedged_y": round(duration_gap_unhedged, 4),
        "duration_gap_hedged_y": round(duration_gap_hedged, 4),
        "irs_par_rate_pct": round(par_swap_rate_pct, 4),
        "irs_net_duration_y": round(net_swap_dur, 4),
    }


def _evaluate_eve_for_curve(
    mapped_bs: pd.DataFrame,
    curve_t: np.ndarray,
    curve_r_pct: np.ndarray,
) -> tuple[float, float, float]:
    """Menghitung PV Aset, PV Liabilitas, dan EVE untuk satu kurva suku bunga."""
    pv_assets = 0.0
    pv_liabs = 0.0
    for _, row in mapped_bs.iterrows():
        pv, _ = _cashflow_pv_and_duration(
            principal=float(row["balance_bn"]),
            coupon_pct=float(row["coupon_pct"]),
            maturity_y=float(row["mid_years"]),
            curve_t=curve_t,
            curve_r_pct=curve_r_pct,
        )
        if row["side"] == "Asset":
            pv_assets += pv
        else:
            pv_liabs += pv
    return pv_assets, pv_liabs, pv_assets - pv_liabs


def compute_irrbb_scenarios(
    mapped_bs: pd.DataFrame,
    shock_curves_df: pd.DataFrame,
    behav_params: dict,
    meta: dict,
    irs_notional_bn: float = 0.0,
    irs_tenor_years: float = 5.0,
    extra_bi_shock_bps: float = 0.0,
) -> pd.DataFrame:
    """
    Menghitung matriks stress test IRRBB lengkap (ΔEVE & ΔNII 12 Bulan) pada 6 Skenario
    standar Basel III / SEOJK, baik sebelum (Unhedged) maupun sesudah IRS Hedging (Hedged).
    """
    curve_t = shock_curves_df["tenor_years"].values
    base_r_pct = shock_curves_df["Baseline"].values

    tier1_bn = float(meta["tier1_capital_bn"])
    ann_nii_bn = float(meta["annualized_nii_bn"])
    ojk_limit_pct = float(meta.get("ojk_eve_limit_pct", 15.0))

    beta_casa = float(behav_params["beta_casa"])
    beta_td = float(behav_params["beta_td"])

    _, _, eve_base = _evaluate_eve_for_curve(mapped_bs, curve_t, base_r_pct)

    # Peta bucket -> indeks untuk lookup Δr cepat pada kalkulasi ΔNII
    bucket_to_idx = {b: i for i, b in enumerate(shock_curves_df["bucket"].values)}
    idx_3m = bucket_to_idx.get("1M - 3M", 2)

    # Subset posisi yang mengalami repricing dalam horizon 12 bulan (mid_years <= 1.0)
    short_bs = mapped_bs[mapped_bs["mid_years"] <= 1.0].copy()
    short_bs["time_rem"] = 1.0 - short_bs["mid_years"]

    def _pass_through(pos_id: str) -> float:
        if pos_id == "LIA-01":
            return beta_casa
        if pos_id == "LIA-02":
            return beta_td
        return 1.0

    short_bs["beta"] = short_bs["position_id"].map(_pass_through)
    short_bs["sign"] = np.where(short_bs["side"] == "Asset", 1.0, -1.0)
    short_bs["curve_idx"] = short_bs["bucket"].map(bucket_to_idx)

    rows = []
    extra_shift_pct = extra_bi_shock_bps / 100.0

    for scen in SCENARIO_COLUMNS:
        shock_r_pct = np.maximum(0.0, shock_curves_df[scen].values + extra_shift_pct)

        # 1. EVE Unhedged
        _, _, eve_shock_unhedged = _evaluate_eve_for_curve(mapped_bs, curve_t, shock_r_pct)
        delta_eve_unhedged = eve_shock_unhedged - eve_base
        delta_eve_pct_unhedged = (delta_eve_unhedged / tier1_bn) * 100.0

        # 2. IRS Hedge Valuation
        pv_irs, _, _ = price_pay_fixed_irs(
            notional_bn=irs_notional_bn,
            tenor_years=irs_tenor_years,
            curve_t=curve_t,
            base_r_pct=base_r_pct,
            shock_r_pct=shock_r_pct,
        )
        eve_shock_hedged = eve_shock_unhedged + pv_irs
        delta_eve_hedged = eve_shock_hedged - eve_base
        delta_eve_pct_hedged = (delta_eve_hedged / tier1_bn) * 100.0

        # 3. ΔNII 12 Bulan (Unhedged & Hedged)
        delta_r_dec = (shock_r_pct - base_r_pct) / 100.0
        row_dr = delta_r_dec[short_bs["curve_idx"].values]
        delta_nii_unhedged = float(
            np.sum(short_bs["sign"].values * short_bs["balance_bn"].values * row_dr * short_bs["time_rem"].values * short_bs["beta"].values)
        )

        # Dampak NII 12M dari Pay-Fixed / Receive-Floating IRS (kaki floating repricing per 3M)
        irs_nii_impact = irs_notional_bn * float(delta_r_dec[idx_3m]) * (1.0 - 2.0 / 12.0)
        delta_nii_hedged = delta_nii_unhedged + irs_nii_impact

        eve_loss_pct_unhedged = max(0.0, -delta_eve_pct_unhedged)
        eve_loss_pct_hedged = max(0.0, -delta_eve_pct_hedged)

        rows.append({
            "Scenario": scen,
            "EVE_Baseline_bn": round(eve_base, 2),
            "EVE_Shock_Unhedged_bn": round(eve_shock_unhedged, 2),
            "Delta_EVE_Unhedged_bn": round(delta_eve_unhedged, 2),
            "Delta_EVE_Pct_Tier1_Unhedged": round(delta_eve_pct_unhedged, 2),
            "OJK_Compliant_Unhedged": eve_loss_pct_unhedged <= ojk_limit_pct,
            "IRS_MTM_bn": round(pv_irs, 2),
            "EVE_Shock_Hedged_bn": round(eve_shock_hedged, 2),
            "Delta_EVE_Hedged_bn": round(delta_eve_hedged, 2),
            "Delta_EVE_Pct_Tier1_Hedged": round(delta_eve_pct_hedged, 2),
            "OJK_Compliant_Hedged": eve_loss_pct_hedged <= ojk_limit_pct,
            "Delta_NII_Unhedged_bn": round(delta_nii_unhedged, 2),
            "Delta_NII_Pct_Unhedged": round((delta_nii_unhedged / ann_nii_bn) * 100.0, 2),
            "Delta_NII_Hedged_bn": round(delta_nii_hedged, 2),
            "Delta_NII_Pct_Hedged": round((delta_nii_hedged / ann_nii_bn) * 100.0, 2),
        })

    return pd.DataFrame(rows)


def compute_lcr_stress(
    pos_df: pd.DataFrame,
    mapped_bs: pd.DataFrame,
    meta: dict,
    core_casa_ratio: float = 0.6592,
    sbn_duration_y: float = 4.5,
    extra_bi_shock_bps: float = 0.0,
    runoff_multiplier: float = 1.0,
) -> dict:
    """
    Menghitung estimasi Liquidity Coverage Ratio (LCR) 30 hari berbasis standar Basel III / POJK
    dengan simulasi stress test (kenaikan BI-Rate menekan nilai pasar SBN & lonjakan deposit run-off).
    """
    pos_map = pos_df.set_index("position_id")["nominal_bn"].to_dict()

    cash_bi = float(pos_map.get("AST-01", 0.0))
    sbn_nom = float(pos_map.get("AST-02", 0.0))
    casa_nom = float(pos_map.get("LIA-01", 0.0))
    td_nom = float(pos_map.get("LIA-02", 0.0))
    wholesale_nom = float(pos_map.get("LIA-03", 0.0))
    unused_comm = float(meta.get("unused_loan_commitments_bn", 0.0))

    # 1. HQLA Level 1 (Kas & Penempatan BI haircut 0%; SBN disesuaikan MTM terhadap shock suku bunga)
    rate_shock_dec = extra_bi_shock_bps / 10_000.0
    sbn_mtm_factor = float(np.clip(1.0 - sbn_duration_y * rate_shock_dec, 0.50, 1.25))
    sbn_hqla = sbn_nom * sbn_mtm_factor
    total_hqla = cash_bi + sbn_hqla

    # 2. 30-Day Cash Outflows (dikalibrasi dengan runoff_multiplier)
    casa_core_outflow = casa_nom * core_casa_ratio * 0.05 * runoff_multiplier
    casa_noncore_outflow = casa_nom * (1.0 - core_casa_ratio) * 0.15 * runoff_multiplier

    # Deposito & Wholesale jatuh tempo <= 30 hari (bucket_idx 0 & 1)
    td_30d = float(
        mapped_bs[(mapped_bs["position_id"] == "LIA-02") & (mapped_bs["bucket_idx"].isin([0, 1]))]["balance_bn"].sum()
    )
    ws_30d = float(
        mapped_bs[(mapped_bs["position_id"] == "LIA-03") & (mapped_bs["bucket_idx"].isin([0, 1]))]["balance_bn"].sum()
    )
    td_outflow = td_30d * 0.25 * runoff_multiplier
    wholesale_outflow = ws_30d * 0.75 * runoff_multiplier
    commitment_outflow = unused_comm * 0.10 * min(runoff_multiplier, 1.5)

    total_outflows = (
        casa_core_outflow
        + casa_noncore_outflow
        + td_outflow
        + wholesale_outflow
        + commitment_outflow
    )

    # 3. 30-Day Cash Inflows (kredit jatuh tempo <= 30 hari, faktor 50%, cap 75% dari total outflows)
    loans_30d = float(
        mapped_bs[
            (mapped_bs["position_id"].isin(["AST-03", "AST-04"]))
            & (mapped_bs["bucket_idx"].isin([0, 1]))
        ]["balance_bn"].sum()
    )
    raw_inflows = loans_30d * 0.50
    capped_inflows = min(raw_inflows, 0.75 * total_outflows)
    net_cash_outflows = max(total_outflows - capped_inflows, 0.25 * total_outflows)

    lcr_pct = (total_hqla / net_cash_outflows) * 100.0 if net_cash_outflows > 0 else np.nan

    breakdown_df = pd.DataFrame([
        {"Component": "HQLA L1 — Kas & Penempatan BI", "Category": "HQLA", "Amount_bn": round(cash_bi, 2)},
        {"Component": "HQLA L1 — SBN (MTM Adjusted)", "Category": "HQLA", "Amount_bn": round(sbn_hqla, 2)},
        {"Component": "Outflow — Core CASA (5% x Stress)", "Category": "Cash Outflow", "Amount_bn": round(casa_core_outflow, 2)},
        {"Component": "Outflow — Non-Core CASA (15% x Stress)", "Category": "Cash Outflow", "Amount_bn": round(casa_noncore_outflow, 2)},
        {"Component": "Outflow — Time Deposit <=30D (25% x Stress)", "Category": "Cash Outflow", "Amount_bn": round(td_outflow, 2)},
        {"Component": "Outflow — Wholesale <=30D (75% x Stress)", "Category": "Cash Outflow", "Amount_bn": round(wholesale_outflow, 2)},
        {"Component": "Outflow — Unused Commitments (10%)", "Category": "Cash Outflow", "Amount_bn": round(commitment_outflow, 2)},
        {"Component": "Inflow — Maturing Loans <=30D (50%, Capped)", "Category": "Cash Inflow", "Amount_bn": round(capped_inflows, 2)},
    ])

    return {
        "cash_bi_hqla_bn": round(cash_bi, 2),
        "sbn_hqla_bn": round(sbn_hqla, 2),
        "sbn_mtm_factor": round(sbn_mtm_factor, 4),
        "total_hqla_bn": round(total_hqla, 2),
        "total_outflows_bn": round(total_outflows, 2),
        "capped_inflows_bn": round(capped_inflows, 2),
        "net_cash_outflows_bn": round(net_cash_outflows, 2),
        "lcr_pct": round(lcr_pct, 2),
        "lcr_compliant": bool(lcr_pct >= 100.0),
        "breakdown_df": breakdown_df,
    }


def recommend_irs_notional(
    mapped_bs: pd.DataFrame,
    shock_curves_df: pd.DataFrame,
    behav_params: dict,
    meta: dict,
    irs_tenor_years: float = 5.0,
    target_max_loss_pct: float = 12.0,
    extra_bi_shock_bps: float = 0.0,
) -> dict:
    """
    Mencari estimasi nilai nosional Pay-Fixed IRS minimum (Rp Miliar) agar
    Worst-Case ΔEVE Loss berada di bawah target_max_loss_pct (% Tier 1).
    """
    base_res = compute_irrbb_scenarios(
        mapped_bs, shock_curves_df, behav_params, meta,
        irs_notional_bn=0.0, irs_tenor_years=irs_tenor_years,
        extra_bi_shock_bps=extra_bi_shock_bps,
    )
    worst_idx = base_res["Delta_EVE_Pct_Tier1_Unhedged"].idxmin()
    worst_loss_pct = max(0.0, -float(base_res.loc[worst_idx, "Delta_EVE_Pct_Tier1_Unhedged"]))
    worst_scen = str(base_res.loc[worst_idx, "Scenario"])

    if worst_loss_pct <= target_max_loss_pct:
        return {
            "needs_hedge": False,
            "recommended_notional_bn": 0.0,
            "worst_scenario": worst_scen,
            "unhedged_worst_loss_pct": round(worst_loss_pct, 2),
            "hedged_worst_loss_pct": round(worst_loss_pct, 2),
        }

    # Evaluasi sensitivitas linier IRS per Rp 100 Triliun (100,000 Miliar)
    probe_notional = 100_000.0
    probe_res = compute_irrbb_scenarios(
        mapped_bs, shock_curves_df, behav_params, meta,
        irs_notional_bn=probe_notional, irs_tenor_years=irs_tenor_years,
        extra_bi_shock_bps=extra_bi_shock_bps,
    )
    new_pct_at_worst = float(probe_res.loc[worst_idx, "Delta_EVE_Pct_Tier1_Hedged"])
    old_pct_at_worst = float(base_res.loc[worst_idx, "Delta_EVE_Pct_Tier1_Unhedged"])
    gain_per_100t = new_pct_at_worst - old_pct_at_worst

    if gain_per_100t <= 0.0:
        return {
            "needs_hedge": True,
            "recommended_notional_bn": 0.0,
            "worst_scenario": worst_scen,
            "unhedged_worst_loss_pct": round(worst_loss_pct, 2),
            "hedged_worst_loss_pct": round(worst_loss_pct, 2),
        }

    needed_gain = worst_loss_pct - target_max_loss_pct
    rec_notional = min(500_000.0, round((needed_gain / gain_per_100t) * probe_notional, -3))

    final_res = compute_irrbb_scenarios(
        mapped_bs, shock_curves_df, behav_params, meta,
        irs_notional_bn=rec_notional, irs_tenor_years=irs_tenor_years,
        extra_bi_shock_bps=extra_bi_shock_bps,
    )
    hedged_worst_loss = max(0.0, -float(final_res["Delta_EVE_Pct_Tier1_Hedged"].min()))

    return {
        "needs_hedge": True,
        "recommended_notional_bn": rec_notional,
        "worst_scenario": worst_scen,
        "unhedged_worst_loss_pct": round(worst_loss_pct, 2),
        "hedged_worst_loss_pct": round(hedged_worst_loss, 2),
    }
