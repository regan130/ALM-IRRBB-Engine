import numpy as np
import pandas as pd
from scipy.optimize import minimize

IRRBB_BUCKETS = [
    {"bucket": "Overnight", "min_y": 0.0, "max_y": 1 / 365, "mid_y": 0.5 / 365},
    {"bucket": "1D - 1M", "min_y": 1 / 365, "max_y": 1 / 12, "mid_y": 0.5 / 12},
    {"bucket": "1M - 3M", "min_y": 1 / 12, "max_y": 3 / 12, "mid_y": 2 / 12},
    {"bucket": "3M - 6M", "min_y": 3 / 12, "max_y": 6 / 12, "mid_y": 4.5 / 12},
    {"bucket": "6M - 9M", "min_y": 6 / 12, "max_y": 9 / 12, "mid_y": 7.5 / 12},
    {"bucket": "9M - 1Y", "min_y": 9 / 12, "max_y": 1.0, "mid_y": 10.5 / 12},
    {"bucket": "1Y - 1.5Y", "min_y": 1.0, "max_y": 1.5, "mid_y": 1.25},
    {"bucket": "1.5Y - 2Y", "min_y": 1.5, "max_y": 2.0, "mid_y": 1.75},
    {"bucket": "2Y - 3Y", "min_y": 2.0, "max_y": 3.0, "mid_y": 2.5},
    {"bucket": "3Y - 4Y", "min_y": 3.0, "max_y": 4.0, "mid_y": 3.5},
    {"bucket": "4Y - 5Y", "min_y": 4.0, "max_y": 5.0, "mid_y": 4.5},
    {"bucket": "5Y - 6Y", "min_y": 5.0, "max_y": 6.0, "mid_y": 5.5},
    {"bucket": "6Y - 7Y", "min_y": 6.0, "max_y": 7.0, "mid_y": 6.5},
    {"bucket": "7Y - 8Y", "min_y": 7.0, "max_y": 8.0, "mid_y": 7.5},
    {"bucket": "8Y - 9Y", "min_y": 8.0, "max_y": 9.0, "mid_y": 8.5},
    {"bucket": "9Y - 10Y", "min_y": 9.0, "max_y": 10.0, "mid_y": 9.5},
    {"bucket": "10Y - 15Y", "min_y": 10.0, "max_y": 15.0, "mid_y": 12.5},
    {"bucket": "15Y - 20Y", "min_y": 15.0, "max_y": 20.0, "mid_y": 17.5},
    {"bucket": "> 20Y", "min_y": 20.0, "max_y": 30.0, "mid_y": 25.0},
]


def nss_yield(t: np.ndarray, params: tuple) -> np.ndarray:
    """Zero-coupon yield (% p.a.) menggunakan model Nelson-Siegel-Svensson."""
    b0, b1, b2, b3, l1, l2 = params
    t = np.maximum(np.asarray(t, dtype=float), 1e-5)

    term1 = (1.0 - np.exp(-t / l1)) / (t / l1)
    term2 = term1 - np.exp(-t / l1)
    term3 = ((1.0 - np.exp(-t / l2)) / (t / l2)) - np.exp(-t / l2)

    return b0 + b1 * term1 + b2 * term2 + b3 * term3


def fit_nss_curve(tenors: np.ndarray, yields_pct: np.ndarray) -> tuple:
    """Kalibrasi parameter Nelson-Siegel-Svensson terhadap titik kurva pasar."""
    init_params = [7.0, -1.2, -0.4, 0.2, 1.5, 6.0]
    bounds = [
        (0.1, 20.0),
        (-15.0, 15.0),
        (-15.0, 15.0),
        (-15.0, 15.0),
        (0.1, 10.0),
        (0.5, 25.0),
    ]

    def loss_fn(p):
        pred = nss_yield(tenors, p)
        return np.mean((pred - yields_pct) ** 2)

    res = minimize(loss_fn, init_params, method="L-BFGS-B", bounds=bounds)
    return tuple(res.x)


def generate_shock_curves(
    curve_df: pd.DataFrame,
    parallel_bps: float = 400.0,
    short_bps: float = 500.0,
    long_bps: float = 300.0,
    x_decay: float = 4.0,
    floor_rate_pct: float = 0.0,
) -> tuple[pd.DataFrame, tuple]:
    """Menghasilkan kurva NSS baseline dan 6 Skenario Shock Basel III / SEOJK IRRBB."""
    params = fit_nss_curve(curve_df["tenor_years"].values, curve_df["market_yield_pct"].values)
    t = np.array([b["mid_y"] for b in IRRBB_BUCKETS], dtype=float)
    r_base = nss_yield(t, params)

    s_short = np.exp(-t / x_decay)
    s_long = 1.0 - s_short

    d_par = parallel_bps / 100.0
    d_sh = (short_bps / 100.0) * s_short
    d_lg = (long_bps / 100.0) * s_long

    d_steep = -0.65 * d_sh + 0.90 * d_lg
    d_flat = +0.80 * d_sh - 0.60 * d_lg

    df_shocks = pd.DataFrame({
        "bucket": [b["bucket"] for b in IRRBB_BUCKETS],
        "tenor_years": t,
        "Baseline": r_base,
        "1. Parallel Up (+400 bps)": np.maximum(floor_rate_pct, r_base + d_par),
        "2. Parallel Down (-400 bps)": np.maximum(floor_rate_pct, r_base - d_par),
        "3. Steepener": np.maximum(floor_rate_pct, r_base + d_steep),
        "4. Flattener": np.maximum(floor_rate_pct, r_base + d_flat),
        "5. Short Rate Up (+500 bps)": np.maximum(floor_rate_pct, r_base + d_sh),
        "6. Short Rate Down (-500 bps)": np.maximum(floor_rate_pct, r_base - d_sh),
    })
    return df_shocks, params
