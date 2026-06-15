
# ============================================================
# AMD-ONLY AI GPU + EPYC DATACENTER BUY SYSTEM
# Version: AI-GPU-adoption-adjusted PEG + ROCm / EPYC / Customer Breadth Driver Score
#
# - Only holding: AMD
# - Cash buy only by default
# - No stock pool / No hedge / No auto order
# - MA50 + MA200 balanced trend system
# - PE valuation scale tuned for high-growth but lower-moat-than-NVDA profile
# - AI-GPU-adoption-adjusted normalized PEG valuation scale
# - AMD-specific driver score:
#   1) Instinct MI-series AI GPU revenue/adoption
#   2) ROCm / CUDA gap and software ecosystem
#   3) EPYC server CPU / data center strength
#   4) hyperscaler customer breadth
#   5) gross margin / FCF improvement
#   6) client / gaming / semi-custom drag
#   7) supply-chain / execution / competition pressure
# - Macro dashboard via yfinance only: no pandas_datareader / no FRED dependency
# - Output only BUY / HOLD
#
# AMD is NOT NVDA. The main question is not only "AI demand strong?".
# The real question is whether AMD can convert AI demand into durable share gains
# without sacrificing gross margin, while ROCm/customer adoption narrows the platform gap.
# ============================================================

from __future__ import annotations

import warnings
from datetime import datetime
from typing import Any, Dict

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf

pd.set_option("display.max_columns", 160)
pd.set_option("display.width", 220)

CORE_TICKER = "AMD"
BENCH_TICKER = "SMH"

EQUITY_USD = 32810.43
FREE_CASH_USD = 498.18
HAIRCUT = 1.00

AMD_SHARES = 0.0
AMD_AVG_COST = 0.0

DEFAULT_START = "2020-01-18"
DEFAULT_END = datetime.today().strftime("%Y-%m-%d")

ALLOW_FRACTIONAL = False
FRACTIONAL_DP = 3
MIN_TRADE_USD = 2.0
MAX_DAILY_CASH_USE_FRAC = 1.00

ALLOW_MARGIN_BUY = False
MAX_MANUAL_GROSS_LEVERAGE = 1.20

SIGMA_TARGET = 0.12
DD_WALLS = [
    (-0.45, 0.45),
    (-0.32, 0.70),
    (-0.20, 1.00),
]
DATA_UNSTABLE_MAX_LEV = 0.50

# ============================================================
# AMD MANUAL DRIVER INPUTS
# ============================================================
AMD_MANUAL = {
    # AI GPU / Instinct：AMD 這輪最重要的 upside，但它不是自然壟斷。
    # 例：0.80 = AI GPU revenue YoY +80%；0.20 = AI GPU revenue mix 20%。
    "AI_GPU_REVENUE_GROWTH_YOY": np.nan,
    "AI_GPU_REVENUE_MIX": np.nan,
    "DATA_CENTER_REVENUE_GROWTH_YOY": np.nan,
    "DATA_CENTER_GUIDANCE_SURPRISE": np.nan,  # +0.05 = guidance 高於預期 5%

    # MI-series adoption：MI300/MI325/MI350/MI400 與 rack scale roadmap。
    "MI_SERIES_ADOPTION_SCORE": 0.0,       # +1 = customer wins / ramp 上修；-1 = delay / weak demand
    "CLOUD_CUSTOMER_BREADTH_SCORE": 0.0,   # +1 = MSFT/META/ORCL/others 多客戶；-1 = concentrated or losing share
    "CUSTOMER_QUALIFICATION_SCORE": 0.0,   # +1 = qualification expanding；-1 = qualification loss / deferred

    # ROCm / software ecosystem：AMD 打 NVDA 最難的地方。
    "ROCM_CUDA_GAP_SCORE": 0.0,            # +1 = ROCm gap closing；-1 = software gap widening
    "SOFTWARE_ECOSYSTEM_SCORE": 0.0,       # +1 = PyTorch/enterprise tooling/platform maturity improving

    # EPYC / CPU：AMD Data Center 不只 GPU；EPYC 是較穩的底盤。
    "EPYC_SERVER_CPU_SCORE": 0.0,          # +1 = share gain / ASP / Turin/next-gen strong；-1 = Intel share regain

    # Client / Gaming / Semi-custom：會拖累整體估值與 sentiment。
    "CLIENT_PC_RECOVERY_SCORE": 0.0,       # +1 = PC cycle recovery / AI PC pull；-1 = weak client
    "GAMING_SEMICUSTOM_DRAG_SCORE": 0.0,   # +1 = drag easing；-1 = console/gaming decline worse

    # Margin / execution / competition。
    "GROSS_MARGIN_IMPROVEMENT_SCORE": 0.0, # +1 = GM expansion ahead；-1 = AI GPU ramp dilutive / pricing pressure
    "SUPPLY_CHAIN_EXECUTION_SCORE": 0.0,   # +1 = CoWoS/HBM supply secured；-1 = bottleneck / execution issues
    "COMPETITION_PRESSURE_SCORE": 0.0,     # +1 = competition risk easing；-1 = NVDA/AVGO/custom ASIC pressure severe
    "CHINA_EXPORT_RISK_SCORE": 0.0,        # +1 = risk easing；-1 = restriction risk rising
}

RISK_RULES = {
    "ENABLE": True,
    "MA_FAST": 50,
    "MA_SLOW": 200,
    "BUY_TREND_MODE": "BALANCED",
    "BUY_SCALE_STRONG": 1.00,
    "BUY_SCALE_RECOVERY": 0.55,
    "BUY_SCALE_NEUTRAL": 0.30,
    "BUY_SCALE_WEAK": 0.00,
    "NO_BUY_BELOW_MA200": False,

    "USE_ATR": True,
    "ATR_DAYS": 14,
    "DD_LOOKBACK": 120,
    "ADD_ENABLE": True,
    "ADD_DD": 0.20,
    "ADD_BUY_FRAC_OF_CASH": 0.25,
    "NO_BUY_IF_ATR_ABOVE": 0.085,   # AMD 波動通常大於大型雲端股
    "NO_BUY_IF_DD_BELOW": -0.52,    # 避免平台競爭/週期失控時無限接刀

    # AMD 估值不能用 NVDA 模板，也不能用 MU 週期底部模板。
    # 高 PE 可以接受，但前提是 AI GPU share gain + gross margin 沒被犧牲。
    "PE_ENABLE": True,
    "PE_SOURCE": "FORWARD",
    "PE_MISSING_SCALE": 1.00,
    "PE_CHEAP": 25.0,
    "PE_FAIR": 38.0,
    "PE_WARM": 55.0,
    "PE_EXPENSIVE": 75.0,
    "PE_HARD_BLOCK": 100.0,
    "PE_SCALE_CHEAP": 1.20,
    "PE_SCALE_FAIR": 1.00,
    "PE_SCALE_WARM": 0.70,
    "PE_SCALE_EXPENSIVE": 0.40,
    "PE_SCALE_VERY_EXPENSIVE": 0.15,
    "PE_HARD_BLOCK_ENABLE": False,

    "PEG_ENABLE": True,
    "PEG_GROWTH_SOURCE": "AI_GPU_ADOPTION_ADJUSTED",
    "PEG_FALLBACK_SOURCE": "CAPPED_FORWARD_EPS",
    "MANUAL_EPS_GROWTH": 0.28,
    "PEG_MIN_GROWTH": 0.05,
    "PEG_MAX_GROWTH": 0.70,
    "PEG_UNKNOWN_FALLBACK_GROWTH": 0.16,
    "PEG_MIN_ADJUSTED_GROWTH": 0.08,
    "PEG_GROWTH_QUALITY_RULES": {
        "ACCELERATING": {"reliability": 0.84, "soft_upper": 0.55, "scale_bias": 1.05},
        "STRONG":       {"reliability": 0.72, "soft_upper": 0.45, "scale_bias": 1.00},
        "STABLE":       {"reliability": 0.55, "soft_upper": 0.32, "scale_bias": 1.00},
        "WEAK":         {"reliability": 0.30, "soft_upper": 0.20, "scale_bias": 0.70},
        "UNKNOWN":      {"reliability": 0.42, "soft_upper": 0.28, "scale_bias": 0.85},
    },
    "PEG_CHEAP": 0.75,
    "PEG_FAIR": 1.15,
    "PEG_WARM": 1.80,
    "PEG_EXPENSIVE": 2.60,
    "PEG_HARD_BLOCK": 3.70,
    "PEG_SCALE_CHEAP": 1.20,
    "PEG_SCALE_FAIR": 1.00,
    "PEG_SCALE_WARM": 0.70,
    "PEG_SCALE_EXPENSIVE": 0.40,
    "PEG_SCALE_VERY_EXPENSIVE": 0.15,
    "PEG_MISSING_SCALE": 1.00,
    "PEG_HARD_BLOCK_ENABLE": False,
    "VALUATION_COMBINE_MODE": "MIN",

    # AMD driver weights：比 NVDA 更重視 adoption / software / EPYC底盤 / competition。
    "DRIVER_WEIGHTS": {
        "AI_GPU_Adoption": 0.30,
        "ROCm_Software_Ecosystem": 0.15,
        "EPYC_Data_Center_CPU": 0.15,
        "Customer_Breadth": 0.12,
        "Margin_FCF": 0.10,
        "Client_Gaming_Drag": 0.08,
        "Supply_Execution_Competition": 0.05,
        "Valuation_Macro": 0.05,
    },
    "DRIVER_SCALE_STRONG": 1.20,
    "DRIVER_SCALE_STABLE": 1.00,
    "DRIVER_SCALE_WEAK": 0.55,
    "DRIVER_SCALE_BAD": 0.20,

    "MACRO_HARD_BLOCK_ENABLE": True,
}

YF_TICKERS = {
    "HYG": "High Yield Credit ETF",
    "LQD": "Investment Grade Credit ETF",
    "^VIX": "VIX",
    "TLT": "Long Treasury ETF",
    "DX-Y.NYB": "DXY Dollar Index",
    "UUP": "Dollar ETF Fallback",
    "GLD": "Gold ETF",
    "SPY": "S&P 500 ETF",
    "QQQ": "Nasdaq 100 ETF",
    "SMH": "Semiconductor ETF",
    "SOXX": "Semiconductor ETF",
    "XSD": "Semiconductor ETF",
}

DEFAULT_MACRO_WEIGHTS = {
    "Liquidity": 1.00,
    "Credit": 1.20,
    "Volatility": 1.00,
    "Growth": 0.65,
    "Rate": 0.80,
    "Geo": 0.50,
}
DEFAULT_MACRO_THRESHOLDS = {"VIX": 35.0, "Credit": 1.50, "Vol": 1.20, "MinFlags": 2}
DEFAULT_FFILL_LIMIT = 10
DEFAULT_LOOKBACK = 252
DEFAULT_DISLOC_THR = 1.80


def pretty(x: Any) -> str:
    return "NA" if pd.isna(x) else f"{float(x):+.2f}"


def pct_fmt(x: Any) -> str:
    return "NA" if pd.isna(x) else f"{float(x) * 100:.2f}%"


def usd_fmt(x: Any) -> str:
    return "NA" if pd.isna(x) else f"${float(x):,.2f}"


def fmt_usd_int(x: Any) -> str:
    return "NA" if pd.isna(x) else f"${float(x):,.0f}"


def _safe_float(x: Any) -> float:
    try:
        if x is None:
            return np.nan
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan


def clamp_score(x: Any, lo: float = -1.0, hi: float = 1.0) -> float:
    x = _safe_float(x)
    if pd.isna(x):
        return np.nan
    return float(np.clip(x, lo, hi))


def soft_saturate_growth(raw_growth: Any, reliability: float, soft_upper: float, min_growth: float) -> float:
    raw_growth = _safe_float(raw_growth)
    if pd.isna(raw_growth) or raw_growth <= 0:
        return np.nan
    reliability = 0.42 if pd.isna(reliability) or reliability <= 0 else float(reliability)
    soft_upper = 0.28 if pd.isna(soft_upper) or soft_upper <= 0 else float(soft_upper)
    effective_raw = raw_growth * reliability
    adjusted = soft_upper * (1.0 - np.exp(-effective_raw / max(soft_upper, 1e-9)))
    return float(max(adjusted, min_growth))


def shares_from_usd(d_usd: Any, px: Any) -> float:
    px = _safe_float(px)
    d_usd = _safe_float(d_usd)
    if pd.isna(px) or px <= 0 or pd.isna(d_usd) or d_usd <= 0:
        return np.nan
    sh_raw = d_usd / px
    if ALLOW_FRACTIONAL:
        sh = round(sh_raw, FRACTIONAL_DP)
        return sh if sh > 0 else np.nan
    sh = int(np.floor(sh_raw))
    return float(sh) if sh > 0 else np.nan


def safe_yf_close(ticker: str, start: str | None = None, end: str | None = None, interval: str = "1d", period: str | None = None) -> pd.Series:
    try:
        if period is not None:
            df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
        else:
            df = yf.download(ticker, start=start, end=end, interval=interval, progress=False, auto_adjust=True)
        if df is None or df.empty:
            return pd.Series(dtype=float, name=ticker)
        if isinstance(df.columns, pd.MultiIndex):
            s = df["Close"].iloc[:, 0] if isinstance(df["Close"], pd.DataFrame) else df["Close"]
        else:
            if "Close" not in df.columns:
                return pd.Series(dtype=float, name=ticker)
            s = df["Close"]
        s = pd.Series(s).dropna().copy()
        s.name = ticker
        return s
    except Exception:
        return pd.Series(dtype=float, name=ticker)


def to_bday_ffill_limit(s: pd.Series, limit_days: int = 10) -> pd.Series:
    if s is None or s.empty:
        return s
    s = s.dropna()
    if s.empty:
        return s
    diffs = pd.Series(s.index).diff().dropna().dt.days
    med_gap = float(diffs.median()) if len(diffs) else 1.0
    lim = 90 if med_gap >= 20 else 25 if med_gap >= 5 else limit_days
    idx = pd.date_range(s.index.min(), s.index.max(), freq="B")
    return s.reindex(idx).ffill(limit=int(lim))


def rolling_z(s: pd.Series, lookback: int, minp: int = 60) -> pd.Series:
    if s is None or s.empty:
        return s
    mu = s.rolling(lookback, min_periods=minp).mean()
    sd = s.rolling(lookback, min_periods=minp).std()
    z = (s - mu) / sd
    z = z.where(sd > 1e-6)
    if len(z) and pd.isna(z.iloc[-1]):
        last_valid = z.dropna()
        if not last_valid.empty:
            z.iloc[-1] = last_valid.iloc[-1]
    return z.clip(-5, 5)


def _first_existing_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns and df[c].dropna().shape[0] > 30:
            return c
    return None


def _z_or_nan(s: pd.Series | None, lookback: int) -> pd.Series:
    if s is None or len(pd.Series(s).dropna()) < 80:
        return pd.Series(np.nan, index=s.index if s is not None else None)
    return rolling_z(pd.Series(s), lookback, minp=60)


def classify_regime(latest: Dict[str, float]) -> str:
    L = latest.get("Liquidity", np.nan)
    C = latest.get("Credit", np.nan)
    V = latest.get("Volatility", np.nan)
    G = latest.get("Growth", np.nan)
    R = latest.get("Rate", np.nan)
    cov = latest.get("Coverage", 0.0)
    if cov < 0.6:
        return "DATA-UNSTABLE"
    if (C >= 1.5) and (V >= 1.2):
        return "CRISIS"
    if (C >= 0.8) or (V >= 0.9):
        return "RISK-OFF"
    if (R >= 0.8) and (L <= 0.3):
        return "LATE-CYCLE"
    if (L >= 0.4) and (G >= 0.2) and (C <= 0.3) and (V <= 0.3):
        return "RISK-ON"
    return "NEUTRAL"


def decision_limits(regime: str, crisis_on: bool) -> Dict[str, Any]:
    limits = {"max_leverage": 0.80, "notes": []}
    if regime == "DATA-UNSTABLE":
        limits["max_leverage"] = DATA_UNSTABLE_MAX_LEV
        limits["notes"].append("DATA-UNSTABLE：資料不足，只當 advisory")
    elif crisis_on or regime == "CRISIS":
        limits["max_leverage"] = 0.00
        limits["notes"].append("CRISIS：禁止買進")
    elif regime == "RISK-OFF":
        limits["max_leverage"] = 0.50
        limits["notes"].append("RISK-OFF：禁止追價")
    elif regime == "LATE-CYCLE":
        limits["max_leverage"] = 0.70
        limits["notes"].append("LATE-CYCLE：控制高估值 AI 股風險")
    elif regime == "RISK-ON":
        limits["max_leverage"] = 1.00
        limits["notes"].append("RISK-ON：允許正常買進")
    else:
        limits["notes"].append("NEUTRAL：正常但不激進")
    return limits


def build_macro_dashboard(start: str, end: str, lookback: int, weights: Dict[str, float], thresholds: Dict[str, float], disloc_thr: float = 1.8, ffill_limit: int = 10) -> Dict[str, Any] | None:
    yfs = {t: safe_yf_close(t, start=start, end=end) for t in YF_TICKERS}
    series = [to_bday_ffill_limit(s, limit_days=ffill_limit) for s in yfs.values() if s is not None and not s.empty]
    if not series:
        return None
    df = pd.concat(series, axis=1).sort_index().ffill(limit=ffill_limit)
    dollar_col = _first_existing_col(df, ["DX-Y.NYB", "UUP"])
    hyg_col = _first_existing_col(df, ["HYG"])
    lqd_col = _first_existing_col(df, ["LQD"])
    vix_col = _first_existing_col(df, ["^VIX"])
    tlt_col = _first_existing_col(df, ["TLT"])
    gld_col = _first_existing_col(df, ["GLD"])
    semi_col = _first_existing_col(df, ["SMH", "SOXX", "QQQ", "SPY", "XSD"])
    ret21 = df.pct_change(21)
    ret63 = df.pct_change(63)
    ret1 = df.pct_change()
    Z = pd.DataFrame(index=df.index)

    if hyg_col and lqd_col:
        credit_ratio = (df[hyg_col] / df[lqd_col]).replace([np.inf, -np.inf], np.nan)
        Z["z_credit_ratio_21"] = _z_or_nan(credit_ratio.pct_change(21), lookback)
        Credit = -1.0 * Z["z_credit_ratio_21"]
        Growth_credit = Z["z_credit_ratio_21"]
    else:
        Credit = pd.Series(np.nan, index=df.index)
        Growth_credit = pd.Series(np.nan, index=df.index)

    if vix_col:
        Z["z_vix"] = _z_or_nan(df[vix_col], lookback)
        Volatility = Z["z_vix"]
        vix_latest = _safe_float(df[vix_col].dropna().iloc[-1]) if df[vix_col].dropna().shape[0] else np.nan
    else:
        Volatility = pd.Series(np.nan, index=df.index)
        vix_latest = np.nan

    Z["z_tlt_21"] = _z_or_nan(ret21[tlt_col], lookback) if tlt_col else np.nan
    Z["z_dollar_21"] = _z_or_nan(ret21[dollar_col], lookback) if dollar_col else np.nan
    Liquidity = 0.6 * pd.Series(Z["z_tlt_21"], index=df.index).fillna(0) - 0.6 * pd.Series(Z["z_dollar_21"], index=df.index).fillna(0)
    Rate = -0.8 * pd.Series(Z["z_tlt_21"], index=df.index).fillna(0) + 0.4 * pd.Series(Z["z_dollar_21"], index=df.index).fillna(0)
    Z["z_gld_21"] = _z_or_nan(ret21[gld_col], lookback) if gld_col else np.nan
    Geo = 0.45 * pd.Series(Z["z_gld_21"], index=df.index).fillna(0) + 0.35 * pd.Series(Z["z_dollar_21"], index=df.index).fillna(0) + 0.20 * Volatility.fillna(0)

    if semi_col:
        Z["z_semi_63"] = _z_or_nan(ret63[semi_col], lookback)
        Growth = 0.60 * Growth_credit.fillna(0) + 0.40 * Z["z_semi_63"].fillna(0)
    else:
        Growth = Growth_credit

    shock_parts = []
    for col in [hyg_col, lqd_col, vix_col, tlt_col, dollar_col, gld_col, semi_col]:
        if col and col in ret1.columns:
            shock_parts.append(_z_or_nan(ret1[col].abs(), lookback).fillna(0))
    Dislocation = sum(shock_parts) / len(shock_parts) if shock_parts else pd.Series(np.nan, index=df.index)

    factors = pd.DataFrame({"Liquidity": Liquidity, "Credit": Credit, "Volatility": Volatility, "Growth": Growth, "Rate": Rate, "Geo": Geo, "Dislocation": Dislocation}, index=df.index)
    cols = ["Liquidity", "Credit", "Volatility", "Growth", "Rate", "Geo"]
    W = pd.Series(weights)
    avail = factors[cols].notna().astype(float)
    w_eff = avail.mul(W[cols], axis=1)
    w_norm = w_eff.div(w_eff.sum(axis=1).replace(0, np.nan), axis=0)
    risk_components = pd.DataFrame({"Liquidity": -factors["Liquidity"], "Credit": factors["Credit"], "Volatility": factors["Volatility"], "Growth": -factors["Growth"], "Rate": factors["Rate"], "Geo": factors["Geo"]}, index=factors.index)
    factors["TotalScore"] = (risk_components[cols] * w_norm).sum(axis=1, skipna=True)
    factors["Coverage"] = avail.sum(axis=1) / len(cols)
    latest = factors.dropna(how="all").iloc[-1].to_dict()
    regime = classify_regime(latest)
    flags = {
        "VIX > threshold": (not pd.isna(vix_latest)) and (vix_latest > thresholds["VIX"]),
        "CreditStress > threshold": (not pd.isna(latest.get("Credit", np.nan))) and (latest["Credit"] > thresholds["Credit"]),
        "VolScore > threshold": (not pd.isna(latest.get("Volatility", np.nan))) and (latest["Volatility"] > thresholds["Vol"]),
        "Dislocation > thr": (not pd.isna(latest.get("Dislocation", np.nan))) and (latest["Dislocation"] > disloc_thr),
    }
    crisis_on = False
    if regime != "DATA-UNSTABLE":
        crisis_on = (sum(bool(v) for k, v in flags.items() if k != "Dislocation > thr") >= thresholds["MinFlags"]) or bool(flags["Dislocation > thr"])
    return {"raw": df, "Z": Z, "factors": factors, "latest": latest, "regime": regime, "crisis_flags": flags, "crisis_on": crisis_on, "limits": decision_limits(regime, crisis_on), "disloc_thr": disloc_thr, "vix_latest": vix_latest, "market_cols": {"hyg": hyg_col, "lqd": lqd_col, "vix": vix_col, "tlt": tlt_col, "dollar": dollar_col, "gld": gld_col, "semi": semi_col}}


def download_ohlc(ticker: str, end: str, days: int = 700) -> pd.DataFrame:
    end_dt = pd.to_datetime(end)
    start_dt = end_dt - pd.Timedelta(days=days * 2)
    df = yf.download(ticker, start=start_dt.strftime("%Y-%m-%d"), end=(end_dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), interval="1d", auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise ValueError(f"{ticker} price download failed.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna(how="all")


def classify_ma_trend(last_close: float, ma_fast: float, ma_slow: float, rules: Dict[str, Any]) -> Dict[str, Any]:
    above_fast, above_slow, fast_above_slow = last_close > ma_fast, last_close > ma_slow, ma_fast > ma_slow
    mode = str(rules.get("BUY_TREND_MODE", "BALANCED")).upper()
    if above_fast and fast_above_slow:
        state, scale = "STRONG", rules["BUY_SCALE_STRONG"]
    elif above_fast and not fast_above_slow:
        state, scale = "RECOVERY", rules["BUY_SCALE_RECOVERY"]
    elif above_slow and not above_fast:
        state, scale = "WEAK_PULLBACK", rules["BUY_SCALE_NEUTRAL"]
    elif last_close > min(ma_fast, ma_slow):
        state, scale = "NEUTRAL", rules["BUY_SCALE_NEUTRAL"]
    else:
        state, scale = "WEAK", rules["BUY_SCALE_WEAK"]
    if mode == "STRICT":
        scale = rules["BUY_SCALE_STRONG"] if state == "STRONG" else 0.0
    elif mode == "LOOSE":
        if above_fast:
            scale = max(scale, rules["BUY_SCALE_RECOVERY"])
        elif above_slow:
            scale = max(scale, rules["BUY_SCALE_NEUTRAL"])
    if rules.get("NO_BUY_BELOW_MA200", False) and not above_slow:
        scale = 0.0
    return {"ma_fast": float(ma_fast), "ma_slow": float(ma_slow), "above_ma_fast": bool(above_fast), "above_ma_slow": bool(above_slow), "ma_fast_above_ma_slow": bool(fast_above_slow), "trend_state": state, "trend_scale": float(scale), "trend_ok": bool(scale > 0)}


def compute_stock_risk(ticker: str, end: str, rules: Dict[str, Any], avg_cost: float | None = None) -> Dict[str, Any]:
    df = download_ohlc(ticker, end=end, days=700)
    close, high, low = df["Close"].dropna(), df["High"].dropna(), df["Low"].dropna()
    last_close = float(close.iloc[-1])
    ma_fast_n, ma_slow_n = int(rules["MA_FAST"]), int(rules["MA_SLOW"])
    ma_fast = float(close.rolling(ma_fast_n).mean().iloc[-1])
    ma_slow = float(close.rolling(ma_slow_n).mean().iloc[-1])
    trend_pack = classify_ma_trend(last_close, ma_fast, ma_slow, rules)
    roll_high = close.rolling(int(rules["DD_LOOKBACK"]), min_periods=min(60, int(rules["DD_LOOKBACK"]))).max()
    peak_120 = float(roll_high.iloc[-1])
    dd_120 = last_close / peak_120 - 1.0
    prev_close = close.shift(1)
    tr = pd.concat([(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.rolling(int(rules["ATR_DAYS"]), min_periods=min(int(rules["ATR_DAYS"]), 10)).mean()
    atr_last = float(atr.iloc[-1])
    ret = close.pct_change().dropna()
    pnl_pct = np.nan if avg_cost is None or avg_cost <= 0 else last_close / avg_cost - 1.0
    out = {"df": df, "close": close, "ret": ret, "last_price": last_close, "peak_120": peak_120, "dd_120": float(dd_120), "atr": atr_last, "atr_pct": float(atr_last / last_close), "sigma_60": float(ret.tail(60).std(ddof=1) * np.sqrt(252)), "sigma_120": float(ret.tail(120).std(ddof=1) * np.sqrt(252)), "pnl_pct": pnl_pct}
    out.update(trend_pack)
    return out


def fetch_fundamentals(ticker: str, overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    out = {
        "trailing_pe": np.nan, "forward_pe": np.nan, "trailing_eps": np.nan, "forward_eps": np.nan,
        "gross_margin": np.nan, "operating_margin": np.nan, "fcf_margin": np.nan,
        "revenue_growth": np.nan, "earnings_growth": np.nan, "source_ok": False, "error": "",
    }
    try:
        tk = yf.Ticker(ticker)
        info = tk.info or {}
        out.update({
            "trailing_pe": _safe_float(info.get("trailingPE", np.nan)),
            "forward_pe": _safe_float(info.get("forwardPE", np.nan)),
            "trailing_eps": _safe_float(info.get("trailingEps", np.nan)),
            "forward_eps": _safe_float(info.get("forwardEps", np.nan)),
            "gross_margin": _safe_float(info.get("grossMargins", np.nan)),
            "operating_margin": _safe_float(info.get("operatingMargins", np.nan)),
            "revenue_growth": _safe_float(info.get("revenueGrowth", np.nan)),
            "earnings_growth": _safe_float(info.get("earningsGrowth", np.nan)),
            "source_ok": True,
        })
        fcf = _safe_float(info.get("freeCashflow", np.nan))
        rev = _safe_float(info.get("totalRevenue", np.nan))
        if not pd.isna(fcf) and not pd.isna(rev) and rev > 0:
            out["fcf_margin"] = fcf / rev
    except Exception as e:
        out["error"] = str(e)
    overrides = overrides or {}
    for k in ["forward_pe", "trailing_pe", "forward_eps", "trailing_eps", "gross_margin", "operating_margin", "fcf_margin"]:
        v = _safe_float(overrides.get(k, np.nan))
        if not pd.isna(v) and v > 0:
            out[k] = v
    return out


def compute_pe_pack(ticker: str, price: float, rules: Dict[str, Any], overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    if not rules.get("PE_ENABLE", True):
        return {"pe_enabled": False, "selected_pe": np.nan, "pe_state": "DISABLED", "pe_scale": 1.0, "pe_block": False}
    f = fetch_fundamentals(ticker, overrides=overrides)
    forward_pe, trailing_pe = _safe_float(f["forward_pe"]), _safe_float(f["trailing_pe"])
    forward_eps, trailing_eps = _safe_float(f["forward_eps"]), _safe_float(f["trailing_eps"])
    if pd.isna(forward_pe) and not pd.isna(forward_eps) and forward_eps > 0:
        forward_pe = price / forward_eps
    if pd.isna(trailing_pe) and not pd.isna(trailing_eps) and trailing_eps > 0:
        trailing_pe = price / trailing_eps
    source = str(rules.get("PE_SOURCE", "FORWARD")).upper()
    if source == "FORWARD":
        selected_pe = forward_pe if not pd.isna(forward_pe) else trailing_pe
    elif source == "TRAILING":
        selected_pe = trailing_pe if not pd.isna(trailing_pe) else forward_pe
    elif source == "BLENDED":
        if not pd.isna(forward_pe) and not pd.isna(trailing_pe):
            selected_pe = 0.65 * forward_pe + 0.35 * trailing_pe
        else:
            selected_pe = forward_pe if not pd.isna(forward_pe) else trailing_pe
    elif source == "CONSERVATIVE":
        vals = [x for x in [forward_pe, trailing_pe] if not pd.isna(x)]
        selected_pe = max(vals) if vals else np.nan
    else:
        selected_pe = forward_pe if not pd.isna(forward_pe) else trailing_pe
    if pd.isna(selected_pe) or selected_pe <= 0:
        return {"pe_enabled": True, "pe_source": source, "selected_pe": np.nan, "forward_pe": forward_pe, "trailing_pe": trailing_pe, "forward_eps": forward_eps, "trailing_eps": trailing_eps, "pe_state": "PE_DATA_MISSING", "pe_scale": float(rules["PE_MISSING_SCALE"]), "pe_block": False, "pe_note": "PE missing; using neutral scale"}
    cheap, fair, warm, expensive, hard = [float(rules[k]) for k in ["PE_CHEAP", "PE_FAIR", "PE_WARM", "PE_EXPENSIVE", "PE_HARD_BLOCK"]]
    pe_block = False
    if selected_pe <= cheap:
        state, scale = "CHEAP", rules["PE_SCALE_CHEAP"]
    elif selected_pe <= fair:
        state, scale = "FAIR", rules["PE_SCALE_FAIR"]
    elif selected_pe <= warm:
        state, scale = "WARM", rules["PE_SCALE_WARM"]
    elif selected_pe <= expensive:
        state, scale = "EXPENSIVE", rules["PE_SCALE_EXPENSIVE"]
    elif selected_pe <= hard:
        state, scale = "VERY_EXPENSIVE", rules["PE_SCALE_VERY_EXPENSIVE"]
    else:
        state = "EXTREME"
        if rules.get("PE_HARD_BLOCK_ENABLE", False):
            scale, pe_block = 0.0, True
        else:
            scale = rules["PE_SCALE_VERY_EXPENSIVE"]
    return {"pe_enabled": True, "pe_source": source, "selected_pe": float(selected_pe), "forward_pe": forward_pe, "trailing_pe": trailing_pe, "forward_eps": forward_eps, "trailing_eps": trailing_eps, "pe_state": state, "pe_scale": float(scale), "pe_block": bool(pe_block), "pe_note": f"{source} PE selected"}


def growth_score(x: Any, strong: float, good: float, weak: float, weight: float) -> tuple[float, float]:
    x = _safe_float(x)
    if pd.isna(x):
        return (0.0, 0.0)
    if x >= strong:
        return (1.0, weight)
    if x >= good:
        return (0.50, weight)
    if x >= weak:
        return (0.0, weight)
    return (-0.70, weight)


def weighted_avg(parts: list[tuple[float, float]]) -> float:
    parts = [(clamp_score(s), float(w)) for s, w in parts if w > 0 and not pd.isna(s)]
    if not parts:
        return 0.0
    return clamp_score(sum(s * w for s, w in parts) / sum(w for _, w in parts))


def score_margin(fundamentals: Dict[str, Any], manual: Dict[str, Any]) -> tuple[float, str]:
    gm = _safe_float(fundamentals.get("gross_margin", np.nan))
    om = _safe_float(fundamentals.get("operating_margin", np.nan))
    fcf = _safe_float(fundamentals.get("fcf_margin", np.nan))
    parts = []
    if not pd.isna(gm):
        if gm >= 0.55: parts.append((1.0, 0.45))
        elif gm >= 0.50: parts.append((0.4, 0.45))
        elif gm >= 0.45: parts.append((0.0, 0.45))
        else: parts.append((-0.7, 0.45))
    if not pd.isna(om):
        if om >= 0.26: parts.append((1.0, 0.25))
        elif om >= 0.20: parts.append((0.4, 0.25))
        elif om >= 0.12: parts.append((0.0, 0.25))
        else: parts.append((-0.7, 0.25))
    if not pd.isna(fcf):
        if fcf >= 0.20: parts.append((1.0, 0.20))
        elif fcf >= 0.12: parts.append((0.4, 0.20))
        elif fcf >= 0.05: parts.append((0.0, 0.20))
        else: parts.append((-0.7, 0.20))
    parts.append((clamp_score(manual.get("GROSS_MARGIN_IMPROVEMENT_SCORE", 0.0)), 0.25))
    score = weighted_avg(parts)
    note = f"Margin score from GM={pct_fmt(gm)}, OM={pct_fmt(om)}, FCF margin={pct_fmt(fcf)}, manual GM improvement={pretty(manual.get('GROSS_MARGIN_IMPROVEMENT_SCORE', 0.0))}"
    return score, note


def compute_driver_score(manual: Dict[str, Any], pe_pack: Dict[str, Any], peg_pack: Dict[str, Any], res_macro: Dict[str, Any] | None, fundamentals: Dict[str, Any], rules: Dict[str, Any]) -> Dict[str, Any]:
    ai_gpu_score = weighted_avg([
        growth_score(manual.get("AI_GPU_REVENUE_GROWTH_YOY", np.nan), 0.80, 0.40, 0.10, 0.28),
        growth_score(manual.get("AI_GPU_REVENUE_MIX", np.nan), 0.25, 0.12, 0.03, 0.18),
        growth_score(manual.get("DATA_CENTER_GUIDANCE_SURPRISE", np.nan), 0.06, 0.02, -0.02, 0.18),
        (clamp_score(manual.get("MI_SERIES_ADOPTION_SCORE", 0.0)), 0.20),
        (clamp_score(manual.get("CUSTOMER_QUALIFICATION_SCORE", 0.0)), 0.16),
    ])
    rocm_score = weighted_avg([
        (clamp_score(manual.get("ROCM_CUDA_GAP_SCORE", 0.0)), 0.65),
        (clamp_score(manual.get("SOFTWARE_ECOSYSTEM_SCORE", 0.0)), 0.35),
    ])
    epyc_score = weighted_avg([
        growth_score(manual.get("DATA_CENTER_REVENUE_GROWTH_YOY", np.nan), 0.45, 0.22, 0.08, 0.45),
        (clamp_score(manual.get("EPYC_SERVER_CPU_SCORE", 0.0)), 0.55),
    ])
    customer_score = weighted_avg([
        (clamp_score(manual.get("CLOUD_CUSTOMER_BREADTH_SCORE", 0.0)), 0.70),
        (clamp_score(manual.get("CUSTOMER_QUALIFICATION_SCORE", 0.0)), 0.30),
    ])
    margin_score, margin_note = score_margin(fundamentals, manual)
    client_gaming_score = weighted_avg([
        (clamp_score(manual.get("CLIENT_PC_RECOVERY_SCORE", 0.0)), 0.55),
        (clamp_score(manual.get("GAMING_SEMICUSTOM_DRAG_SCORE", 0.0)), 0.45),
    ])
    supply_comp_score = weighted_avg([
        (clamp_score(manual.get("SUPPLY_CHAIN_EXECUTION_SCORE", 0.0)), 0.45),
        (clamp_score(manual.get("COMPETITION_PRESSURE_SCORE", 0.0)), 0.40),
        (clamp_score(manual.get("CHINA_EXPORT_RISK_SCORE", 0.0)), 0.15),
    ])
    valuation_scale = combine_valuation_scale(pe_pack.get("pe_scale", 1.0), peg_pack.get("peg_scale", 1.0), rules)
    valuation_score = clamp_score((valuation_scale - 0.60) / 0.60)
    macro_risk = _safe_float(res_macro.get("latest", {}).get("TotalScore", np.nan)) if res_macro else np.nan
    macro_score = 0.0 if pd.isna(macro_risk) else clamp_score(-macro_risk / 1.5)
    valuation_macro_score = clamp_score(0.65 * valuation_score + 0.35 * macro_score)

    scores = {
        "AI_GPU_Adoption": ai_gpu_score,
        "ROCm_Software_Ecosystem": rocm_score,
        "EPYC_Data_Center_CPU": epyc_score,
        "Customer_Breadth": customer_score,
        "Margin_FCF": margin_score,
        "Client_Gaming_Drag": client_gaming_score,
        "Supply_Execution_Competition": supply_comp_score,
        "Valuation_Macro": valuation_macro_score,
    }
    weights = rules["DRIVER_WEIGHTS"]
    total_w = sum(weights.values())
    total_score = sum(scores[k] * weights.get(k, 0.0) for k in scores) / total_w if total_w > 0 else 0.0
    if total_score >= 0.45:
        state, scale = "STRONG", rules["DRIVER_SCALE_STRONG"]
    elif total_score >= -0.15:
        state, scale = "STABLE", rules["DRIVER_SCALE_STABLE"]
    elif total_score >= -0.45:
        state, scale = "WEAK", rules["DRIVER_SCALE_WEAK"]
    else:
        state, scale = "BAD", rules["DRIVER_SCALE_BAD"]
    score_df = pd.DataFrame([{"driver": k, "score": v, "weight": weights.get(k, 0.0), "weighted": v * weights.get(k, 0.0)} for k, v in scores.items()])
    notes = {
        "ai_gpu_note": "AI GPU score combines MI-series adoption, AI GPU revenue/mix, guidance surprise, and qualification.",
        "rocm_note": "ROCm/software score tracks whether AMD can reduce NVDA's CUDA moat.",
        "epyc_note": "EPYC score is the data-center CPU base that stabilizes AMD beyond pure GPU hype.",
        "customer_note": "Customer breadth matters because one-off AI GPU demand is less valuable than broad hyperscaler adoption.",
        "margin_note": margin_note,
        "supply_comp_note": "Supply/execution/competition score captures HBM/CoWoS availability, NVDA pressure, custom ASIC pressure, and export risks.",
    }
    return {"total_score": float(total_score), "driver_state": state, "driver_scale": float(scale), "score_df": score_df, "scores": scores, "notes": notes}


def _cap_growth_for_peg(growth_rate: Any, rules: Dict[str, Any]) -> float:
    g = _safe_float(growth_rate)
    if pd.isna(g):
        return np.nan
    if g < float(rules["PEG_MIN_GROWTH"]):
        return np.nan
    return float(np.clip(g, float(rules["PEG_MIN_GROWTH"]), float(rules["PEG_MAX_GROWTH"])))


def growth_quality_from_driver(driver_score: float, manual: Dict[str, Any]) -> str:
    ai = weighted_avg([
        growth_score(manual.get("AI_GPU_REVENUE_GROWTH_YOY", np.nan), 0.80, 0.40, 0.10, 0.35),
        (clamp_score(manual.get("MI_SERIES_ADOPTION_SCORE", 0.0)), 0.35),
        (clamp_score(manual.get("ROCM_CUDA_GAP_SCORE", 0.0)), 0.15),
        (clamp_score(manual.get("CLOUD_CUSTOMER_BREADTH_SCORE", 0.0)), 0.15),
    ])
    combined = 0.65 * _safe_float(driver_score) + 0.35 * ai
    if combined >= 0.62:
        return "ACCELERATING"
    if combined >= 0.30:
        return "STRONG"
    if combined <= -0.35:
        return "WEAK"
    return "STABLE"


def compute_peg_pack(ticker: str, pe_pack: Dict[str, Any], manual: Dict[str, Any], rules: Dict[str, Any], driver_score_hint: float = 0.0, overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    if not rules.get("PEG_ENABLE", True):
        return {"peg_enabled": False, "peg": np.nan, "used_growth_rate": np.nan, "peg_state": "DISABLED", "peg_scale": 1.0, "peg_block": False}
    selected_pe = _safe_float(pe_pack.get("selected_pe", np.nan))
    forward_eps, trailing_eps = _safe_float(pe_pack.get("forward_eps", np.nan)), _safe_float(pe_pack.get("trailing_eps", np.nan))
    fundamentals = fetch_fundamentals(ticker, overrides=overrides)
    yf_earnings_growth = _safe_float(fundamentals.get("earnings_growth", np.nan))
    manual_growth = _safe_float(rules.get("MANUAL_EPS_GROWTH", np.nan))
    raw_forward_eps_growth = np.nan
    if not pd.isna(forward_eps) and not pd.isna(trailing_eps) and trailing_eps > 0:
        raw_forward_eps_growth = forward_eps / trailing_eps - 1.0
    source = str(rules.get("PEG_GROWTH_SOURCE", "AI_GPU_ADOPTION_ADJUSTED")).upper()
    raw_growth_rate, used_growth_rate = np.nan, np.nan
    growth_quality = growth_quality_from_driver(driver_score_hint, manual)
    q_rules = rules["PEG_GROWTH_QUALITY_RULES"].get(growth_quality, rules["PEG_GROWTH_QUALITY_RULES"]["UNKNOWN"])
    growth_reliability = q_rules["reliability"]
    growth_soft_upper = q_rules["soft_upper"]
    growth_scale_bias = q_rules["scale_bias"]
    growth_note = ""
    if source == "AI_GPU_ADOPTION_ADJUSTED":
        raw_growth_rate = raw_forward_eps_growth
        if pd.isna(raw_growth_rate) or raw_growth_rate <= 0:
            raw_growth_rate = manual_growth if not pd.isna(manual_growth) else yf_earnings_growth
        if pd.isna(raw_growth_rate) or raw_growth_rate <= 0:
            used_growth_rate = float(rules["PEG_UNKNOWN_FALLBACK_GROWTH"])
            growth_note = "Raw growth missing; using conservative fallback"
        else:
            used_growth_rate = soft_saturate_growth(raw_growth_rate, growth_reliability, growth_soft_upper, float(rules["PEG_MIN_ADJUSTED_GROWTH"]))
            growth_note = f"AI-GPU-adoption-adjusted growth by quality={growth_quality}"
        chosen_source = "AI_GPU_ADOPTION_ADJUSTED"
    elif source == "MANUAL":
        raw_growth_rate = manual_growth
        used_growth_rate = _cap_growth_for_peg(manual_growth, rules)
        chosen_source = "MANUAL"
    elif source == "YF_EARNINGS_GROWTH":
        raw_growth_rate = yf_earnings_growth
        used_growth_rate = _cap_growth_for_peg(yf_earnings_growth, rules)
        chosen_source = "YF_EARNINGS_GROWTH"
    else:
        raw_growth_rate = raw_forward_eps_growth
        used_growth_rate = _cap_growth_for_peg(raw_forward_eps_growth, rules)
        chosen_source = "CAPPED_FORWARD_EPS"
    if pd.isna(used_growth_rate) or used_growth_rate <= 0:
        used_growth_rate = float(rules["PEG_UNKNOWN_FALLBACK_GROWTH"])
        chosen_source = "UNKNOWN_FALLBACK"
    if pd.isna(selected_pe) or selected_pe <= 0:
        return {"peg_enabled": True, "peg": np.nan, "raw_growth_rate": raw_growth_rate, "used_growth_rate": used_growth_rate, "raw_growth_pct": raw_growth_rate * 100 if not pd.isna(raw_growth_rate) else np.nan, "used_growth_pct": used_growth_rate * 100, "forward_eps_growth": raw_forward_eps_growth, "yf_earnings_growth": yf_earnings_growth, "manual_growth": manual_growth, "growth_source": chosen_source, "growth_quality": growth_quality, "growth_reliability": growth_reliability, "growth_soft_upper": growth_soft_upper, "growth_scale_bias": growth_scale_bias, "peg_state": "PE_MISSING", "peg_scale": float(rules["PEG_MISSING_SCALE"]), "peg_block": False, "peg_note": "Cannot compute PEG because PE is missing"}
    used_growth_pct = used_growth_rate * 100.0
    peg = selected_pe / used_growth_pct
    cheap, fair, warm, expensive, hard = [float(rules[k]) for k in ["PEG_CHEAP", "PEG_FAIR", "PEG_WARM", "PEG_EXPENSIVE", "PEG_HARD_BLOCK"]]
    peg_block = False
    if peg <= cheap:
        state, scale = "CHEAP", rules["PEG_SCALE_CHEAP"]
    elif peg <= fair:
        state, scale = "FAIR", rules["PEG_SCALE_FAIR"]
    elif peg <= warm:
        state, scale = "WARM", rules["PEG_SCALE_WARM"]
    elif peg <= expensive:
        state, scale = "EXPENSIVE", rules["PEG_SCALE_EXPENSIVE"]
    elif peg <= hard:
        state, scale = "VERY_EXPENSIVE", rules["PEG_SCALE_VERY_EXPENSIVE"]
    else:
        state = "EXTREME"
        if rules.get("PEG_HARD_BLOCK_ENABLE", False):
            scale, peg_block = 0.0, True
        else:
            scale = rules["PEG_SCALE_VERY_EXPENSIVE"]
    scale = float(scale) * float(growth_scale_bias)
    return {"peg_enabled": True, "peg": float(peg), "raw_growth_rate": raw_growth_rate, "used_growth_rate": float(used_growth_rate), "raw_growth_pct": raw_growth_rate * 100 if not pd.isna(raw_growth_rate) else np.nan, "used_growth_pct": float(used_growth_pct), "forward_eps_growth": raw_forward_eps_growth, "yf_earnings_growth": yf_earnings_growth, "manual_growth": manual_growth, "growth_source": chosen_source, "growth_quality": growth_quality, "growth_reliability": growth_reliability, "growth_soft_upper": growth_soft_upper, "growth_scale_bias": growth_scale_bias, "peg_state": state, "peg_scale": float(scale), "peg_block": bool(peg_block), "peg_note": f"{growth_note}; PEG = PE / adjusted growth%"}


def combine_valuation_scale(pe_scale: Any, peg_scale: Any, rules: Dict[str, Any]) -> float:
    mode = str(rules.get("VALUATION_COMBINE_MODE", "MIN")).upper()
    pe_scale, peg_scale = float(pe_scale), float(peg_scale)
    if mode == "PRODUCT":
        return pe_scale * peg_scale
    if mode == "AVERAGE":
        return (pe_scale + peg_scale) / 2.0
    return min(pe_scale, peg_scale)


def compute_holdings(price: float, shares: float, avg_cost: float, equity_usd: float, free_cash_usd: float) -> pd.DataFrame:
    market_value = shares * price
    cost_value = shares * avg_cost
    unreal_pnl = market_value - cost_value
    unreal_pnl_pct = unreal_pnl / cost_value if cost_value > 0 else np.nan
    stock_ratio = market_value / equity_usd if equity_usd > 0 else np.nan
    cash_ratio = free_cash_usd / equity_usd if equity_usd > 0 else np.nan
    return pd.DataFrame([{"ticker": CORE_TICKER, "shares": shares, "price": price, "market_value": market_value, "avg_cost": avg_cost, "cost_value": cost_value, "unreal_pnl": unreal_pnl, "unreal_pnl_pct": unreal_pnl_pct, "stock_ratio": stock_ratio, "cash_ratio": cash_ratio}]).set_index("ticker")


def build_buy_plan(stock_risk: Dict[str, Any], holdings: pd.DataFrame, res_macro: Dict[str, Any], manual: Dict[str, Any], rules: Dict[str, Any], equity_usd: float, free_cash_usd: float, haircut: float = 1.0, overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    px = stock_risk["last_price"]
    pe_pack = compute_pe_pack(CORE_TICKER, px, rules, overrides=overrides)
    # First PEG with neutral driver hint, then compute driver, then recompute PEG with true driver.
    peg_pack_initial = compute_peg_pack(CORE_TICKER, pe_pack, manual, rules, driver_score_hint=0.0, overrides=overrides)
    fundamentals = fetch_fundamentals(CORE_TICKER, overrides=overrides)
    driver_pack = compute_driver_score(manual, pe_pack, peg_pack_initial, res_macro, fundamentals, rules)
    peg_pack = compute_peg_pack(CORE_TICKER, pe_pack, manual, rules, driver_score_hint=driver_pack["total_score"], overrides=overrides)
    driver_pack = compute_driver_score(manual, pe_pack, peg_pack, res_macro, fundamentals, rules)

    pe_scale, peg_scale = float(pe_pack["pe_scale"]), float(peg_pack["peg_scale"])
    valuation_scale = combine_valuation_scale(pe_scale, peg_scale, rules)
    trend_scale = float(stock_risk["trend_scale"])
    driver_scale = float(driver_pack["driver_scale"])
    max_cash_buy_usd = max(0.0, free_cash_usd * haircut) * MAX_DAILY_CASH_USE_FRAC
    buy_usd = max_cash_buy_usd * trend_scale * valuation_scale * driver_scale
    reasons: list[str] = []
    blocked = False
    if rules.get("MACRO_HARD_BLOCK_ENABLE", True) and res_macro and (res_macro.get("crisis_on") or res_macro.get("regime") == "CRISIS"):
        buy_usd = 0.0; blocked = True; reasons.append("Macro crisis block")
    if stock_risk.get("atr_pct", 0.0) > float(rules["NO_BUY_IF_ATR_ABOVE"]):
        buy_usd = 0.0; blocked = True; reasons.append("ATR too high")
    if stock_risk.get("dd_120", 0.0) < float(rules["NO_BUY_IF_DD_BELOW"]):
        buy_usd = 0.0; blocked = True; reasons.append("Drawdown protection")
    if pe_pack.get("pe_block"):
        buy_usd = 0.0; blocked = True; reasons.append("PE hard block")
    if peg_pack.get("peg_block"):
        buy_usd = 0.0; blocked = True; reasons.append("PEG hard block")
    shares = shares_from_usd(buy_usd, px)
    est_buy = 0.0 if pd.isna(shares) else float(shares * px)
    action = "BUY" if (not pd.isna(shares) and est_buy >= MIN_TRADE_USD and not blocked) else "HOLD"
    if action == "HOLD" and not reasons:
        if trend_scale <= 0: reasons.append("Trend scale = 0")
        if max_cash_buy_usd < px and not ALLOW_FRACTIONAL: reasons.append("Cash below 1 share")
        if valuation_scale <= 0: reasons.append("Valuation scale = 0")
        if driver_scale <= 0: reasons.append("Driver scale = 0")
        if not reasons: reasons.append("Estimated buy below minimum")
    components = pd.DataFrame([{"component": "Trend", "scale": trend_scale}, {"component": "PE", "scale": pe_scale}, {"component": "PEG", "scale": peg_scale}, {"component": "Valuation", "scale": valuation_scale}, {"component": "Driver", "scale": driver_scale}, {"component": "Cash Usage", "scale": est_buy / max_cash_buy_usd if max_cash_buy_usd > 0 else 0.0}])
    return {"action": action, "buy_shares": shares, "est_buy_usd": est_buy, "buy_usd_raw": buy_usd, "last_price": px, "pe_pack": pe_pack, "peg_pack": peg_pack, "fundamentals": fundamentals, "driver_pack": driver_pack, "valuation_scale": valuation_scale, "components": components, "reasons": reasons}


def run_system(config: Dict[str, Any] | None = None) -> Dict[str, Any]:
    config = config or {}
    equity_usd = _safe_float(config.get("equity_usd", EQUITY_USD))
    free_cash_usd = _safe_float(config.get("free_cash_usd", FREE_CASH_USD))
    shares = _safe_float(config.get("shares", AMD_SHARES))
    avg_cost = _safe_float(config.get("avg_cost", AMD_AVG_COST))
    haircut = _safe_float(config.get("haircut", HAIRCUT))
    end = config.get("end", DEFAULT_END)
    start = config.get("start", DEFAULT_START)
    manual = dict(AMD_MANUAL)
    manual.update(config.get("manual", {}) or {})
    rules = dict(RISK_RULES)
    for k, v in (config.get("rules", {}) or {}).items():
        rules[k] = v
    overrides = config.get("overrides", {}) or {}

    stock_risk = compute_stock_risk(CORE_TICKER, end=end, rules=rules, avg_cost=avg_cost)
    holdings = compute_holdings(stock_risk["last_price"], shares, avg_cost, equity_usd, free_cash_usd)
    res_macro = build_macro_dashboard(start, end, DEFAULT_LOOKBACK, DEFAULT_MACRO_WEIGHTS, DEFAULT_MACRO_THRESHOLDS, DEFAULT_DISLOC_THR, DEFAULT_FFILL_LIMIT)
    if res_macro is None:
        res_macro = {"regime": "DATA-UNSTABLE", "crisis_on": False, "latest": {"TotalScore": np.nan, "Coverage": 0.0}, "factors": pd.DataFrame(), "limits": decision_limits("DATA-UNSTABLE", False)}
    plan = build_buy_plan(stock_risk, holdings, res_macro, manual, rules, equity_usd, free_cash_usd, haircut, overrides=overrides)
    result = {"ticker": CORE_TICKER, "generated_at": datetime.utcnow().isoformat(), "action": plan["action"], "buy_shares": plan["buy_shares"], "est_buy_usd": plan["est_buy_usd"], "last_price": stock_risk["last_price"], "stock_risk": stock_risk, "holdings": holdings, "macro": res_macro, "pe_pack": plan["pe_pack"], "peg_pack": plan["peg_pack"], "fundamentals": plan["fundamentals"], "driver_pack": plan["driver_pack"], "valuation_scale": plan["valuation_scale"], "components": plan["components"], "reasons": plan["reasons"], "manual": manual, "rules": rules, "config": config}
    return result


if __name__ == "__main__":
    out = run_system()
    print(f"{CORE_TICKER} {out['action']} price={out['last_price']:.2f} est_buy={out['est_buy_usd']:.2f}")
