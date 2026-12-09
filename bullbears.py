# forex_hourly_trading_indicator.py
# Clean Stocks/FX Streamlit dashboard with hourly and daily trading indicators.
# Focus: compressed intraday chart (no weekend/closure gaps), trend-aligned support/resistance reversals,
# 30 EMA crosses, NTD/S/R reversal confirmation, Stocks/FX scanner,
# and chart-level probability trade instructions for easier BUY/SELL decision-making.
# (UPDATED) Structure metric now uses directional red/green trend badges and action/trend alignment text.
# (UPDATED) Chart trade instruction box is moved outside the plot area so it does not block candles/indicators.
# (UPDATED) Symbol lists and scanner tables are alphabetized; Buy/Sell List is split into Daily and Hourly tables.

import gc
import math
import time
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import matplotlib.pyplot as plt
import pytz
from matplotlib.lines import Line2D


# =========================
# App / Styling
# =========================
PACIFIC = pytz.timezone("US/Pacific")
REFRESH_INTERVAL = 120

st.set_page_config(
    page_title="Forex Hourly Trading Indicator",
    page_icon="💱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
#MainMenu, header, footer {visibility: hidden;}
div[data-baseweb="tab-list"] {
    flex-wrap: wrap !important;
    overflow-x: visible !important;
    gap: .45rem !important;
}
div[data-baseweb="tab"] { flex: 0 0 auto !important; }
.small-muted { color: #888; font-size: 0.90rem; }
.signal-buy {
    padding: 0.75rem 1rem; border-radius: 0.75rem;
    background: rgba(0, 150, 80, 0.15); border: 1px solid rgba(0,150,80,0.35);
    font-weight: 700;
}
.signal-sell {
    padding: 0.75rem 1rem; border-radius: 0.75rem;
    background: rgba(220, 40, 40, 0.15); border: 1px solid rgba(220,40,40,0.35);
    font-weight: 700;
}
.signal-wait {
    padding: 0.75rem 1rem; border-radius: 0.75rem;
    background: rgba(160, 160, 160, 0.15); border: 1px solid rgba(160,160,160,0.35);
    font-weight: 700;
}

.prob-guide {
    margin: 0.35rem 0 0.75rem 0;
    padding: 0.75rem 0.85rem;
    border-radius: 0.75rem;
    border: 1px solid rgba(90, 90, 90, 0.22);
    background: rgba(245, 245, 245, 0.70);
    font-size: 0.94rem;
    line-height: 1.35;
}
.prob-buy {
    border-left: 6px solid rgba(0, 150, 80, 0.80);
}
.prob-sell {
    border-left: 6px solid rgba(220, 40, 40, 0.80);
}
.prob-watch {
    border-left: 6px solid rgba(230, 170, 20, 0.90);
}
.prob-wait {
    border-left: 6px solid rgba(130, 130, 130, 0.90);
}
.prob-mini {
    font-size: 0.84rem;
    color: #555;
}


.trend-badge {
    display: inline-block;
    margin-top: 0.25rem;
    padding: 0.22rem 0.55rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    line-height: 1.15;
    white-space: nowrap;
}
.trend-badge-up {
    color: #0f7a3a;
    background: rgba(0, 150, 80, 0.13);
    border: 1px solid rgba(0, 150, 80, 0.30);
}
.trend-badge-down {
    color: #b42318;
    background: rgba(220, 40, 40, 0.13);
    border: 1px solid rgba(220, 40, 40, 0.30);
}
.trend-badge-flat {
    color: #6b7280;
    background: rgba(120, 120, 120, 0.13);
    border: 1px solid rgba(120, 120, 120, 0.30);
}
.alignment-badge {
    display: inline-block;
    margin-top: 0.18rem;
    padding: 0.20rem 0.50rem;
    border-radius: 0.55rem;
    font-size: 0.74rem;
    font-weight: 650;
}
.alignment-ok {
    color: #0f7a3a;
    background: rgba(0, 150, 80, 0.10);
}
.alignment-caution {
    color: #b26a00;
    background: rgba(230, 170, 20, 0.12);
}
.alignment-wait {
    color: #6b7280;
    background: rgba(120, 120, 120, 0.12);
}


/* Compact, two-tab navigation. Prevent sideways overflow on small screens. */
div[data-testid="stTabs"] [data-baseweb="tab-list"]:has(> [data-baseweb="tab"]:nth-child(2):last-child) {
    display: grid !important;
    grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    width: 100% !important;
    min-width: 0 !important;
    overflow: visible !important;
    gap: .5rem !important;
}
div[data-testid="stTabs"] [data-baseweb="tab-list"]:has(> [data-baseweb="tab"]:nth-child(2):last-child) > [data-baseweb="tab"] {
    width: 100% !important;
    min-width: 0 !important;
    height: auto !important;
    justify-content: center !important;
    padding: .65rem .4rem !important;
    white-space: normal !important;
    text-align: center !important;
}
/* Four compact MTF category tabs: one row on desktop, two on mobile. */
div[data-testid="stTabs"] [data-baseweb="tab-list"]:has(> [data-baseweb="tab"]:nth-child(4):last-child) {
    display: grid !important;
    grid-template-columns: repeat(4, minmax(0, 1fr)) !important;
    width: 100% !important;
    min-width: 0 !important;
    overflow: visible !important;
    gap: .35rem !important;
}
div[data-testid="stTabs"] [data-baseweb="tab-list"]:has(> [data-baseweb="tab"]:nth-child(4):last-child) > [data-baseweb="tab"] {
    min-width: 0 !important;
    width: 100% !important;
    height: auto !important;
    white-space: normal !important;
    text-align: center !important;
    justify-content: center !important;
    padding: .55rem .3rem !important;
}
@media (max-width: 680px) {
    div[data-testid="stTabs"] [data-baseweb="tab-list"]:has(> [data-baseweb="tab"]:nth-child(4):last-child) {
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    }
}
</style>
""",
    unsafe_allow_html=True,
)

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 140,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "0.25",
        "axes.linewidth": 0.9,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "grid.alpha": 0.18,
        "grid.linewidth": 0.8,
        "legend.fontsize": 8,
        "legend.framealpha": 0.70,
        "legend.fancybox": True,
        "lines.linewidth": 1.55,
    }
)


# =========================
# Universe / helpers
# =========================
FOREX_UNIVERSE = [
    "EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "NZDUSD=X", "USDCAD=X", "USDCHF=X",
    "EURJPY=X", "GBPJPY=X", "AUDJPY=X", "CADJPY=X", "CHFJPY=X", "NZDJPY=X",
    "EURGBP=X", "EURCAD=X", "EURAUD=X", "EURNZD=X", "GBPCAD=X", "GBPAUD=X", "GBPNZD=X",
    "AUDCAD=X", "AUDNZD=X", "NZDCAD=X", "EURCHF=X", "GBPCHF=X", "AUDCHF=X", "CADCHF=X",
    "USDHKD=X", "EURHKD=X", "GBPHKD=X", "HKDJPY=X",
]

STOCK_UNIVERSE = sorted([
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOG", "GOOGL", "META", "TSLA", "AMD", "AVGO",
    "NFLX", "PLTR", "HOOD", "MARA", "SMCI", "ORCL", "IBM", "JPM", "BAC", "GS", "SITM",
    "SPY", "QQQ", "DIA", "IWM", "VOO", "TLT", "GLD", "SLV", "USO", "GUSH",
    "TSM", "BABA", "AAL", "DAL", "URI", "MP", "QUBT", "BBAI", "SPGI", "VTWG",
])

ASSET_UNIVERSES = {
    "Forex": sorted(FOREX_UNIVERSE),
    "Stocks": sorted(STOCK_UNIVERSE),
}

def _sort_symbols_alpha(symbols) -> list[str]:
    """Return symbols sorted alphabetically, ignoring None/blank values."""
    try:
        return sorted([str(s) for s in symbols if str(s).strip()])
    except Exception:
        return []


def _sort_table_alphabetically(df: pd.DataFrame, timeframe_first: bool = True) -> pd.DataFrame:
    """Sort display tables by symbol A-Z, optionally keeping Daily rows before Hourly rows."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    sort_cols = []
    ascending = []
    if timeframe_first and "Timeframe" in out.columns:
        timeframe_order = {"Daily": 0, "Hourly": 1}
        out["_TimeframeAlphaOrder"] = out["Timeframe"].map(timeframe_order).fillna(9)
        sort_cols.append("_TimeframeAlphaOrder")
        ascending.append(True)
    if "Symbol" in out.columns:
        sort_cols.append("Symbol")
        ascending.append(True)
    if "State" in out.columns:
        state_order = {
            "BUY CONFIRMED": 0, "SELL CONFIRMED": 0,
            "BUY SETUP": 1, "SELL SETUP": 1,
            "WAIT": 4, "ERROR": 9,
        }
        out["_StateAlphaOrder"] = out["State"].map(state_order).fillna(8)
        sort_cols.append("_StateAlphaOrder")
        ascending.append(True)
    if sort_cols:
        out = out.sort_values(sort_cols, ascending=ascending, kind="mergesort")
    return out.drop(columns=[c for c in out.columns if str(c).startswith("_")], errors="ignore")


def auto_refresh() -> None:
    if "last_refresh" not in st.session_state:
        st.session_state.last_refresh = time.time()
    elif time.time() - st.session_state.last_refresh > REFRESH_INTERVAL:
        st.session_state.last_refresh = time.time()
        try:
            st.rerun()
        except Exception:
            try:
                st.experimental_rerun()
            except Exception:
                pass


def pip_size(symbol: str) -> float:
    """Small display/trading increment.

    FX pairs use conventional pip size; stocks/ETFs use cents. The app uses
    this as a default tolerance unit for support/resistance and pullback checks.
    """
    s = str(symbol).upper()
    if "=X" not in s:
        return 0.01
    return 0.01 if "JPY" in s else 0.0001


def fmt_price(symbol: str, value) -> str:
    try:
        v = float(value)
    except Exception:
        return "n/a"
    if not np.isfinite(v):
        return "n/a"
    s = str(symbol).upper()
    if "=X" in s:
        return f"{v:.3f}" if "JPY" in s else f"{v:.5f}"
    return f"${v:,.2f}"


def fmt_pips(symbol: str, value) -> str:
    try:
        v = float(value)
    except Exception:
        return "n/a"
    ps = pip_size(symbol)
    return f"{v / ps:.1f} pips"


def safe_float(value, default=np.nan) -> float:
    try:
        out = float(np.squeeze(value))
    except Exception:
        return default
    return out if np.isfinite(out) else default


def coerce_series(obj, index=None) -> pd.Series:
    if obj is None:
        return pd.Series(dtype=float, index=index)
    if isinstance(obj, pd.Series):
        s = obj.copy()
    elif isinstance(obj, pd.DataFrame):
        numeric_cols = [c for c in obj.columns if pd.api.types.is_numeric_dtype(obj[c])]
        s = obj[numeric_cols[0]].copy() if numeric_cols else pd.Series(dtype=float, index=index)
    else:
        s = pd.Series(obj, index=index)
    return pd.to_numeric(s, errors="coerce")


def flatten_yf_columns(df: pd.DataFrame, ticker: str = "") -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        wanted = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
        if ticker:
            for level in range(out.columns.nlevels):
                values = [str(v).upper() for v in out.columns.get_level_values(level)]
                if str(ticker).upper() in values:
                    try:
                        out = out.xs(ticker, axis=1, level=level, drop_level=True)
                        break
                    except Exception:
                        pass
        if isinstance(out.columns, pd.MultiIndex):
            for level in range(out.columns.nlevels):
                values = set(map(str, out.columns.get_level_values(level)))
                if wanted.intersection(values):
                    out.columns = out.columns.get_level_values(level)
                    break
        if isinstance(out.columns, pd.MultiIndex):
            out.columns = ["_".join(map(str, c)).strip("_") for c in out.columns.to_flat_index()]
    out.columns = [str(c) for c in out.columns]
    return out


def ensure_pacific_index(df_or_series):
    if df_or_series is None or len(df_or_series) == 0:
        return df_or_series
    out = df_or_series.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index, errors="coerce")
        out = out.loc[out.index.notna()]
    if len(out) == 0:
        return out
    try:
        if out.index.tz is None:
            out.index = out.index.tz_localize("UTC")
        out.index = out.index.tz_convert(PACIFIC)
    except Exception:
        try:
            out.index = out.index.tz_localize(PACIFIC)
        except Exception:
            pass
    return out.sort_index()


@st.cache_data(ttl=120, max_entries=300, show_spinner=False)
def fetch_market_ohlc(symbol: str, period: str = "5d", interval: str = "15m") -> pd.DataFrame:
    """Fetch real trading bars only. Do not forward-fill weekend/closure gaps."""
    two_hour = interval == "2h"   # Yahoo has no 2-hour bars: pair up 1-hour bars on even UTC hours
    df = yf.download(symbol, period=period, interval="60m" if two_hour else interval, progress=False, auto_adjust=False)
    df = flatten_yf_columns(df, ticker=symbol)
    needed = ["Open", "High", "Low", "Close"]
    if df.empty or any(c not in df.columns for c in needed):
        return pd.DataFrame(columns=needed + ["Volume"])
    if two_hour:
        df.index = pd.DatetimeIndex(df.index).tz_convert("UTC")
        agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
        if "Volume" in df.columns:
            agg["Volume"] = "sum"
        df = df[list(agg)].resample("2h").agg(agg).dropna(subset=needed)
    cols = needed + (["Volume"] if "Volume" in df.columns else [])
    out = df[cols].apply(pd.to_numeric, errors="coerce")
    out = out.dropna(subset=needed)
    if "Volume" not in out.columns:
        out["Volume"] = 0.0
    out = ensure_pacific_index(out)
    out = out[~out.index.duplicated(keep="last")]
    return out.sort_index()


# =========================
# Indicators
# =========================
def ema(series: pd.Series, span: int) -> pd.Series:
    s = coerce_series(series)
    return s.ewm(span=int(span), adjust=False, min_periods=1).mean()


def wma(series: pd.Series, length: int) -> pd.Series:
    s = coerce_series(series)
    n = int(max(1, length))
    weights = np.arange(1, n + 1, dtype=float)

    def _calc(x):
        x = np.asarray(x, dtype=float)
        if len(x) != n or np.any(~np.isfinite(x)):
            return np.nan
        return float(np.dot(x, weights) / weights.sum())

    return s.rolling(n, min_periods=n).apply(_calc, raw=True)


def hma(series: pd.Series, length: int = 55) -> pd.Series:
    n = int(max(2, length))
    half = max(1, n // 2)
    root = max(1, int(math.sqrt(n)))
    return wma(2 * wma(series, half) - wma(series, n), root)


def true_range(df: pd.DataFrame) -> pd.Series:
    high = coerce_series(df["High"])
    low = coerce_series(df["Low"])
    close = coerce_series(df["Close"])
    return pd.concat([(high - low).abs(), (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    return true_range(df).ewm(alpha=1 / int(period), adjust=False, min_periods=1).mean()


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = coerce_series(df["High"])
    low = coerce_series(df["Low"])
    close = coerce_series(df["Close"])

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)

    tr = true_range(df)
    atr_val = tr.ewm(alpha=1 / int(period), adjust=False, min_periods=1).mean().replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1 / int(period), adjust=False, min_periods=1).mean() / atr_val
    minus_di = 100 * minus_dm.ewm(alpha=1 / int(period), adjust=False, min_periods=1).mean() / atr_val
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / int(period), adjust=False, min_periods=1).mean()


def bollinger(series: pd.Series, window: int = 20, mult: float = 2.0):
    s = coerce_series(series)
    mid = s.rolling(window, min_periods=max(2, window // 3)).mean()
    sd = s.rolling(window, min_periods=max(2, window // 3)).std()
    return mid, mid + mult * sd, mid - mult * sd


def regression_line(series: pd.Series, lookback: int):
    s = coerce_series(series).dropna()
    if len(s) < 2:
        return pd.Series(dtype=float), np.nan, np.nan
    lb = int(max(2, lookback))
    ss = s.iloc[-lb:]
    x = np.arange(len(ss), dtype=float)
    y = ss.to_numpy(dtype=float)
    m, b = np.polyfit(x, y, 1)
    yhat = pd.Series(m * x + b, index=ss.index)
    ss_res = np.sum((y - yhat.to_numpy()) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return yhat, float(m), float(r2)


def rolling_regression_slope(series: pd.Series, window: int) -> pd.Series:
    s = coerce_series(series).astype(float)
    win = int(max(3, window))

    def _slope(y):
        y = pd.Series(y).dropna()
        if len(y) < 3:
            return np.nan
        x = np.arange(len(y), dtype=float)
        try:
            m, _ = np.polyfit(x, y.to_numpy(dtype=float), 1)
            return float(m)
        except Exception:
            return np.nan

    return s.rolling(win, min_periods=max(3, win // 3)).apply(_slope, raw=False)


def normalized_trend(close: pd.Series, window: int = 60) -> pd.Series:
    s = coerce_series(close).astype(float)
    slope = rolling_regression_slope(s, window)
    vol = s.rolling(window, min_periods=max(5, window // 3)).std().replace(0, np.nan)
    return pd.Series(np.tanh((slope * window / vol) / 2.0), index=s.index).clip(-1, 1)


def normalized_price(close: pd.Series, window: int = 60, smooth_span: int = 9) -> pd.Series:
    s = coerce_series(close).astype(float)
    mean = s.rolling(window, min_periods=max(5, window // 3)).mean()
    sd = s.rolling(window, min_periods=max(5, window // 3)).std().replace(0, np.nan)
    raw = pd.Series(np.tanh(((s - mean) / sd) / 2.0), index=s.index).clip(-1, 1)
    return raw.ewm(span=max(1, int(smooth_span)), adjust=False, min_periods=1).mean().clip(-1, 1)


def sr_reversal_index(df: pd.DataFrame, lookback: int = 60, smooth_span: int = 8) -> pd.Series:
    close = coerce_series(df["Close"])
    low = coerce_series(df["Low"])
    high = coerce_series(df["High"])
    lb = int(max(10, lookback))
    support = low.rolling(lb, min_periods=max(5, lb // 3)).min()
    resistance = high.rolling(lb, min_periods=max(5, lb // 3)).max()
    rng = (resistance - support).replace(0, np.nan)
    position = ((close - support) / rng * 2.0 - 1.0).clip(-1, 1)
    impulse = close.diff().ewm(span=max(2, smooth_span), adjust=False, min_periods=1).mean()
    impulse_scale = close.diff().abs().rolling(lb, min_periods=max(5, lb // 3)).mean().replace(0, np.nan)
    impulse_norm = np.tanh((impulse / impulse_scale) / 2.0)
    idx = (0.75 * position + 0.25 * impulse_norm).clip(-1, 1)
    return idx.ewm(span=max(1, int(smooth_span)), adjust=False, min_periods=1).mean().clip(-1, 1)


def support_resistance(df: pd.DataFrame, lookback: int = 120):
    lb = int(max(10, min(lookback, len(df))))
    if len(df) == 0:
        return np.nan, np.nan
    low = safe_float(df["Low"].iloc[-lb:].min())
    high = safe_float(df["High"].iloc[-lb:].max())
    return low, high


def recent_cross_up(a: pd.Series, b: pd.Series, lookback: int):
    aa = coerce_series(a)
    bb = coerce_series(b)
    cross = (aa.shift(1) <= bb.shift(1)) & (aa > bb)
    recent = cross.tail(int(max(1, lookback)))
    if recent.any():
        pos = np.where(recent.to_numpy())[0][-1]
        bars_since = len(recent) - 1 - pos
        ts = recent.index[pos]
        return True, int(bars_since), ts
    return False, None, None


def recent_cross_down(a: pd.Series, b: pd.Series, lookback: int):
    aa = coerce_series(a)
    bb = coerce_series(b)
    cross = (aa.shift(1) >= bb.shift(1)) & (aa < bb)
    recent = cross.tail(int(max(1, lookback)))
    if recent.any():
        pos = np.where(recent.to_numpy())[0][-1]
        bars_since = len(recent) - 1 - pos
        ts = recent.index[pos]
        return True, int(bars_since), ts
    return False, None, None


def trend_sr_reversal_signals(
    df: pd.DataFrame,
    trend_slope: float,
    sr_lookback: int,
    touch_lookback: int,
    confirm_bars: int,
    touch_tolerance_pips: float,
    cooldown: int,
    symbol: str,
):
    """Return boolean Series for trend-aligned bullish/bearish S/R reversals."""
    idx = df.index
    if df is None or df.empty:
        empty = pd.Series(False, index=idx)
        return empty, empty

    close = coerce_series(df["Close"])
    high = coerce_series(df["High"])
    low = coerce_series(df["Low"])

    lb = int(max(10, sr_lookback))
    support = low.rolling(lb, min_periods=max(5, lb // 3)).min()
    resistance = high.rolling(lb, min_periods=max(5, lb // 3)).max()
    tol = max(0.0, float(touch_tolerance_pips)) * pip_size(symbol)

    touched_support = (low <= support + tol).rolling(int(max(1, touch_lookback)), min_periods=1).max().astype(bool)
    touched_resistance = (high >= resistance - tol).rolling(int(max(1, touch_lookback)), min_periods=1).max().astype(bool)

    cb = int(max(1, confirm_bars))
    ema30 = ema(close, 30)
    hma55 = hma(close, 55)
    sr_idx = sr_reversal_index(df, sr_lookback, smooth_span=8)

    price_turn_up = (close > close.shift(cb)) & (close > support + tol) & ((close > ema30) | (close > hma55))
    price_turn_down = (close < close.shift(cb)) & (close < resistance - tol) & ((close < ema30) | (close < hma55))
    sr_turn_up = (sr_idx > sr_idx.shift(cb)) & (sr_idx.shift(cb) <= -0.50)
    sr_turn_down = (sr_idx < sr_idx.shift(cb)) & (sr_idx.shift(cb) >= 0.50)

    bullish_raw = (trend_slope >= 0) & touched_support & price_turn_up & sr_turn_up
    bearish_raw = (trend_slope < 0) & touched_resistance & price_turn_down & sr_turn_down

    bullish = apply_cooldown(bullish_raw.fillna(False), cooldown)
    bearish = apply_cooldown(bearish_raw.fillna(False), cooldown)
    return bullish, bearish


def apply_cooldown(signal: pd.Series, cooldown: int) -> pd.Series:
    cooldown = int(max(0, cooldown))
    out = pd.Series(False, index=signal.index)
    last_i = -10**9
    vals = signal.fillna(False).to_numpy(dtype=bool)
    for i, val in enumerate(vals):
        if val and i - last_i > cooldown:
            out.iloc[i] = True
            last_i = i
    return out


def bars_since_last(signal: pd.Series):
    sig = signal.fillna(False)
    if not sig.any():
        return None, None
    arr = sig.to_numpy(dtype=bool)
    pos = np.where(arr)[0][-1]
    return int(len(sig) - 1 - pos), sig.index[pos]


def prepare_indicators(df: pd.DataFrame, cfg: dict, symbol: str) -> pd.DataFrame:
    out = df.copy()
    out["EMA20"] = ema(out["Close"], 20)
    out["EMA30"] = ema(out["Close"], 30)
    out["HMA55"] = hma(out["Close"], 55)
    out["ATR14"] = atr(out, 14)
    out["ADX14"] = adx(out, 14)
    out["BB_MID"], out["BB_UPPER"], out["BB_LOWER"] = bollinger(out["Close"], 20, 2.0)
    out["NTD"] = normalized_trend(out["Close"], cfg["ntd_window"])
    out["NPX"] = normalized_price(out["Close"], cfg["ntd_window"], cfg["npx_smooth"])
    out["SR_REV"] = sr_reversal_index(out, cfg["sr_lookback"], cfg["sr_smooth"])
    return out



def compute_trade_probabilities_and_instruction(symbol: str,
                                                state: str,
                                                bias: str,
                                                last: float,
                                                ema20_last: float,
                                                ema30_last: float,
                                                hma_last: float,
                                                sr_last: float,
                                                ntd_last: float,
                                                adx_last: float,
                                                trend_slope: float,
                                                support: float,
                                                resistance: float,
                                                near_support: bool,
                                                near_resistance: bool,
                                                near_ema30: bool,
                                                near_hma55: bool,
                                                cross_up: bool,
                                                cross_down: bool,
                                                entry_zone: str,
                                                stop_zone: str,
                                                target1: str,
                                                current_structure: str = "Mixed",
                                                sr_delta: float = np.nan,
                                                ntd_delta: float = np.nan) -> dict:
    """
    Convert chart conditions into actionable long/short probability estimates.

    Important: the probability model separates the long-term regression slope from
    the current trade structure. A slightly positive slope should not make a chart
    look bullish when price is trading below the 20 EMA, 30 EMA, and HMA.
    """
    trend_up = bool(np.isfinite(trend_slope) and trend_slope >= 0)
    trend_down = bool(np.isfinite(trend_slope) and trend_slope < 0)

    price_above_ema20 = bool(np.isfinite(last) and np.isfinite(ema20_last) and last >= ema20_last)
    price_below_ema20 = bool(np.isfinite(last) and np.isfinite(ema20_last) and last < ema20_last)
    price_above_ema30 = bool(np.isfinite(last) and np.isfinite(ema30_last) and last >= ema30_last)
    price_below_ema30 = bool(np.isfinite(last) and np.isfinite(ema30_last) and last < ema30_last)
    price_above_hma = bool(np.isfinite(last) and np.isfinite(hma_last) and last >= hma_last)
    price_below_hma = bool(np.isfinite(last) and np.isfinite(hma_last) and last < hma_last)

    bullish_structure = bool(str(current_structure).startswith("Bullish"))
    bearish_structure = bool(str(current_structure).startswith("Bearish"))
    sr_rising = bool(np.isfinite(sr_delta) and sr_delta > 0)
    sr_falling = bool(np.isfinite(sr_delta) and sr_delta < 0)
    ntd_rising = bool(np.isfinite(ntd_delta) and ntd_delta > 0)
    ntd_falling = bool(np.isfinite(ntd_delta) and ntd_delta < 0)

    strong_adx = bool(np.isfinite(adx_last) and adx_last >= 20)
    very_strong_adx = bool(np.isfinite(adx_last) and adx_last >= 25)

    long_score = 10.0
    short_score = 10.0

    # Long-term slope is useful, but it is intentionally a smaller input than
    # current price structure.
    if trend_up:
        long_score += 10
    elif trend_down:
        short_score += 10

    # Current structure is the most important part of the trade read.
    if bullish_structure:
        long_score += 24
        short_score -= 4
    elif bearish_structure:
        short_score += 24
        long_score -= 4
    else:
        long_score += 4
        short_score += 4

    if "BUY CONFIRMED" in str(state):
        long_score += 24
    elif "BUY SETUP" in str(state):
        long_score += 14
    elif "BUY WATCH" in str(state):
        long_score += 8

    if "SELL CONFIRMED" in str(state):
        short_score += 24
    elif "SELL SETUP" in str(state):
        short_score += 14
    elif "SELL WATCH" in str(state):
        short_score += 8

    # EMA/HMA structure. Being below all three should meaningfully reduce long
    # confidence even if the regression slope is slightly positive.
    if price_above_ema20:
        long_score += 6
    if price_below_ema20:
        short_score += 6
        long_score -= 2
    if price_above_ema30:
        long_score += 9
    if price_below_ema30:
        short_score += 9
        long_score -= 3
    if price_above_hma:
        long_score += 8
    if price_below_hma:
        short_score += 8
        long_score -= 3

    if bool(cross_up):
        long_score += 8
    if bool(cross_down):
        short_score += 8

    if np.isfinite(sr_last):
        if sr_last > 0:
            long_score += 7
        if sr_last < 0:
            short_score += 7
        if sr_rising:
            long_score += 5
        if sr_falling:
            short_score += 5
        if sr_last <= -0.50 and (trend_up or bullish_structure):
            long_score += 4  # dip in an otherwise constructive setup
        if sr_last >= 0.50 and (trend_down or bearish_structure):
            short_score += 4  # bounce into resistance in a weak setup

    if np.isfinite(ntd_last):
        if ntd_last > 0:
            long_score += 5
        if ntd_last < 0:
            short_score += 5
        if ntd_rising:
            long_score += 5
        if ntd_falling:
            short_score += 5
        # Penalize longs when NTD is rolling down from an elevated area.
        if ntd_last > 0.25 and ntd_falling and bearish_structure:
            short_score += 4
            long_score -= 4

    if near_support:
        long_score += 5
    if near_resistance:
        short_score += 5
    if near_ema30 or near_hma55:
        long_score += 2
        short_score += 2

    if strong_adx:
        if bullish_structure:
            long_score += 5
        elif bearish_structure:
            short_score += 5
        elif trend_up:
            long_score += 3
        elif trend_down:
            short_score += 3
    if very_strong_adx:
        if bullish_structure:
            long_score += 3
        elif bearish_structure:
            short_score += 3

    # Final safety gates: avoid showing a confident BUY when price is below the
    # main moving-average cluster; avoid showing a confident SELL when price is
    # above it.
    if bearish_structure:
        long_score = min(long_score, 62)
    if bullish_structure:
        short_score = min(short_score, 62)

    long_prob = float(np.clip(long_score, 5, 95))
    short_prob = float(np.clip(short_score, 5, 95))
    confidence = abs(long_prob - short_prob)

    if long_prob >= short_prob + 10 and long_prob >= 70 and bullish_structure:
        action = "BUY"
        instruction = (
            f"BUY/Long: enter near {entry_zone}; stop/invalidate below {stop_zone}; "
            f"first target {target1}. Best when price holds above 30 EMA/HMA after confirmation."
        )
    elif short_prob >= long_prob + 10 and short_prob >= 70 and bearish_structure:
        action = "SELL"
        instruction = (
            f"SELL/Short: enter near {entry_zone}; stop/invalidate above {stop_zone}; "
            f"first target {target1}. Best after rejection from resistance or failure below 30 EMA/HMA."
        )
    elif long_prob >= short_prob + 6 and long_prob >= 58 and not bearish_structure:
        action = "BUY WATCH"
        instruction = (
            f"BUY WATCH: wait for price to reclaim/hold 30 EMA and HMA. Ideal entry zone {entry_zone}; "
            f"invalidation {stop_zone}; target {target1}."
        )
    elif short_prob >= long_prob + 6 and short_prob >= 58 and not bullish_structure:
        action = "SELL WATCH"
        instruction = (
            f"SELL WATCH: current structure is weak. Look for rejection/failure near 30 EMA/HMA or resistance. "
            f"Ideal entry zone {entry_zone}; invalidation {stop_zone}; target {target1}."
        )
    elif bearish_structure and long_prob >= short_prob:
        action = "WAIT / SELL WATCH"
        instruction = (
            "WAIT / SELL WATCH: price is below the EMA/HMA structure, so avoid buying until price reclaims "
            "30 EMA and HMA. Watch for a rejection continuation lower."
        )
    elif bullish_structure and short_prob > long_prob:
        action = "WAIT / BUY WATCH"
        instruction = (
            "WAIT / BUY WATCH: price is above the EMA/HMA structure, so avoid shorting until price loses "
            "30 EMA and HMA. Watch for a pullback hold."
        )
    else:
        action = "WAIT"
        instruction = (
            "WAIT: long/short probabilities are not sufficiently separated or current structure is mixed. "
            "Avoid forcing a trade until price confirms direction."
        )

    return {
        "Trade Action": action,
        "Trade Instruction": instruction,
        "Long Probability": long_prob,
        "Short Probability": short_prob,
        "Probability Edge": confidence,
    }



def probability_trade_read(trade: dict) -> dict:
    """Translate long/short probabilities into a simple trade plan users can read quickly."""
    long_prob = safe_float(trade.get("Long Probability"))
    short_prob = safe_float(trade.get("Short Probability"))
    edge = safe_float(trade.get("Probability Edge"))
    action = str(trade.get("Trade Action", "WAIT") or "WAIT").upper()
    state = str(trade.get("State", "WAIT") or "WAIT").upper()

    if long_prob >= 75 and edge >= 12 and long_prob > short_prob:
        symbol_icon = "🟢▲"
        css = "prob-guide prob-buy"
        read = "BUY / Long favored"
        usage = "Long probability has a clear edge. Look for a pullback hold or close above 30 EMA/HMA before entry."
    elif short_prob >= 75 and edge >= 12 and short_prob > long_prob:
        symbol_icon = "🔴▼"
        css = "prob-guide prob-sell"
        read = "SELL / Short favored"
        usage = "Short probability has a clear edge. Look for resistance rejection or a close below 30 EMA/HMA before entry."
    elif long_prob >= 60 and long_prob >= short_prob and edge >= 5:
        symbol_icon = "🟡▲"
        css = "prob-guide prob-watch"
        read = "BUY Watch"
        usage = "Long side is improving, but confirmation is still needed. Avoid chasing; wait for support/EMA hold."
    elif short_prob >= 60 and short_prob > long_prob and edge >= 5:
        symbol_icon = "🟡▼"
        css = "prob-guide prob-watch"
        read = "SELL Watch"
        usage = "Short side is improving, but confirmation is still needed. Avoid chasing; wait for resistance/EMA rejection."
    else:
        symbol_icon = "⏳"
        css = "prob-guide prob-wait"
        read = "WAIT"
        usage = "Probabilities are mixed or too close. Do not force a trade until one side reaches a clearer edge."

    if edge < 8:
        risk_note = "Low edge: use as watchlist only."
    elif edge < 15:
        risk_note = "Moderate edge: wait for price confirmation."
    else:
        risk_note = "Clear edge: still use the listed stop/invalidation."

    if "CONFIRMED" in state:
        confirmation = "Confirmed setup: the probability edge agrees with a completed chart signal."
    elif "SETUP" in state or "WATCH" in action:
        confirmation = "Setup/watch: wait for the next candle confirmation before entry."
    else:
        confirmation = "No confirmed setup yet."

    return {
        "Icon": symbol_icon,
        "Read": read,
        "CSS": css,
        "Usage": usage,
        "Risk Note": risk_note,
        "Confirmation": confirmation,
        "Long Probability": long_prob,
        "Short Probability": short_prob,
        "Probability Edge": edge,
    }


def render_probability_action_panel(trade: dict, view_label: str = "Chart") -> None:
    """Compact user-facing probability interpretation panel shown above each chart."""
    read = probability_trade_read(trade)
    plan_note = ("WATCH-ONLY hypothetical levels; not a trade signal. "
                 if trade.get("Plan Indicative", False) else "")
    st.markdown(
        f"""
<div class="{read['CSS']}">
  <b>{read['Icon']} {view_label} Probability Trade Plan: {read['Read']}</b><br>
  Long: <b>{read['Long Probability']:.0f}%</b> &nbsp; | &nbsp;
  Short: <b>{read['Short Probability']:.0f}%</b> &nbsp; | &nbsp;
  Edge: <b>{read['Probability Edge']:.0f}%</b><br>
  <span class="prob-mini">{read['Usage']} {read['Confirmation']} {read['Risk Note']}</span><br>
  <span class="prob-mini">{plan_note}Entry: <b>{trade.get('Entry Zone', 'Wait')}</b> &nbsp; | &nbsp;
  Stop/Invalidation: <b>{trade.get('Stop / Invalidation', 'n/a')}</b> &nbsp; | &nbsp;
  Target: <b>{trade.get('Target 1', 'n/a')}</b></span>
</div>
""",
        unsafe_allow_html=True,
    )


def probability_bar_values(trade: dict) -> tuple[float, float, float]:
    """Return sanitized long/short/edge values for chart annotation."""
    long_prob = float(np.clip(safe_float(trade.get("Long Probability")), 0, 100))
    short_prob = float(np.clip(safe_float(trade.get("Short Probability")), 0, 100))
    edge = float(abs(long_prob - short_prob))
    return long_prob, short_prob, edge



def trade_trend_alignment(trade: dict) -> dict:
    """Describe whether the trade action and current trend direction agree.

    This keeps the UI from showing a bearish structure with a green/up-looking
    trend badge, which can make SELL setups look bullish.
    """
    action = str(trade.get("Trade Action", "WAIT") or "WAIT").upper()
    trend_dir = str(trade.get("Trend Direction", "Mixed") or "Mixed")
    slope = safe_float(trade.get("Trend Slope"))
    structure = str(trade.get("Current Structure", "") or "")

    if np.isfinite(slope):
        if slope > 0:
            icon = "↑"
            trend_class = "trend-badge-up"
            slope_dir = "Upward"
        elif slope < 0:
            icon = "↓"
            trend_class = "trend-badge-down"
            slope_dir = "Downward"
        else:
            icon = "→"
            trend_class = "trend-badge-flat"
            slope_dir = "Flat"
    else:
        icon = "→"
        trend_class = "trend-badge-flat"
        slope_dir = "Mixed"

    # Prefer the numeric slope direction over a stale text value if they differ.
    if slope_dir in ("Upward", "Downward", "Flat"):
        trend_dir_display = slope_dir
    else:
        trend_dir_display = trend_dir

    if "BUY" in action and trend_dir_display == "Upward":
        align_text = "BUY aligned with upward trend"
        align_class = "alignment-ok"
    elif "SELL" in action and trend_dir_display == "Downward":
        align_text = "SELL aligned with downward trend"
        align_class = "alignment-ok"
    elif action == "WAIT" or "WAIT" in action:
        align_text = "WAIT until trend and structure align"
        align_class = "alignment-wait"
    elif "BUY" in action and trend_dir_display == "Downward":
        align_text = "Caution: BUY conflicts with downward trend"
        align_class = "alignment-caution"
    elif "SELL" in action and trend_dir_display == "Upward":
        align_text = "Caution: SELL conflicts with upward trend"
        align_class = "alignment-caution"
    else:
        align_text = "Check chart confirmation"
        align_class = "alignment-caution"

    return {
        "Icon": icon,
        "Trend Direction": trend_dir_display,
        "Trend Class": trend_class,
        "Alignment Text": align_text,
        "Alignment Class": align_class,
        "Trend Slope": slope,
        "Structure": structure,
    }


def render_structure_trend_badge(container, trade: dict) -> None:
    """Render trend/structure alignment without Streamlit's green metric delta arrow."""
    info = trade_trend_alignment(trade)
    slope = info["Trend Slope"]
    slope_txt = f"{slope:.7f}/bar" if np.isfinite(slope) else "n/a"
    container.markdown(
        f'''
<div class="trend-badge {info['Trend Class']}">
  {info['Icon']} Trend {info['Trend Direction']} • {slope_txt}
</div><br>
<div class="alignment-badge {info['Alignment Class']}">
  {info['Alignment Text']}
</div>
''',
        unsafe_allow_html=True,
    )



def classify_trade(symbol: str, df: pd.DataFrame, trend_slope: float, cfg: dict) -> dict:
    if df.empty:
        return {"State": "NO DATA", "Bias": "None", "Reason": "No bars returned."}

    close = coerce_series(df["Close"])
    last = safe_float(close.iloc[-1])
    ema20_last = safe_float(df["EMA20"].iloc[-1])
    ema30_last = safe_float(df["EMA30"].iloc[-1])
    hma_last = safe_float(df["HMA55"].iloc[-1])
    sr_last = safe_float(df["SR_REV"].iloc[-1])
    ntd_last = safe_float(df["NTD"].iloc[-1])
    adx_last = safe_float(df["ADX14"].iloc[-1])
    support, resistance = support_resistance(df, cfg["sr_lookback"])

    # Short recent deltas help detect whether S/R and NTD are improving or rolling over.
    sr_series = coerce_series(df["SR_REV"]).dropna()
    ntd_series = coerce_series(df["NTD"]).dropna()
    sr_delta = safe_float(sr_series.iloc[-1] - sr_series.iloc[-4]) if len(sr_series) >= 4 else np.nan
    ntd_delta = safe_float(ntd_series.iloc[-1] - ntd_series.iloc[-4]) if len(ntd_series) >= 4 else np.nan
    sr_rising = bool(np.isfinite(sr_delta) and sr_delta > 0)
    sr_falling = bool(np.isfinite(sr_delta) and sr_delta < 0)
    ntd_rising = bool(np.isfinite(ntd_delta) and ntd_delta > 0)
    ntd_falling = bool(np.isfinite(ntd_delta) and ntd_delta < 0)

    cross_up, cross_up_bars, cross_up_time = recent_cross_up(close, df["EMA30"], cfg["cross_lookback"])
    cross_down, cross_down_bars, cross_down_time = recent_cross_down(close, df["EMA30"], cfg["cross_lookback"])

    bull_sig, bear_sig = trend_sr_reversal_signals(
        df,
        trend_slope=trend_slope,
        sr_lookback=cfg["sr_lookback"],
        touch_lookback=cfg["touch_lookback"],
        confirm_bars=cfg["confirm_bars"],
        touch_tolerance_pips=cfg["touch_tol_pips"],
        cooldown=cfg["cooldown"],
        symbol=symbol,
    )
    bull_bars, bull_time = bars_since_last(bull_sig.tail(cfg["signal_lookback"]))
    bear_bars, bear_time = bars_since_last(bear_sig.tail(cfg["signal_lookback"]))

    dist_support = last - support if np.isfinite(support) else np.nan
    dist_resistance = resistance - last if np.isfinite(resistance) else np.nan
    near_support = np.isfinite(dist_support) and dist_support <= cfg["pullback_tol_pips"] * pip_size(symbol)
    near_resistance = np.isfinite(dist_resistance) and dist_resistance <= cfg["pullback_tol_pips"] * pip_size(symbol)
    near_ema30 = abs(last - ema30_last) <= cfg["pullback_tol_pips"] * pip_size(symbol) if np.isfinite(ema30_last) else False
    near_hma55 = abs(last - hma_last) <= cfg["pullback_tol_pips"] * pip_size(symbol) if np.isfinite(hma_last) else False

    trend_up = bool(np.isfinite(trend_slope) and trend_slope >= 0)
    trend_down = bool(np.isfinite(trend_slope) and trend_slope < 0)

    price_above_ema20 = bool(np.isfinite(last) and np.isfinite(ema20_last) and last >= ema20_last)
    price_below_ema20 = bool(np.isfinite(last) and np.isfinite(ema20_last) and last < ema20_last)
    price_above_ema30 = bool(np.isfinite(last) and np.isfinite(ema30_last) and last >= ema30_last)
    price_below_ema30 = bool(np.isfinite(last) and np.isfinite(ema30_last) and last < ema30_last)
    price_above_hma = bool(np.isfinite(last) and np.isfinite(hma_last) and last >= hma_last)
    price_below_hma = bool(np.isfinite(last) and np.isfinite(hma_last) and last < hma_last)

    above_count = int(price_above_ema20) + int(price_above_ema30) + int(price_above_hma)
    below_count = int(price_below_ema20) + int(price_below_ema30) + int(price_below_hma)

    if below_count >= 3:
        current_structure = "Bearish — below 20/30 EMA and HMA"
    elif above_count >= 3:
        current_structure = "Bullish — above 20/30 EMA and HMA"
    elif below_count >= 2:
        current_structure = "Weak / Bearish pullback"
    elif above_count >= 2:
        current_structure = "Constructive / Bullish pullback"
    else:
        current_structure = "Mixed"

    bearish_structure = current_structure.startswith("Bearish") or current_structure.startswith("Weak")
    bullish_structure = current_structure.startswith("Bullish") or current_structure.startswith("Constructive")

    # Trade state is based on current structure first and regression slope second.
    # This prevents a slightly positive daily slope from overriding a clearly weak
    # price structure below EMA/HMA.
    if bullish_structure and trend_up and bull_bars is not None and cross_up and sr_last >= 0:
        state = "BUY CONFIRMED"
        bias = "Long"
        reason = "Bullish structure + upward trend + support reversal + recent 30 EMA cross upward."
    elif bullish_structure and (near_support or near_ema30 or near_hma55 or sr_rising or ntd_rising) and not ntd_falling:
        state = "BUY SETUP"
        bias = "Long"
        reason = "Constructive structure; wait for support/EMA/HMA hold or upward confirmation."
    elif bearish_structure and (bear_bars is not None or cross_down) and (sr_last <= 0 or sr_falling or ntd_falling):
        state = "SELL CONFIRMED" if trend_down else "SELL SETUP"
        bias = "Short"
        reason = "Bearish structure below EMA/HMA with rejection/weakening confirmation."
    elif bearish_structure and (near_resistance or near_ema30 or near_hma55 or sr_falling or ntd_falling):
        state = "SELL SETUP"
        bias = "Short"
        reason = "Weak structure below EMA/HMA; watch for resistance/EMA/HMA rejection."
    elif trend_up and not bearish_structure and (near_support or near_ema30 or near_hma55) and sr_last > -0.75:
        state = "BUY SETUP"
        bias = "Long"
        reason = "Uptrend pullback near support/EMA/HMA; wait for upward confirmation."
    elif trend_down and not bullish_structure and (near_resistance or near_ema30 or near_hma55) and sr_last < 0.75:
        state = "SELL SETUP"
        bias = "Short"
        reason = "Downtrend pullback near resistance/EMA/HMA; wait for downward confirmation."
    else:
        state = "WAIT"
        bias = "Neutral"
        if bearish_structure and trend_up:
            reason = "Long-term slope is upward, but current price structure is weak below EMA/HMA; avoid buying until reclaim."
        elif bullish_structure and trend_down:
            reason = "Long-term slope is downward, but current price structure is constructive above EMA/HMA; avoid shorting until breakdown."
        else:
            reason = "No clean trend-aligned pullback/reversal confirmation."

    atr_last = safe_float(df["ATR14"].iloc[-1])
    if bias == "Long":
        entry_zone = f"{fmt_price(symbol, min(last, ema30_last))}–{fmt_price(symbol, max(last, ema30_last))}"
        stop_zone = fmt_price(symbol, min(support, last - 1.2 * atr_last) if np.isfinite(atr_last) and np.isfinite(support) else support)
        target1 = fmt_price(symbol, min(resistance, last + 1.5 * atr_last) if np.isfinite(atr_last) and np.isfinite(resistance) else resistance)
    elif bias == "Short":
        entry_zone = f"{fmt_price(symbol, min(last, ema30_last))}–{fmt_price(symbol, max(last, ema30_last))}"
        stop_zone = fmt_price(symbol, max(resistance, last + 1.2 * atr_last) if np.isfinite(atr_last) and np.isfinite(resistance) else resistance)
        target1 = fmt_price(symbol, max(support, last - 1.5 * atr_last) if np.isfinite(atr_last) and np.isfinite(support) else support)
    else:
        # Neutral / WAIT charts still get an *indicative* planning scenario.
        # This is not an entry recommendation or a confirmed trade.
        plan_direction = (
            "Long" if above_count > below_count else
            "Short" if below_count > above_count else
            "Long" if trend_up else "Short"
        )
        reference_ema = ema30_last if np.isfinite(ema30_last) else last
        entry_zone = f"{fmt_price(symbol, min(last, reference_ema))}–{fmt_price(symbol, max(last, reference_ema))}"
        volatility = atr_last if np.isfinite(atr_last) and atr_last > 0 else max(abs(last) * 0.002, pip_size(symbol) * 10)
        entry_mid = (last + reference_ema) / 2
        if plan_direction == "Long":
            candidate_stop = min(support, last - 1.2 * volatility) if np.isfinite(support) else last - 1.2 * volatility
            candidate_target = min(resistance, last + 1.5 * volatility) if np.isfinite(resistance) else last + 1.5 * volatility
            stop_zone = fmt_price(symbol, min(candidate_stop, entry_mid - 0.5 * volatility))
            target1 = fmt_price(symbol, max(candidate_target, entry_mid + 0.5 * volatility))
        else:
            candidate_stop = max(resistance, last + 1.2 * volatility) if np.isfinite(resistance) else last + 1.2 * volatility
            candidate_target = max(support, last - 1.5 * volatility) if np.isfinite(support) else last - 1.5 * volatility
            stop_zone = fmt_price(symbol, max(candidate_stop, entry_mid + 0.5 * volatility))
            target1 = fmt_price(symbol, min(candidate_target, entry_mid - 0.5 * volatility))

    # Keep direction metadata separate from the original trade signal.
    # A WAIT chart stays WAIT; any levels shown are for planning only.
    plan_direction = bias if bias in ("Long", "Short") else plan_direction
    plan_indicative = (bias == "Neutral")

    probability_info = compute_trade_probabilities_and_instruction(
        symbol=symbol,
        state=state,
        bias=bias,
        last=last,
        ema20_last=ema20_last,
        ema30_last=ema30_last,
        hma_last=hma_last,
        sr_last=sr_last,
        ntd_last=ntd_last,
        adx_last=adx_last,
        trend_slope=trend_slope,
        support=support,
        resistance=resistance,
        near_support=near_support,
        near_resistance=near_resistance,
        near_ema30=near_ema30,
        near_hma55=near_hma55,
        cross_up=cross_up,
        cross_down=cross_down,
        entry_zone=entry_zone,
        stop_zone=stop_zone,
        target1=target1,
        current_structure=current_structure,
        sr_delta=sr_delta,
        ntd_delta=ntd_delta,
    )

    # An individual snapshot cannot establish the exact historical moment the
    # entire multi-condition classification first became confirmed. Preserve
    # the most recent underlying reversal/crossover trigger instead; the UI
    # labels this clearly as a trigger estimate, not a backtested confirmation.
    if state == "BUY CONFIRMED":
        event_times = [t for t in (bull_time, cross_up_time) if t is not None]
    elif state == "SELL CONFIRMED":
        event_times = [t for t in (bear_time, cross_down_time) if t is not None]
    else:
        event_times = []
    confirmation_trigger_time = max(event_times) if event_times else None

    return {
        **probability_info,
        "State": state,
        "Bias": bias,
        "Reason": reason,
        "Confirmation Trigger Time": confirmation_trigger_time,
        "Last Bar Timestamp": df.index[-1],
        "Last Close": last,
        "Current Structure": current_structure,
        "Trend Direction": "Upward" if trend_up else "Downward",
        "Trend Slope": trend_slope,
        "S/R Reversal": sr_last,
        "S/R Delta": sr_delta,
        "NTD": ntd_last,
        "NTD Delta": ntd_delta,
        "ADX": adx_last,
        "Support": support,
        "Resistance": resistance,
        "Near Support": bool(near_support),
        "Near Resistance": bool(near_resistance),
        "Near 30 EMA": bool(near_ema30),
        "Near HMA55": bool(near_hma55),
        "Price Above 20 EMA": bool(price_above_ema20),
        "Price Above 30 EMA": bool(price_above_ema30),
        "Price Above HMA55": bool(price_above_hma),
        "30 EMA Cross Up": bool(cross_up),
        "Bars Since 30 EMA Cross Up": cross_up_bars,
        "30 EMA Cross Down": bool(cross_down),
        "Bars Since 30 EMA Cross Down": cross_down_bars,
        "Bull S/R Bars": bull_bars,
        "Bear S/R Bars": bear_bars,
        "Entry Zone": entry_zone,
        "Stop / Invalidation": stop_zone,
        "Target 1": target1,
        "Plan Direction": plan_direction,
        "Plan Indicative": plan_indicative,
    }


# =========================
# Plotting
# =========================
def compressed_x(df: pd.DataFrame) -> np.ndarray:
    return np.arange(len(df), dtype=float)


def set_time_ticks(ax, df: pd.DataFrame, max_ticks: int = 9, right_padding: int = 8) -> None:
    if df.empty:
        return
    n = len(df)
    tick_count = min(max_ticks, n)
    if tick_count <= 1:
        ticks = [0]
    else:
        ticks = np.linspace(0, n - 1, tick_count).astype(int)
    labels = [df.index[i].strftime("%m-%d %H:%M") for i in ticks]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=0, ha="center")
    ax.set_xlim(-1, n - 1 + max(2, int(right_padding)))


def draw_hline_label(ax, x_last: float, y: float, text: str, color: str):
    if not np.isfinite(y):
        return
    ax.axhline(y, color=color, linewidth=1.7, alpha=0.75)
    ax.text(
        0.012,
        y,
        text,
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="center",
        color=color,
        fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.55),
        zorder=8,
    )


def _trade_level_numbers(value) -> list[float]:
    """Parse formatted prices, including FX entry ranges separated by an en dash."""
    import re
    matches = re.findall(r"\$?\d[\d,]*(?:\.\d+)?", str(value))
    result = []
    for match in matches:
        try:
            price = float(match.replace("$", "").replace(",", ""))
            if np.isfinite(price):
                result.append(price)
        except ValueError:
            pass
    return result


def trade_pip_distances(symbol: str, trade: dict) -> dict | None:
    """Estimate reward/risk from the entry midpoint; include entry-zone variability."""
    entries = _trade_level_numbers(trade.get("Entry Zone", ""))
    targets = _trade_level_numbers(trade.get("Target 1", ""))
    stops = _trade_level_numbers(trade.get("Stop / Invalidation", ""))
    if not entries:
        return None

    low, high = min(entries), max(entries)
    mid = (low + high) / 2.0
    action = str(trade.get("Trade Action", "")).upper()
    bias = str(trade.get("Plan Direction", trade.get("Bias", ""))).upper()
    if bias == "SHORT" or ("SELL" in action and "BUY" not in action):
        direction = -1
    elif bias == "LONG" or ("BUY" in action and "SELL" not in action):
        direction = 1
    else:
        return None

    pip = pip_size(symbol)
    target = targets[0] if targets else np.nan
    stop = stops[0] if stops else np.nan
    # Signed returns indicate whether the level is correctly placed for this trade.
    reward = direction * (target - mid) / pip if np.isfinite(target) else np.nan
    risk = -direction * (stop - mid) / pip if np.isfinite(stop) else np.nan
    reward_range = sorted([direction * (target - e) / pip for e in (low, high)]) if np.isfinite(target) else []
    risk_range = sorted([-direction * (stop - e) / pip for e in (low, high)]) if np.isfinite(stop) else []
    rr = reward / risk if np.isfinite(reward) and np.isfinite(risk) and reward > 0 and risk > 0 else np.nan
    return dict(low=low, high=high, midpoint=mid, target=target, stop=stop,
                reward=reward, risk=risk, reward_range=reward_range,
                risk_range=risk_range, rr=rr)


def draw_trade_levels(ax, symbol: str, trade: dict) -> dict | None:
    """Keep price data unobstructed: draw only levels in axes; text goes in sidebar."""
    levels = trade_pip_distances(symbol, trade)
    if levels is None:
        return None

    low, high = levels["low"], levels["high"]
    if high > low:
        ax.axhspan(low, high, color="royalblue", alpha=0.075, zorder=0)
    for level in sorted(set((low, high))):
        ax.axhline(level, color="royalblue", linestyle="--",
                   linewidth=1.4, alpha=0.85, zorder=2)
    if np.isfinite(levels["target"]):
        ax.axhline(levels["target"], color="forestgreen",
                   linestyle="-.", linewidth=1.8, alpha=0.9, zorder=2)
    if np.isfinite(levels["stop"]):
        ax.axhline(levels["stop"], color="firebrick",
                   linestyle=":", linewidth=1.8, alpha=0.9, zorder=2)
    return levels


def draw_trade_sidebar(fig, symbol: str, levels: dict | None) -> None:
    """Dedicated right rail uses fixed positions to prevent overlapping chart labels."""
    if levels is None:
        return
    def place(y, content, color):
        fig.text(0.795, y, content, ha="left", va="top", fontsize=9,
                 fontweight="semibold", color=color,
                 bbox=dict(boxstyle="round,pad=0.35", fc="white",
                           ec=color, alpha=0.95))

    low, high = levels["low"], levels["high"]
    if levels.get("indicative"):
        fig.text(0.795, 0.805,
                 f"WATCH ONLY · {levels['direction'].upper()} scenario\\nNot a confirmed entry",
                 fontsize=8.5, ha="left", va="top", color="0.35",
                 fontweight="bold")
    entry = fmt_price(symbol, low)
    if high > low:
        entry += " – " + fmt_price(symbol, high)
    place(0.735, "ENTRY ZONE\n" + entry, "royalblue")

    def pip_label(value, values):
        if not np.isfinite(value):
            return "n/a"
        result = f"{value:+.1f} pips"
        if len(values) == 2 and abs(values[1] - values[0]) > 0.05:
            result += f"\nRange {values[0]:+.1f} to {values[1]:+.1f}"
        return result

    place(0.645, "TARGET  " + fmt_price(symbol, levels["target"]) +
          "\n" + pip_label(levels["reward"], levels["reward_range"]), "forestgreen")
    place(0.545, "STOP  " + fmt_price(symbol, levels["stop"]) +
          "\n" + pip_label(levels["risk"], levels["risk_range"]), "firebrick")
    rr = levels["rr"]
    fig.text(0.795, 0.442,
             f"Estimated R:R  1 : {rr:.2f}" if np.isfinite(rr) else
             "R:R  n/a (check level placement)",
             fontsize=9, ha="left", va="top", fontweight="bold", color="0.25")
    fig.text(0.795, 0.403, "Pips from entry midpoint\n(range uses entry zone)",
             fontsize=8, ha="left", va="top", color="0.4")

def plot_forex_chart(symbol: str, df: pd.DataFrame, cfg: dict, trade: dict):
    if df.empty:
        st.warning("No chart data available.")
        return

    x = compressed_x(df)
    close = df["Close"]
    support, resistance = support_resistance(df, cfg["sr_lookback"])
    trend_line, trend_slope, trend_r2 = regression_line(close, cfg["trend_lookback"])

    bull_sig, bear_sig = trend_sr_reversal_signals(
        df,
        trend_slope=trend_slope,
        sr_lookback=cfg["sr_lookback"],
        touch_lookback=cfg["touch_lookback"],
        confirm_bars=cfg["confirm_bars"],
        touch_tolerance_pips=cfg["touch_tol_pips"],
        cooldown=cfg["cooldown"],
        symbol=symbol,
    )

    bull_recent = bull_sig.tail(cfg["signal_lookback"])
    bear_recent = bear_sig.tail(cfg["signal_lookback"])

    fig = plt.figure(figsize=(15.5, 8.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.05, 1.15], hspace=0.22)
    ax = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax)
    # Reserve a right-side margin for the probability/instruction box so it never
    # covers candles, EMA/HMA lines, markers, or support/resistance labels.
    fig.subplots_adjust(left=0.075, right=0.765, top=0.91, bottom=0.09)

    # Price panel
    ax.plot(x, close.to_numpy(), color="tab:blue", label="Price", linewidth=1.4)
    ax.plot(x, df["EMA20"].to_numpy(), color="tab:orange", linestyle="--", label="20 EMA", linewidth=1.35)
    ax.plot(x, df["EMA30"].to_numpy(), color="darkorange", label="30 EMA", linewidth=1.65)
    ax.plot(x, df["HMA55"].to_numpy(), color="tab:green", label="HMA(55)", linewidth=1.65)
    ax.plot(x, df["BB_MID"].to_numpy(), color="tab:red", alpha=0.8, label="BB mid", linewidth=1.15)
    ax.plot(x, df["BB_UPPER"].to_numpy(), color="tab:purple", alpha=0.35, linestyle=":", label="BB upper/lower")
    ax.plot(x, df["BB_LOWER"].to_numpy(), color="tab:brown", alpha=0.35, linestyle=":")

    if not trend_line.empty:
        trend_x = np.arange(len(df) - len(trend_line), len(df), dtype=float)
        ax.plot(
            trend_x,
            trend_line.to_numpy(),
            color="tab:green" if trend_slope >= 0 else "tab:red",
            linestyle="--",
            linewidth=2.0,
            label=f"Trend {cfg['trend_lookback']} ({trend_slope:.6f}/bar)",
        )

    draw_hline_label(ax, x[-1], resistance, f"R {fmt_price(symbol, resistance)}", "tab:red")
    draw_hline_label(ax, x[-1], support, f"S {fmt_price(symbol, support)}", "tab:green")

    # Trade-plan overlays (entry band, target and stop) on the price chart.
    trade_levels = draw_trade_levels(ax, symbol, trade)

    # 30 EMA crosses
    cross_up = (close.shift(1) <= df["EMA30"].shift(1)) & (close > df["EMA30"])
    cross_down = (close.shift(1) >= df["EMA30"].shift(1)) & (close < df["EMA30"])
    recent_window = int(max(1, cfg["cross_lookback"]))
    up_idx = np.where(cross_up.tail(recent_window).fillna(False).to_numpy())[0]
    down_idx = np.where(cross_down.tail(recent_window).fillna(False).to_numpy())[0]
    start = len(df) - recent_window
    if len(up_idx):
        pos = start + up_idx
        ax.scatter(pos, close.iloc[pos], marker="^", s=65, color="tab:green", label="30 EMA ↑", zorder=6)
    if len(down_idx):
        pos = start + down_idx
        ax.scatter(pos, close.iloc[pos], marker="v", s=65, color="tab:red", label="30 EMA ↓", zorder=6)

    # Trend-aligned support/resistance reversal markers
    bpos = np.where(bull_recent.fillna(False).to_numpy())[0]
    rpos = np.where(bear_recent.fillna(False).to_numpy())[0]
    bstart = len(df) - len(bull_recent)
    rstart = len(df) - len(bear_recent)
    if len(bpos):
        pos = bstart + bpos
        ax.scatter(pos, df["Low"].iloc[pos] - 0.8 * pip_size(symbol), marker="^", s=120, color="limegreen",
                   edgecolor="white", linewidth=0.7, label="Trend S/R BUY", zorder=7)
    if len(rpos):
        pos = rstart + rpos
        ax.scatter(pos, df["High"].iloc[pos] + 0.8 * pip_size(symbol), marker="v", s=120, color="red",
                   edgecolor="white", linewidth=0.7, label="Trend S/R SELL", zorder=7)

    last = safe_float(close.iloc[-1])
    ema30_last = safe_float(df["EMA30"].iloc[-1])
    adx_last = safe_float(df["ADX14"].iloc[-1])
    sr_last = safe_float(df["SR_REV"].iloc[-1])
    ntd_last = safe_float(df["NTD"].iloc[-1])
    state = trade.get("State", "WAIT")
    state_color = "tab:green" if "BUY" in state else ("tab:red" if "SELL" in state else "0.35")

    view_name = "Daily" if str(cfg.get("interval", "")).lower() in ("1d", "1wk", "1mo") else "Hourly"
    title = (
        f"{symbol} {view_name} {cfg.get('asset_class', 'Market')} Trading Chart ({cfg['period']}, {cfg['interval']})  |  "
        f"{state} / {trade.get('Trade Action', 'WAIT')}  |  "
        f"Long {safe_float(trade.get('Long Probability')):.0f}% Short {safe_float(trade.get('Short Probability')):.0f}%  |  "
        f"Price {fmt_price(symbol, last)}  |  30EMA {fmt_price(symbol, ema30_last)}  |  "
        f"S/R {sr_last:+.2f}  NTD {ntd_last:+.2f}  ADX {adx_last:.1f}"
    )
    ax.set_title(title, fontsize=10, loc="left", pad=10)
    ax.grid(True)
    ax.legend(loc="upper left", ncol=2, fontsize=7)
    long_prob, short_prob, prob_edge = probability_bar_values(trade)
    prob_read = probability_trade_read(trade)
    prob_color = "tab:green" if "BUY" in prob_read["Read"] else ("tab:red" if "SELL" in prob_read["Read"] else "0.35")
    # Put the trade instruction box outside the plotting area. This keeps the
    # chart actionable without hiding candles/lines near the right edge.
    fig.text(
        0.795,
        0.875,
        (
            f"{prob_read['Icon']} {prob_read['Read']}\n"
            f"Long {long_prob:.0f}% vs Short {short_prob:.0f}%\n"
            f"Edge {prob_edge:.0f}%\n"
            f"{'Confirm entry' if prob_edge < 15 else 'High-priority; confirm entry'}"
        ),
        ha="left",
        va="top",
        fontsize=8.5,
        fontweight="bold",
        color=prob_color,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=prob_color, alpha=0.88),
    )
    ax.text(
        0.50,
        0.04,
        f"R² {trend_r2:.1%}" if np.isfinite(trend_r2) else "R² n/a",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.6", alpha=0.75),
    )

    draw_trade_sidebar(fig, symbol, trade_levels)

    # Indicator panel
    ax2.axhline(0, color="0.25", linestyle="--", linewidth=1.0)
    ax2.axhline(0.75, color="tab:green", linewidth=2.3)
    ax2.axhline(-0.75, color="tab:red", linewidth=2.3)
    ax2.axhline(0.50, color="0.25", linewidth=1.0)
    ax2.axhline(-0.50, color="0.25", linewidth=1.0)

    ax2.fill_between(x, 0, df["NTD"].clip(lower=0).to_numpy(), color="tab:green", alpha=0.10)
    ax2.fill_between(x, 0, df["NTD"].clip(upper=0).to_numpy(), color="tab:red", alpha=0.10)
    ax2.plot(x, df["NTD"].to_numpy(), color="tab:blue", label="NTD")
    ax2.plot(x, df["NPX"].to_numpy(), color="0.45", alpha=0.70, label="Smoothed NPX")
    ax2.plot(x, df["SR_REV"].to_numpy(), color="tab:purple", alpha=0.85, label="S/R Reversal Index")

    if len(bpos):
        pos = bstart + bpos
        ax2.scatter(pos, df["SR_REV"].iloc[pos], marker="s", s=75, color="tab:green", label="Trend S/R BUY", zorder=6)
    if len(rpos):
        pos = rstart + rpos
        ax2.scatter(pos, df["SR_REV"].iloc[pos], marker="v", s=85, color="tab:red", label="Trend S/R SELL", zorder=6)

    ntd_trend_line, ntd_slope, _ = regression_line(df["NTD"], min(cfg["trend_lookback"], max(5, len(df)//2)))
    if not ntd_trend_line.empty:
        tx = np.arange(len(df) - len(ntd_trend_line), len(df), dtype=float)
        ax2.plot(tx, ntd_trend_line.to_numpy(), color="darkorange", linestyle="--",
                 linewidth=2.0, label=f"NTD trend ({ntd_slope:.4f}/bar)")

    ax2.set_ylim(-1.1, 1.1)
    ax2.set_title(f"{view_name} Indicator Panel — NTD + Smoothed NPX + S/R Reversal")
    ax2.grid(True)
    ax2.legend(loc="upper left", ncol=2)
    ax2.set_xlabel(f"Compressed real {view_name.lower()} trading bars — no weekend/closure gap")

    set_time_ticks(ax2, df, max_ticks=9, right_padding=cfg["right_padding"])
    set_time_ticks(ax, df, max_ticks=9, right_padding=cfg["right_padding"])
    plt.setp(ax.get_xticklabels(), visible=False)

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def format_trade_row(symbol: str, trade: dict) -> dict:
    return {
        "Symbol": symbol,
        "State": trade.get("State"),
        "Bias": trade.get("Bias"),
        "Trade Action": trade.get("Trade Action"),
        "Confirmation Trigger Time": trade.get("Confirmation Trigger Time"),
        "Last Bar Timestamp": trade.get("Last Bar Timestamp"),
        "Long Probability": f"{safe_float(trade.get('Long Probability')):.0f}%",
        "Short Probability": f"{safe_float(trade.get('Short Probability')):.0f}%",
        "Probability Edge": f"{safe_float(trade.get('Probability Edge')):.0f}%",
        "Trend": trade_trend_alignment(trade).get("Trend Direction"),
        "Action / Trend Alignment": trade_trend_alignment(trade).get("Alignment Text"),
        "Current Structure": trade.get("Current Structure"),
        "Trend Slope": round(safe_float(trade.get("Trend Slope")), 7),
        "S/R Rev": round(safe_float(trade.get("S/R Reversal")), 3),
        "NTD": round(safe_float(trade.get("NTD")), 3),
        "ADX": round(safe_float(trade.get("ADX")), 1),
        "Last Close": fmt_price(symbol, trade.get("Last Close")),
        "Support": fmt_price(symbol, trade.get("Support")),
        "Resistance": fmt_price(symbol, trade.get("Resistance")),
        "Near Support": trade.get("Near Support"),
        "Near Resistance": trade.get("Near Resistance"),
        "Near 30 EMA": trade.get("Near 30 EMA"),
        "Near HMA55": trade.get("Near HMA55"),
        "Bars Since 30 EMA Up": trade.get("Bars Since 30 EMA Cross Up"),
        "Bars Since 30 EMA Down": trade.get("Bars Since 30 EMA Cross Down"),
        "Bull S/R Bars": trade.get("Bull S/R Bars"),
        "Bear S/R Bars": trade.get("Bear S/R Bars"),
        "Entry Zone": trade.get("Entry Zone"),
        "Stop / Invalidation": trade.get("Stop / Invalidation"),
        "Target 1": trade.get("Target 1"),
        "Trade Instruction": trade.get("Trade Instruction"),
        "Reason": trade.get("Reason"),
    }


def scan_symbol(symbol: str, cfg: dict):
    df = fetch_market_ohlc(symbol, cfg["period"], cfg["interval"])
    if df.empty or len(df) < max(60, cfg["trend_lookback"] // 2):
        return None
    df = prepare_indicators(df, cfg, symbol)
    _, trend_slope, _ = regression_line(df["Close"], cfg["trend_lookback"])
    trade = classify_trade(symbol, df, trend_slope, cfg)
    return format_trade_row(symbol, trade)


# =========================
# Sidebar
# =========================
auto_refresh()
last_refresh = datetime.fromtimestamp(st.session_state.last_refresh, tz=PACIFIC)
remaining = int(max(0, REFRESH_INTERVAL - (time.time() - st.session_state.last_refresh)))
st.sidebar.markdown(
    f"**Auto-refresh:** every {REFRESH_INTERVAL//60} min  \n"
    f"**Last refresh:** {last_refresh.strftime('%Y-%m-%d %H:%M:%S')} PST  \n"
    f"**Next refresh:** ~{remaining}s"
)

# --- Persistent sidebar selections ---
# Streamlit widget state usually survives normal reruns, but a browser refresh,
# app restart, or auto-refresh can otherwise fall back to defaults.
# We store the selected market, symbol, periods, and interval in both
# session_state and URL query parameters so choices persist across refreshes.
ASSET_OPTIONS = ["Forex", "Stocks"]
PERIOD_OPTIONS = ["1d", "2d", "5d", "7d", "10d", "30d", "90d"]   # 90d: 60m or 2h only (Yahoo keeps 60 days of shorter bars)
INTERVAL_OPTIONS = ["5m", "15m", "30m", "60m", "2h"]   # 2h: 1-hour bars paired up, as the Forex email alerts
DAILY_PERIOD_OPTIONS = ["3mo", "6mo", "1y", "2y", "5y"]
DEFAULT_ASSET_CLASS = "Forex"
DEFAULT_SYMBOL_BY_ASSET = {"Forex": "EURUSD=X", "Stocks": "SPY"}
DEFAULT_PERIOD = "7d"   # reaches back to the week's open for the week lists
DEFAULT_INTERVAL = "15m"
DEFAULT_DAILY_PERIOD = "1y"

def _query_param_first(name: str, default: str) -> str:
    try:
        val = st.query_params.get(name, default)
        if isinstance(val, list):
            return val[0] if val else default
        return val if val is not None else default
    except Exception:
        return default

def _init_persistent_choice(key: str, query_name: str, default: str, valid_options: list[str]) -> None:
    if key not in st.session_state:
        candidate = _query_param_first(query_name, default)
        if candidate not in valid_options:
            candidate = default
        st.session_state[key] = candidate

def _persist_sidebar_choices() -> None:
    try:
        selected_asset = st.session_state.get("persist_asset_class", DEFAULT_ASSET_CLASS)
        default_symbol_for_asset = DEFAULT_SYMBOL_BY_ASSET.get(selected_asset, "EURUSD=X")
        st.query_params["asset_class"] = selected_asset
        st.query_params["symbol"] = st.session_state.get("persist_symbol", default_symbol_for_asset)
        st.query_params["period"] = st.session_state.get("persist_period", DEFAULT_PERIOD)
        st.query_params["interval"] = st.session_state.get("persist_interval", DEFAULT_INTERVAL)
        st.query_params["daily_period"] = st.session_state.get("persist_daily_period", DEFAULT_DAILY_PERIOD)
    except Exception:
        # Older/hosted Streamlit environments can restrict query param writes.
        # session_state persistence still protects ordinary reruns.
        pass

_init_persistent_choice("persist_asset_class", "asset_class", DEFAULT_ASSET_CLASS, ASSET_OPTIONS)

st.sidebar.title("Trading Indicator")
asset_class = st.sidebar.selectbox(
    "Market",
    ASSET_OPTIONS,
    index=ASSET_OPTIONS.index(st.session_state["persist_asset_class"]),
    key="persist_asset_class",
    on_change=_persist_sidebar_choices,
)
current_universe = _sort_symbols_alpha(ASSET_UNIVERSES[asset_class])
default_symbol = DEFAULT_SYMBOL_BY_ASSET[asset_class]

# If the user switches market type, keep persistence but reset the symbol only
# when the previously selected symbol does not belong to the selected universe.
if "persist_symbol" not in st.session_state:
    candidate_symbol = _query_param_first("symbol", default_symbol)
    st.session_state["persist_symbol"] = candidate_symbol if candidate_symbol in current_universe else default_symbol
elif st.session_state["persist_symbol"] not in current_universe:
    st.session_state["persist_symbol"] = default_symbol

_init_persistent_choice("persist_period", "period", DEFAULT_PERIOD, PERIOD_OPTIONS)
_init_persistent_choice("persist_interval", "interval", DEFAULT_INTERVAL, INTERVAL_OPTIONS)
_init_persistent_choice("persist_daily_period", "daily_period", DEFAULT_DAILY_PERIOD, DAILY_PERIOD_OPTIONS)

symbol_label = "Forex pair" if asset_class == "Forex" else "Stock / ETF"
symbol = st.sidebar.selectbox(
    symbol_label,
    current_universe,
    index=current_universe.index(st.session_state["persist_symbol"]),
    key="persist_symbol",
    on_change=_persist_sidebar_choices,
)
period = st.sidebar.selectbox(
    "Hourly chart period",
    PERIOD_OPTIONS,
    index=PERIOD_OPTIONS.index(st.session_state["persist_period"]),
    key="persist_period",
    on_change=_persist_sidebar_choices,
)
interval = st.sidebar.selectbox(
    "Hourly bar interval",
    INTERVAL_OPTIONS,
    index=INTERVAL_OPTIONS.index(st.session_state["persist_interval"]),
    key="persist_interval",
    on_change=_persist_sidebar_choices,
)
daily_period = st.sidebar.selectbox(
    "Daily chart period",
    DAILY_PERIOD_OPTIONS,
    index=DAILY_PERIOD_OPTIONS.index(st.session_state["persist_daily_period"]),
    key="persist_daily_period",
    on_change=_persist_sidebar_choices,
)

_persist_sidebar_choices()

st.sidebar.subheader("Trend / Reversal Logic")
trend_lookback = st.sidebar.slider("Trendline lookback (bars)", 30, 360, 120, 5)
sr_lookback = st.sidebar.slider("Support/resistance lookback (bars)", 30, 360, 120, 5)
ntd_window = st.sidebar.slider("NTD window", 20, 180, 60, 5)
touch_lookback = st.sidebar.slider("Touch lookback (bars)", 1, 30, 8, 1)
confirm_bars = st.sidebar.slider("Confirmation bars", 1, 8, 3, 1)
signal_lookback = st.sidebar.slider("Recent signal window (bars)", 5, 120, 40, 5)
cross_lookback = st.sidebar.slider("Recent 30 EMA cross window (bars)", 3, 120, 30, 1)
touch_tol_pips = st.sidebar.slider(
    "S/R touch tolerance (pips for FX, cents for Stocks)",
    0.0, 100.0, 3.0, 0.5
)
pullback_tol_pips = st.sidebar.slider(
    "Pullback proximity tolerance (pips for FX, cents for Stocks)",
    1.0, 100.0, 8.0, 0.5
)
cooldown = st.sidebar.slider("Marker cooldown (bars)", 0, 60, 10, 1)

st.sidebar.subheader("Display")
npx_smooth = st.sidebar.slider("NPX smoothing", 1, 30, 9, 1)
sr_smooth = st.sidebar.slider("S/R index smoothing", 1, 30, 8, 1)
right_padding = st.sidebar.slider("Right-edge chart padding", 2, 40, 12, 1)

cfg = {
    "period": period,
    "interval": interval,
    "daily_period": daily_period,
    "trend_lookback": trend_lookback,
    "sr_lookback": sr_lookback,
    "ntd_window": ntd_window,
    "npx_smooth": npx_smooth,
    "sr_smooth": sr_smooth,
    "touch_lookback": touch_lookback,
    "confirm_bars": confirm_bars,
    "signal_lookback": signal_lookback,
    "cross_lookback": cross_lookback,
    "touch_tol_pips": touch_tol_pips,
    "pullback_tol_pips": pullback_tol_pips,
    "cooldown": cooldown,
    "right_padding": right_padding,
    "asset_class": asset_class,
}



# =========================
# Daily NTD Dip Scanner helpers
# =========================
def _trend_direction_from_slope(value) -> str:
    v = safe_float(value)
    if not np.isfinite(v):
        return "Unknown"
    return "Upward" if v >= 0 else "Downward"


def _recent_level_cross_down(series: pd.Series, level: float, lookback: int):
    """Most recent downward cross through a level within the tail lookback window."""
    s = coerce_series(series).dropna()
    if s.empty:
        return False, None, None
    cross = (s.shift(1) >= float(level)) & (s < float(level))
    recent = cross.tail(int(max(1, lookback)))
    if recent.any():
        pos = np.where(recent.to_numpy(dtype=bool))[0][-1]
        bars_since = len(recent) - 1 - pos
        ts = recent.index[pos]
        return True, int(bars_since), ts
    return False, None, None


def _last_level_cross_down(series: pd.Series, level: float):
    """Most recent downward cross through a level across the available history."""
    s = coerce_series(series).dropna()
    if s.empty:
        return None, None
    cross = (s.shift(1) >= float(level)) & (s < float(level))
    if cross.fillna(False).any():
        arr = cross.to_numpy(dtype=bool)
        pos = np.where(arr)[0][-1]
        return int(len(s) - 1 - pos), s.index[pos]
    return None, None


def _format_cross_time(ts) -> str:
    if ts is None or pd.isna(ts):
        return ""
    try:
        return pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(ts)


def daily_ntd_dip_scan_row(symbol: str, threshold: float, cfg: dict, lookback: int = 180):
    """Return a row when daily NTD is currently below the chosen dip threshold.

    The row includes the most recent downward drop through the threshold when
    available, plus price move since that dip in pips for FX or points for stocks.
    """
    try:
        scan_cfg = cfg.copy()
        scan_cfg["period"] = "5y"
        scan_cfg["interval"] = "1d"
        df = fetch_market_ohlc(symbol, "5y", "1d")
        if df.empty or len(df) < max(80, int(scan_cfg.get("ntd_window", 60)) + 10):
            return None
        df = prepare_indicators(df, scan_cfg, symbol)
        ntd = coerce_series(df["NTD"]).dropna()
        close = coerce_series(df["Close"]).dropna()
        if ntd.empty or close.empty:
            return None

        current_ntd = safe_float(ntd.iloc[-1])
        if not np.isfinite(current_ntd) or current_ntd > float(threshold):
            return None

        trend_line, trend_slope, trend_r2 = regression_line(df["Close"], int(cfg.get("trend_lookback", 120)))
        trend_direction = _trend_direction_from_slope(trend_slope)

        recent_cross, recent_bars, recent_ts = _recent_level_cross_down(ntd, threshold, lookback)
        bars_since, cross_ts = _last_level_cross_down(ntd, threshold)
        if recent_cross:
            bars_since, cross_ts = recent_bars, recent_ts

        current_price = safe_float(close.iloc[-1])
        cross_price = np.nan
        move_since_cross = np.nan
        if cross_ts is not None:
            try:
                cross_price = safe_float(close.loc[:cross_ts].iloc[-1])
            except Exception:
                try:
                    cross_price = safe_float(close.loc[cross_ts])
                except Exception:
                    cross_price = np.nan
            if np.isfinite(current_price) and np.isfinite(cross_price):
                move_since_cross = current_price - cross_price

        ntd_slope_line, ntd_slope, ntd_slope_r2 = regression_line(ntd, min(30, max(5, len(ntd))))
        ntd_direction = _trend_direction_from_slope(ntd_slope)

        support, resistance = support_resistance(df, int(cfg.get("sr_lookback", 120)))
        sr_current = safe_float(df["SR_REV"].iloc[-1]) if "SR_REV" in df.columns and len(df) else np.nan

        return {
            "Symbol": symbol,
            "Threshold": f"{threshold:+.2f}",
            "Price Trend Direction": trend_direction,
            "NTD Direction": ntd_direction,
            "Current NTD": current_ntd,
            "NTD Slope": safe_float(ntd_slope),
            "Current S/R Reversal": sr_current,
            "Current Price": current_price,
            "Cross Time": cross_ts,
            "Bars Since Dip": bars_since if bars_since is not None else np.nan,
            "Price at Dip": cross_price,
            "Move Since Dip": move_since_cross,
            "Move Since Dip (pips/pts)": (move_since_cross / pip_size(symbol)) if np.isfinite(move_since_cross) else np.nan,
            "Support": support,
            "Resistance": resistance,
            "Trend Slope": safe_float(trend_slope),
            "Trend R²": safe_float(trend_r2),
            "Recent Dip": "Yes" if recent_cross else "No",
            "Explanation": (
                f"Daily NTD is below {threshold:+.2f}. "
                f"Price trend is {trend_direction.lower()}; NTD direction is {ntd_direction.lower()}."
            ),
        }
    except Exception as exc:
        return {
            "Symbol": symbol,
            "Threshold": f"{threshold:+.2f}",
            "Price Trend Direction": "Error",
            "NTD Direction": "Error",
            "Explanation": f"Scan error: {exc}",
        }



def hourly_ntd_dip_scan_row(symbol: str, threshold: float, cfg: dict, lookback: int = 120):
    """Return a row when the hourly NTD is currently below the chosen dip threshold.

    This mirrors the daily NTD dip scanner, but uses the active hourly period/interval
    so Top 3 daily dip tables can be paired with short-term hourly symbols.
    """
    try:
        scan_cfg = cfg.copy()
        scan_cfg["period"] = cfg.get("period", "10d")
        scan_cfg["interval"] = cfg.get("interval", "1h")
        df = fetch_market_ohlc(symbol, scan_cfg["period"], scan_cfg["interval"])
        min_bars = max(40, min(120, int(scan_cfg.get("ntd_window", 60)) + 10))
        if df.empty or len(df) < min_bars:
            return None
        df = prepare_indicators(df, scan_cfg, symbol)
        ntd = coerce_series(df["NTD"]).dropna()
        close = coerce_series(df["Close"]).dropna()
        if ntd.empty or close.empty:
            return None

        current_ntd = safe_float(ntd.iloc[-1])
        if not np.isfinite(current_ntd) or current_ntd > float(threshold):
            return None

        trend_lb = min(int(cfg.get("trend_lookback", 120)), max(10, len(close)))
        _, trend_slope, trend_r2 = regression_line(close, trend_lb)
        trend_direction = _trend_direction_from_slope(trend_slope)

        recent_cross, recent_bars, recent_ts = _recent_level_cross_down(ntd, threshold, lookback)
        bars_since, cross_ts = _last_level_cross_down(ntd, threshold)
        if recent_cross:
            bars_since, cross_ts = recent_bars, recent_ts

        current_price = safe_float(close.iloc[-1])
        cross_price = np.nan
        move_since_cross = np.nan
        if cross_ts is not None:
            try:
                cross_price = safe_float(close.loc[:cross_ts].iloc[-1])
            except Exception:
                try:
                    cross_price = safe_float(close.loc[cross_ts])
                except Exception:
                    cross_price = np.nan
            if np.isfinite(current_price) and np.isfinite(cross_price):
                move_since_cross = current_price - cross_price

        ntd_lb = min(30, max(5, len(ntd)))
        _, ntd_slope, _ = regression_line(ntd, ntd_lb)
        ntd_direction = _trend_direction_from_slope(ntd_slope)

        support, resistance = support_resistance(df, int(cfg.get("sr_lookback", 120)))
        sr_current = safe_float(df["SR_REV"].iloc[-1]) if "SR_REV" in df.columns and len(df) else np.nan

        return {
            "Symbol": symbol,
            "Timeframe": f"Hourly ({scan_cfg.get('interval', '1h')})",
            "Threshold": f"{threshold:+.2f}",
            "Price Trend Direction": trend_direction,
            "NTD Direction": ntd_direction,
            "Current NTD": current_ntd,
            "NTD Slope": safe_float(ntd_slope),
            "Current S/R Reversal": sr_current,
            "Current Price": current_price,
            "Cross Time": cross_ts,
            "Bars Since Dip": bars_since if bars_since is not None else np.nan,
            "Price at Dip": cross_price,
            "Move Since Dip": move_since_cross,
            "Move Since Dip (pips/pts)": (move_since_cross / pip_size(symbol)) if np.isfinite(move_since_cross) else np.nan,
            "Support": support,
            "Resistance": resistance,
            "Trend Slope": safe_float(trend_slope),
            "Trend R²": safe_float(trend_r2),
            "Recent Dip": "Yes" if recent_cross else "No",
            "Explanation": (
                f"Hourly NTD is below {threshold:+.2f}. "
                f"Price trend is {trend_direction.lower()}; NTD direction is {ntd_direction.lower()}."
            ),
        }
    except Exception as exc:
        return {
            "Symbol": symbol,
            "Timeframe": "Hourly",
            "Threshold": f"{threshold:+.2f}",
            "Price Trend Direction": "Error",
            "NTD Direction": "Error",
            "Explanation": f"Hourly scan error: {exc}",
        }


def _format_daily_ntd_dip_table(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if "Cross Time" in out.columns:
        out["Cross Time"] = out["Cross Time"].map(_format_cross_time)
    for col in ["Current NTD", "NTD Slope", "Current S/R Reversal", "Trend Slope", "Trend R²"]:
        if col in out.columns:
            out[col] = out[col].map(lambda x: "" if not np.isfinite(safe_float(x)) else f"{safe_float(x):+.4f}")
    for col in ["Current Price", "Price at Dip", "Support", "Resistance"]:
        if col in out.columns:
            out[col] = [
                fmt_price(sym, val) for sym, val in zip(out.get("Symbol", pd.Series("", index=out.index)), out[col])
            ]
    if "Move Since Dip (pips/pts)" in out.columns:
        labels = []
        for sym, val in zip(out.get("Symbol", pd.Series("", index=out.index)), out["Move Since Dip (pips/pts)"]):
            v = safe_float(val)
            if not np.isfinite(v):
                labels.append("")
            elif "=X" in str(sym).upper():
                labels.append(f"{v:+.1f} pips")
            else:
                labels.append(f"{v:+.2f} pts")
        out["Move Since Dip"] = labels
        out = out.drop(columns=["Move Since Dip (pips/pts)"], errors="ignore")
    if "Bars Since Dip" in out.columns:
        out["Bars Since Dip"] = out["Bars Since Dip"].map(lambda x: "" if not np.isfinite(safe_float(x)) else int(safe_float(x)))
    preferred = [
        "Symbol", "Timeframe", "Threshold", "Price Trend Direction", "NTD Direction", "Current NTD", "Recent Dip",
        "Cross Time", "Bars Since Dip", "Current Price", "Price at Dip", "Move Since Dip",
        "Current S/R Reversal", "Support", "Resistance", "NTD Slope", "Trend Slope", "Trend R²", "Explanation"
    ]
    cols = [c for c in preferred if c in out.columns] + [c for c in out.columns if c not in preferred]
    return out[cols]


def _df_col_series(df: pd.DataFrame, col: str, default=np.nan) -> pd.Series:
    """Return a 1D Series for a DataFrame column, even when the column is missing or duplicated."""
    if df is None or df.empty:
        return pd.Series(dtype=object)
    if col not in df.columns:
        return pd.Series(default, index=df.index)
    obj = df[col]
    if isinstance(obj, pd.DataFrame):
        obj = obj.iloc[:, 0]
    return pd.Series(obj, index=df.index)


def _sort_daily_ntd_dips(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    # Most actionable dip list: deeper NTD first, recent dips before stale dips,
    # then closest price move since dip.
    out["_RecentOrder"] = _df_col_series(out, "Recent Dip", "").astype(str).map({"Yes": 0, "No": 1}).fillna(2)
    out["_NTDOrder"] = pd.to_numeric(_df_col_series(out, "Current NTD", np.nan), errors="coerce")
    out["_BarsOrder"] = pd.to_numeric(_df_col_series(out, "Bars Since Dip", np.nan), errors="coerce").fillna(9999)
    out["_MoveAbsOrder"] = pd.to_numeric(_df_col_series(out, "Move Since Dip (pips/pts)", np.nan), errors="coerce").abs().fillna(999999)
    if "Symbol" not in out.columns:
        out["Symbol"] = ""
    out = out.sort_values(["_RecentOrder", "_NTDOrder", "_BarsOrder", "_MoveAbsOrder", "Symbol"], ascending=[True, True, True, True, True], kind="mergesort")
    return out.drop(columns=[c for c in out.columns if str(c).startswith("_")], errors="ignore")


def _render_dip_section(title: str, df: pd.DataFrame, top_n: int = 3):
    st.markdown(f"### {title}")
    if df is None or df.empty:
        st.info("No symbols found.")
        return
    sorted_df = _sort_daily_ntd_dips(df)
    st.markdown(f"**Top {top_n}**")
    st.dataframe(_format_daily_ntd_dip_table(sorted_df.head(top_n)), use_container_width=True, hide_index=True)
    with st.expander(f"Show all {title}", expanded=False):
        st.dataframe(_format_daily_ntd_dip_table(sorted_df), use_container_width=True, hide_index=True)

# =========================
# Daily S/R Cross Scanner Helpers
# =========================
def _direction_from_slope(value) -> str:
    v = safe_float(value)
    if not np.isfinite(v):
        return "Neutral"
    return "Upward" if v >= 0 else "Downward"


def _last_value(series_like):
    s = coerce_series(series_like).dropna()
    return float(s.iloc[-1]) if len(s) else float("nan")


def _latest_recent_cross_event(a: pd.Series, b: pd.Series, lookback: int, upward_only: bool = False):
    """Return the most recent crossing event between a and b inside the lookback window.

    If upward_only=True, only returns events where a crossed upward through b.
    Otherwise returns the most recent upward or downward cross.
    """
    aa = coerce_series(a)
    bb = coerce_series(b)
    idx = aa.index.intersection(bb.index)
    aa = aa.reindex(idx)
    bb = bb.reindex(idx)
    if len(idx) < 3:
        return None

    cross_up = (aa.shift(1) <= bb.shift(1)) & (aa > bb)
    cross_down = (aa.shift(1) >= bb.shift(1)) & (aa < bb)
    events = cross_up if upward_only else (cross_up | cross_down)
    recent = events.tail(int(max(1, lookback))).fillna(False)

    if not bool(recent.any()):
        return None

    rel_pos = np.where(recent.to_numpy(dtype=bool))[0][-1]
    pos = len(events) - len(recent) + int(rel_pos)
    ts = events.index[pos]
    direction = "Upward" if bool(cross_up.iloc[pos]) else "Downward"
    bars_since = len(events) - 1 - pos
    return {
        "pos": int(pos),
        "timestamp": ts,
        "direction": direction,
        "bars_since": int(bars_since),
    }


def _move_since_cross(symbol: str, current_price: float, cross_price: float) -> tuple[float, float]:
    cur = safe_float(current_price)
    cp = safe_float(cross_price)
    unit = pip_size(symbol)
    if not np.isfinite(cur) or not np.isfinite(cp) or unit <= 0:
        return float("nan"), float("nan")
    signed = (cur - cp) / unit
    return float(signed), float(abs(signed))


def _daily_sr_cross_row(symbol: str, cfg: dict, lookback: int):
    daily_cfg = cfg.copy()
    daily_cfg["period"] = cfg.get("daily_period", "1y")
    daily_cfg["interval"] = "1d"

    df = fetch_market_ohlc(symbol, daily_cfg["period"], "1d")
    if df.empty or len(df) < max(80, int(cfg.get("trend_lookback", 120)) // 2):
        return None

    df = prepare_indicators(df, daily_cfg, symbol)
    if df.empty or not {"Close", "SR_REV", "NTD"}.issubset(df.columns):
        return None

    close = coerce_series(df["Close"]).dropna()
    sr = coerce_series(df["SR_REV"]).reindex(df.index)
    ntd = coerce_series(df["NTD"]).reindex(df.index)
    if close.empty or sr.dropna().empty or ntd.dropna().empty:
        return None

    _, price_trend_slope, _ = regression_line(close, int(cfg.get("trend_lookback", 120)))
    ntd_lb = min(int(cfg.get("trend_lookback", 120)), max(10, len(ntd.dropna())))
    _, ntd_trend_slope, _ = regression_line(ntd.dropna(), ntd_lb)

    current_price = float(close.iloc[-1])
    sr_last = _last_value(sr)
    ntd_last = _last_value(ntd)

    base = {
        "Symbol": symbol,
        "Last Close": fmt_price(symbol, current_price),
        "Last Close Raw": current_price,
        "Current S/R Reversal": round(sr_last, 4) if np.isfinite(sr_last) else np.nan,
        "Current NTD": round(ntd_last, 4) if np.isfinite(ntd_last) else np.nan,
        "S/R Direction": "Upward" if len(sr.dropna()) >= 2 and sr.dropna().iloc[-1] >= sr.dropna().iloc[-2] else "Downward",
        "Price Trend Direction": _direction_from_slope(price_trend_slope),
        "NTD Trend Direction": _direction_from_slope(ntd_trend_slope),
        "Price Trend Slope": round(safe_float(price_trend_slope), 7),
        "NTD Trend Slope": round(safe_float(ntd_trend_slope), 7),
        "Last Bar Time": _format_cross_time(df.index[-1]),
    }

    out = {
        "sr_ntd_cross": None,
        "minus05_up": None,
        "zero_up": None,
    }

    # (a) S/R Reversal line crossing the NTD line, either direction.
    ev = _latest_recent_cross_event(sr, ntd, lookback, upward_only=False)
    if ev is not None:
        pos = ev["pos"]
        cross_price = safe_float(close.iloc[pos])
        signed_units, abs_units = _move_since_cross(symbol, current_price, cross_price)
        out["sr_ntd_cross"] = {
            **base,
            "Cross Type": "S/R crossed NTD",
            "Cross Direction": ev["direction"],
            "Cross Time": _format_cross_time(ev["timestamp"]),
            "Bars Since Cross": ev["bars_since"],
            "Price at Cross": fmt_price(symbol, cross_price),
            "Price at Cross Raw": cross_price,
            "Pips/Points Since Cross": round(signed_units, 1) if np.isfinite(signed_units) else np.nan,
            "Abs Pips/Points Since Cross": round(abs_units, 1) if np.isfinite(abs_units) else np.nan,
            "Explanation": f"S/R Reversal line crossed the NTD line {ev['direction'].lower()} {ev['bars_since']} daily bars ago.",
        }

    # (b1) S/R Reversal line crossing -0.5 upward.
    minus05_line = pd.Series(-0.5, index=df.index)
    ev = _latest_recent_cross_event(sr, minus05_line, lookback, upward_only=True)
    if ev is not None:
        pos = ev["pos"]
        cross_price = safe_float(close.iloc[pos])
        signed_units, abs_units = _move_since_cross(symbol, current_price, cross_price)
        out["minus05_up"] = {
            **base,
            "Cross Type": "S/R crossed -0.5 upward",
            "Cross Direction": "Upward",
            "Cross Time": _format_cross_time(ev["timestamp"]),
            "Bars Since Cross": ev["bars_since"],
            "Price at Cross": fmt_price(symbol, cross_price),
            "Price at Cross Raw": cross_price,
            "Pips/Points Since Cross": round(signed_units, 1) if np.isfinite(signed_units) else np.nan,
            "Abs Pips/Points Since Cross": round(abs_units, 1) if np.isfinite(abs_units) else np.nan,
            "Explanation": f"S/R Reversal line recently crossed upward through -0.5 {ev['bars_since']} daily bars ago.",
        }

    # (b2) S/R Reversal line crossing 0.0 upward.
    zero_line = pd.Series(0.0, index=df.index)
    ev = _latest_recent_cross_event(sr, zero_line, lookback, upward_only=True)
    if ev is not None:
        pos = ev["pos"]
        cross_price = safe_float(close.iloc[pos])
        signed_units, abs_units = _move_since_cross(symbol, current_price, cross_price)
        out["zero_up"] = {
            **base,
            "Cross Type": "S/R crossed 0.0 upward",
            "Cross Direction": "Upward",
            "Cross Time": _format_cross_time(ev["timestamp"]),
            "Bars Since Cross": ev["bars_since"],
            "Price at Cross": fmt_price(symbol, cross_price),
            "Price at Cross Raw": cross_price,
            "Pips/Points Since Cross": round(signed_units, 1) if np.isfinite(signed_units) else np.nan,
            "Abs Pips/Points Since Cross": round(abs_units, 1) if np.isfinite(abs_units) else np.nan,
            "Explanation": f"S/R Reversal line recently crossed upward through 0.0 {ev['bars_since']} daily bars ago.",
        }

    return out



def _hourly_sr_cross_row(symbol: str, cfg: dict, lookback: int):
    """Hourly version of the S/R cross scanner used for Top 3 quick-pick tables."""
    hourly_cfg = cfg.copy()
    hourly_cfg["period"] = cfg.get("period", "10d")
    hourly_cfg["interval"] = cfg.get("interval", "1h")

    df = fetch_market_ohlc(symbol, hourly_cfg["period"], hourly_cfg["interval"])
    min_bars = max(40, min(120, int(cfg.get("trend_lookback", 120)) // 2))
    if df.empty or len(df) < min_bars:
        return None

    df = prepare_indicators(df, hourly_cfg, symbol)
    if df.empty or not {"Close", "SR_REV", "NTD"}.issubset(df.columns):
        return None

    close = coerce_series(df["Close"]).dropna()
    sr = coerce_series(df["SR_REV"]).reindex(df.index)
    ntd = coerce_series(df["NTD"]).reindex(df.index)
    if close.empty or sr.dropna().empty or ntd.dropna().empty:
        return None

    price_lb = min(int(cfg.get("trend_lookback", 120)), max(10, len(close)))
    _, price_trend_slope, _ = regression_line(close, price_lb)
    ntd_lb = min(int(cfg.get("trend_lookback", 120)), max(10, len(ntd.dropna())))
    _, ntd_trend_slope, _ = regression_line(ntd.dropna(), ntd_lb)

    current_price = float(close.iloc[-1])
    sr_last = _last_value(sr)
    ntd_last = _last_value(ntd)
    interval_label = str(hourly_cfg.get("interval", "1h"))

    base = {
        "Symbol": symbol,
        "Timeframe": f"Hourly ({interval_label})",
        "Last Close": fmt_price(symbol, current_price),
        "Last Close Raw": current_price,
        "Current S/R Reversal": round(sr_last, 4) if np.isfinite(sr_last) else np.nan,
        "Current NTD": round(ntd_last, 4) if np.isfinite(ntd_last) else np.nan,
        "S/R Direction": "Upward" if len(sr.dropna()) >= 2 and sr.dropna().iloc[-1] >= sr.dropna().iloc[-2] else "Downward",
        "Price Trend Direction": _direction_from_slope(price_trend_slope),
        "NTD Trend Direction": _direction_from_slope(ntd_trend_slope),
        "Price Trend Slope": round(safe_float(price_trend_slope), 7),
        "NTD Trend Slope": round(safe_float(ntd_trend_slope), 7),
        "Last Bar Time": _format_cross_time(df.index[-1]),
    }

    out = {"sr_ntd_cross": None, "minus05_up": None, "zero_up": None}

    ev = _latest_recent_cross_event(sr, ntd, lookback, upward_only=False)
    if ev is not None:
        pos = ev["pos"]
        cross_price = safe_float(close.iloc[pos])
        signed_units, abs_units = _move_since_cross(symbol, current_price, cross_price)
        out["sr_ntd_cross"] = {
            **base,
            "Cross Type": "S/R crossed NTD",
            "Cross Direction": ev["direction"],
            "Cross Time": _format_cross_time(ev["timestamp"]),
            "Bars Since Cross": ev["bars_since"],
            "Price at Cross": fmt_price(symbol, cross_price),
            "Price at Cross Raw": cross_price,
            "Pips/Points Since Cross": round(signed_units, 1) if np.isfinite(signed_units) else np.nan,
            "Abs Pips/Points Since Cross": round(abs_units, 1) if np.isfinite(abs_units) else np.nan,
            "Explanation": f"Hourly S/R Reversal line crossed the NTD line {ev['direction'].lower()} {ev['bars_since']} bars ago.",
        }

    minus05_line = pd.Series(-0.5, index=df.index)
    ev = _latest_recent_cross_event(sr, minus05_line, lookback, upward_only=True)
    if ev is not None:
        pos = ev["pos"]
        cross_price = safe_float(close.iloc[pos])
        signed_units, abs_units = _move_since_cross(symbol, current_price, cross_price)
        out["minus05_up"] = {
            **base,
            "Cross Type": "S/R crossed -0.5 upward",
            "Cross Direction": "Upward",
            "Cross Time": _format_cross_time(ev["timestamp"]),
            "Bars Since Cross": ev["bars_since"],
            "Price at Cross": fmt_price(symbol, cross_price),
            "Price at Cross Raw": cross_price,
            "Pips/Points Since Cross": round(signed_units, 1) if np.isfinite(signed_units) else np.nan,
            "Abs Pips/Points Since Cross": round(abs_units, 1) if np.isfinite(abs_units) else np.nan,
            "Explanation": f"Hourly S/R Reversal line recently crossed upward through -0.5 {ev['bars_since']} bars ago.",
        }

    zero_line = pd.Series(0.0, index=df.index)
    ev = _latest_recent_cross_event(sr, zero_line, lookback, upward_only=True)
    if ev is not None:
        pos = ev["pos"]
        cross_price = safe_float(close.iloc[pos])
        signed_units, abs_units = _move_since_cross(symbol, current_price, cross_price)
        out["zero_up"] = {
            **base,
            "Cross Type": "S/R crossed 0.0 upward",
            "Cross Direction": "Upward",
            "Cross Time": _format_cross_time(ev["timestamp"]),
            "Bars Since Cross": ev["bars_since"],
            "Price at Cross": fmt_price(symbol, cross_price),
            "Price at Cross Raw": cross_price,
            "Pips/Points Since Cross": round(signed_units, 1) if np.isfinite(signed_units) else np.nan,
            "Abs Pips/Points Since Cross": round(abs_units, 1) if np.isfinite(abs_units) else np.nan,
            "Explanation": f"Hourly S/R Reversal line recently crossed upward through 0.0 {ev['bars_since']} bars ago.",
        }

    return out


def _sort_daily_sr_cross_table(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    for col in ["Abs Pips/Points Since Cross", "Bars Since Cross"]:
        if col not in out.columns:
            out[col] = np.nan
    out["_TrendOrder"] = _df_col_series(out, "Price Trend Direction", "").astype(str).map({"Upward": 0, "Neutral": 1, "Downward": 2}).fillna(3)
    out["_SRDirOrder"] = _df_col_series(out, "S/R Direction", "").astype(str).map({"Upward": 0, "Downward": 1}).fillna(2)
    out = out.sort_values(
        by=["_TrendOrder", "_SRDirOrder", "Abs Pips/Points Since Cross", "Bars Since Cross", "Symbol"],
        ascending=[True, True, True, True, True],
        kind="mergesort",
    )
    return out.drop(columns=["_TrendOrder", "_SRDirOrder"], errors="ignore")


def _display_daily_sr_cross_table(title: str, df: pd.DataFrame, empty_text: str) -> None:
    st.markdown(f"#### {title}")
    if df is None or df.empty:
        st.info(empty_text)
        return
    preferred = [
        "Symbol",
        "S/R Direction",
        "Price Trend Direction",
        "NTD Trend Direction",
        "Cross Direction",
        "Bars Since Cross",
        "Pips/Points Since Cross",
        "Abs Pips/Points Since Cross",
        "Cross Time",
        "Price at Cross",
        "Last Close",
        "Current S/R Reversal",
        "Current NTD",
        "Price Trend Slope",
        "NTD Trend Slope",
        "Last Bar Time",
        "Explanation",
    ]
    cols = [c for c in preferred if c in df.columns] + [c for c in df.columns if c not in preferred and not c.endswith(" Raw")]
    st.dataframe(df[cols], use_container_width=True, hide_index=True)


def _top_daily_sr_buy_opportunities(*dfs: pd.DataFrame, limit: int = 3) -> pd.DataFrame:
    """Rank the strongest Daily S/R Cross rows as quick buy opportunities.

    This is intentionally conservative: it prefers upward S/R crosses, upward current
    S/R direction, upward price trend, and upward/improving NTD trend.  Rows are then
    ordered by higher setup score and fewer pips/points since the cross so users see
    the freshest actionable opportunities first.
    """
    frames = [df.copy() for df in dfs if df is not None and not df.empty]
    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    if combined.empty:
        return pd.DataFrame()

    for col in [
        "Cross Direction",
        "S/R Direction",
        "Price Trend Direction",
        "NTD Trend Direction",
        "Current S/R Reversal",
        "Current NTD",
        "Abs Pips/Points Since Cross",
        "Bars Since Cross",
        "Cross Type",
    ]:
        if col not in combined.columns:
            combined[col] = np.nan

    cross_type = combined["Cross Type"].astype(str)
    cross_dir = combined["Cross Direction"].astype(str)
    sr_dir = combined["S/R Direction"].astype(str)
    trend_dir = combined["Price Trend Direction"].astype(str)
    ntd_trend_dir = combined["NTD Trend Direction"].astype(str)

    upward_cross = cross_dir.eq("Upward") | cross_type.str.contains("upward", case=False, na=False)
    bullish_structure = trend_dir.eq("Upward")
    improving_sr = sr_dir.eq("Upward")

    candidates = combined[upward_cross & bullish_structure & improving_sr].copy()
    if candidates.empty:
        # If the strict filter is empty, still show useful early buy candidates:
        # upward crosses with an upward price trend.
        candidates = combined[upward_cross & bullish_structure].copy()
    if candidates.empty:
        return pd.DataFrame()

    sr_val = pd.to_numeric(candidates["Current S/R Reversal"], errors="coerce")
    ntd_val = pd.to_numeric(candidates["Current NTD"], errors="coerce")
    abs_units = pd.to_numeric(candidates["Abs Pips/Points Since Cross"], errors="coerce")
    bars = pd.to_numeric(candidates["Bars Since Cross"], errors="coerce")

    type_score = pd.Series(0, index=candidates.index, dtype=float)
    type_text = candidates["Cross Type"].astype(str)
    type_score += np.where(type_text.str.contains("0.0", case=False, na=False), 3.0, 0.0)
    type_score += np.where(type_text.str.contains("-0.5", case=False, na=False), 2.0, 0.0)
    type_score += np.where(type_text.str.contains("NTD", case=False, na=False), 1.0, 0.0)

    setup_score = (
        3.0 * candidates["Price Trend Direction"].astype(str).eq("Upward").astype(float)
        + 2.0 * candidates["NTD Trend Direction"].astype(str).eq("Upward").astype(float)
        + 2.0 * candidates["S/R Direction"].astype(str).eq("Upward").astype(float)
        + 1.5 * (sr_val > 0.0).astype(float)
        + 1.0 * (ntd_val > 0.0).astype(float)
        + type_score
    )

    candidates["Buy Opportunity Score"] = setup_score.round(1)
    candidates["Buy Opportunity Explanation"] = candidates.apply(
        lambda r: (
            f"{r.get('Cross Type', 'S/R cross')} with {r.get('S/R Direction', 'n/a')} S/R direction, "
            f"{r.get('Price Trend Direction', 'n/a')} price trend, and "
            f"{r.get('NTD Trend Direction', 'n/a')} NTD trend. "
            f"Cross occurred {r.get('Bars Since Cross', 'n/a')} daily bars ago."
        ),
        axis=1,
    )

    # Keep the best row per symbol so the top-three table is not dominated by one symbol.
    candidates["_AbsSort"] = abs_units.fillna(np.inf)
    candidates["_BarsSort"] = bars.fillna(np.inf)
    candidates = candidates.sort_values(
        by=["Buy Opportunity Score", "_AbsSort", "_BarsSort", "Symbol"],
        ascending=[False, True, True, True],
        kind="mergesort",
    )
    candidates = candidates.drop_duplicates(subset=["Symbol"], keep="first").head(int(max(1, limit)))

    preferred = [
        "Symbol",
        "Buy Opportunity Score",
        "Cross Type",
        "S/R Direction",
        "Price Trend Direction",
        "NTD Trend Direction",
        "Bars Since Cross",
        "Pips/Points Since Cross",
        "Abs Pips/Points Since Cross",
        "Cross Time",
        "Price at Cross",
        "Last Close",
        "Current S/R Reversal",
        "Current NTD",
        "Buy Opportunity Explanation",
    ]
    cols = [c for c in preferred if c in candidates.columns] + [
        c for c in candidates.columns
        if c not in preferred and not c.startswith("_") and not c.endswith(" Raw")
    ]
    return candidates[cols].reset_index(drop=True)


def _top_downtrend_sr_ntd_upward_reversal_candidates(sr_ntd_df: pd.DataFrame, limit: int = 3) -> pd.DataFrame:
    """Top rows from the Price Trend Downward S/R-vs-NTD table where both
    the current S/R direction and the NTD trend direction are upward.

    These are possible early reversal / bounce candidates inside a still-downward
    price trend, so they are shown separately from the main top-buy table.
    """
    if sr_ntd_df is None or sr_ntd_df.empty:
        return pd.DataFrame()

    df = sr_ntd_df.copy()
    for col in [
        "Price Trend Direction",
        "S/R Direction",
        "NTD Trend Direction",
        "Current S/R Reversal",
        "Current NTD",
        "Abs Pips/Points Since Cross",
        "Bars Since Cross",
        "Symbol",
        "Cross Type",
    ]:
        if col not in df.columns:
            df[col] = np.nan

    candidates = df[
        df["Price Trend Direction"].astype(str).eq("Downward")
        & df["S/R Direction"].astype(str).eq("Upward")
        & df["NTD Trend Direction"].astype(str).eq("Upward")
    ].copy()

    if candidates.empty:
        return pd.DataFrame()

    sr_val = pd.to_numeric(candidates["Current S/R Reversal"], errors="coerce")
    ntd_val = pd.to_numeric(candidates["Current NTD"], errors="coerce")
    abs_units = pd.to_numeric(candidates["Abs Pips/Points Since Cross"], errors="coerce")
    bars = pd.to_numeric(candidates["Bars Since Cross"], errors="coerce")

    # This score rewards improving S/R and NTD conditions while still treating
    # these as countertrend/early reversal candidates because the price trend is downward.
    candidates["Reversal Watch Score"] = (
        3.0
        + 1.5 * candidates["S/R Direction"].astype(str).eq("Upward").astype(float)
        + 1.5 * candidates["NTD Trend Direction"].astype(str).eq("Upward").astype(float)
        + 1.0 * (sr_val > 0.0).astype(float)
        + 0.75 * (ntd_val > -0.25).astype(float)
    ).round(1)

    candidates["Reversal Watch Explanation"] = candidates.apply(
        lambda r: (
            "Price trend is still downward, but S/R Direction and NTD Trend Direction are both upward. "
            f"{r.get('Cross Type', 'S/R crossed NTD')} occurred {r.get('Bars Since Cross', 'n/a')} daily bars ago. "
            "Treat as an early reversal/bounce watch candidate, not a confirmed trend-following buy."
        ),
        axis=1,
    )

    candidates["_AbsSort"] = abs_units.fillna(np.inf)
    candidates["_BarsSort"] = bars.fillna(np.inf)
    candidates = candidates.sort_values(
        by=["Reversal Watch Score", "_AbsSort", "_BarsSort", "Symbol"],
        ascending=[False, True, True, True],
        kind="mergesort",
    )
    candidates = candidates.drop_duplicates(subset=["Symbol"], keep="first").head(int(max(1, limit)))

    preferred = [
        "Symbol",
        "Reversal Watch Score",
        "Cross Type",
        "S/R Direction",
        "Price Trend Direction",
        "NTD Trend Direction",
        "Bars Since Cross",
        "Pips/Points Since Cross",
        "Abs Pips/Points Since Cross",
        "Cross Time",
        "Price at Cross",
        "Last Close",
        "Current S/R Reversal",
        "Current NTD",
        "Reversal Watch Explanation",
    ]
    cols = [c for c in preferred if c in candidates.columns] + [
        c for c in candidates.columns
        if c not in preferred and not c.startswith("_") and not c.endswith(" Raw")
    ]
    return candidates[cols].reset_index(drop=True)




# =========================
# Main app
# =========================
st.title("📈 Stocks / FX Trading Indicator")
st.caption(
     "Toggle between Stocks and Forex. Hourly and daily views use real trading bars only and include trade instructions plus rule-based long/short probabilities."
)


# =========================
# NTD zero-line upward cross scanner
# =========================
def _scan_ntd_zero_up(symbol: str, timeframe: str, settings: dict, recent_bars: int):
    """Return the most recent upward NTD zero cross within the requested real bars."""
    is_daily = timeframe == "Daily"
    df = fetch_market_ohlc(
        symbol,
        period="1y" if is_daily else "1mo",
        interval="1d" if is_daily else "1h",
    )
    if df.empty:
        return None
    close = coerce_series(df["Close"]).dropna()
    if len(close) < max(12, int(settings["ntd_window"]) // 3):
        return None
    ntd = normalized_trend(close, int(settings["ntd_window"]))
    # A zero cross requires a known, nonpositive previous observation.
    crossed = (ntd.shift(1) <= 0.0) & (ntd > 0.0)
    crossed = crossed.fillna(False)
    event_positions = np.flatnonzero(crossed.to_numpy(dtype=bool))
    if len(event_positions) == 0:
        return None
    pos = int(event_positions[-1])
    bars_since = len(ntd) - 1 - pos
    if bars_since > int(recent_bars):
        return None

    _, trend_slope, _ = regression_line(close, int(settings["trend_lookback"]))
    ntd_recent = ntd.dropna().iloc[-min(12, len(ntd.dropna())):]
    _, ntd_slope, _ = regression_line(ntd_recent, len(ntd_recent))
    cross_price = float(close.iloc[pos])
    last_price = float(close.iloc[-1])
    unit = "pips" if "=X" in symbol else "points"
    pip_size = (0.01 if "JPY" in symbol.upper() else 0.0001) if unit == "pips" else 1.0
    crossed_at = ntd.index[pos]
    return {
        "Symbol": symbol,
        "Bars Since Cross": bars_since,
        "Cross Time (Pacific)": pd.Timestamp(crossed_at).strftime("%Y-%m-%d %H:%M"),
        "NTD at Cross": round(float(ntd.iloc[pos]), 4),
        "Current NTD": round(float(ntd.iloc[-1]), 4),
        "NTD Direction": "Upward" if np.isfinite(ntd_slope) and ntd_slope >= 0 else "Downward",
        "Price Trend Direction": "Upward" if np.isfinite(trend_slope) and trend_slope >= 0 else "Downward",
        "Price at Cross": round(cross_price, 5),
        "Last Price": round(last_price, 5),
        "Move Since Cross": round((last_price - cross_price) / pip_size, 1),
        "Move Unit": unit,
    }




# =========================
# HMA(55) upward price-cross scanner
# =========================
def _scan_hma_price_cross_up(symbol: str, timeframe: str, settings: dict, recent_bars: int, hma_length: int = 55):
    """Find the most recent close-price upward HMA cross, with price trend at latest bar."""
    is_daily = timeframe == "Daily"
    df = fetch_market_ohlc(symbol, period="1y" if is_daily else "1mo",
                           interval="1d" if is_daily else "1h")
    if df.empty:
        return None
    close = coerce_series(df["Close"]).dropna()
    if len(close) < max(int(hma_length) + int(np.sqrt(hma_length)) + 3, 70):
        return None
    hma_line = hma(close, int(hma_length)).reindex(close.index)
    prev_price = close.shift(1)
    prev_hma = hma_line.shift(1)
    cross_mask = (prev_price <= prev_hma) & (close > hma_line)
    cross_mask = cross_mask.fillna(False)
    positions = np.flatnonzero(cross_mask.to_numpy(dtype=bool))
    if len(positions) == 0:
        return None
    pos = int(positions[-1])
    bars_since = len(close) - pos - 1
    if bars_since > int(recent_bars):
        return None
    _, trend_slope, _ = regression_line(close, int(settings["trend_lookback"]))
    if not np.isfinite(trend_slope):
        return None
    current_price = float(close.iloc[-1])
    price_at_cross = float(close.iloc[pos])
    current_hma = float(hma_line.iloc[-1])
    if not np.isfinite(current_hma):
        return None
    unit = "pips" if "=X" in symbol.upper() else "points"
    unit_size = (0.01 if "JPY" in symbol.upper() else 0.0001) if unit == "pips" else 1.0
    crossed_at = pd.Timestamp(close.index[pos])
    return {
        "Symbol": symbol,
        "Price Trend Direction": "Upward" if trend_slope >= 0 else "Downward",
        "Bars Since Cross": int(bars_since),
        "Cross Time (Pacific)": crossed_at.strftime("%Y-%m-%d %H:%M"),
        "Price at Cross": round(price_at_cross, 5),
        "Last Price": round(current_price, 5),
        "Current HMA": round(current_hma, 5),
        "Price Above HMA": bool(current_price > current_hma),
        "Move Since Cross": round((current_price - price_at_cross) / unit_size, 1),
        "Move Unit": unit,
        "Trend Slope": round(float(trend_slope), 7),
    }



# =========================
# Green / Red Zone onset scanner
# =========================
def scan_fresh_color_zone(symbol: str, timeframe: str, settings: dict, recent_bars: int):
    """Scan transitions of the same NTD sign that colors the chart's lower panel.

    A green zone starts when NTD crosses from <= 0 to > 0; a red zone starts
    when it crosses from >= 0 to < 0. Only report the current, fresh zone if
    NTD is still moving in that direction on the last bar.
    """
    is_daily = timeframe == "Daily"
    period = settings.get("daily_period", "1y") if is_daily else "1mo"
    interval = "1d" if is_daily else "1h"
    raw = fetch_market_ohlc(symbol, period=period, interval=interval)
    if raw.empty or len(raw) < max(20, int(settings["ntd_window"]) // 3):
        return None

    close = coerce_series(raw["Close"])
    ntd = normalized_trend(close, int(settings["ntd_window"]))
    npx = normalized_price(close, int(settings["ntd_window"]), int(settings["npx_smooth"]))

    # Match the regression trendline shown on the selected price chart.
    _, price_slope, price_r2 = regression_line(close, int(settings["trend_lookback"]))
    if np.isfinite(price_slope):
        price_trend = "Upward ↑" if price_slope > 0 else ("Downward ↓" if price_slope < 0 else "Flat →")
    else:
        price_trend = "Unknown"

    valid = ntd.dropna()
    if len(valid) < 3:
        return None

    last = float(ntd.iloc[-1])
    previous = float(ntd.iloc[-2])
    if not (np.isfinite(last) and np.isfinite(previous)):
        return None
    if last > 0 and last > previous:
        zone, event = "🟢 Green Zone — Going Up", (ntd.shift(1) <= 0) & (ntd > 0)
    elif last < 0 and last < previous:
        zone, event = "🔴 Red Zone — Going Down", (ntd.shift(1) >= 0) & (ntd < 0)
    else:
        return None

    positions = np.flatnonzero(event.fillna(False).to_numpy(dtype=bool))
    if len(positions) == 0:
        return None
    pos = int(positions[-1])
    bars_since = len(ntd) - 1 - pos
    if bars_since > int(recent_bars):
        return None

    return {
        "Symbol": symbol,
        "Zone": zone,
        "Price Trend": price_trend,
        "Trend Alignment": (
            "Aligned ✓"
            if (("Green Zone" in zone and price_trend == "Upward ↑")
                or ("Red Zone" in zone and price_trend == "Downward ↓"))
            else "Opposing ⚠"
            if price_trend in ("Upward ↑", "Downward ↓")
            else "Neutral / Unknown"
        ),
        "Price Trend Slope (pips/bar)" if "=X" in str(symbol).upper() else "Price Trend Slope (points/bar)": (
            round(price_slope / pip_size(symbol), 3) if np.isfinite(price_slope) else np.nan
        ),
        "Price Trend R²": round(price_r2, 3) if np.isfinite(price_r2) else np.nan,
        "Bars Since Start": bars_since,
        "Zone Started (Pacific)": pd.Timestamp(ntd.index[pos]).strftime("%Y-%m-%d %H:%M"),
        "Current NTD": round(last, 3),
        "NTD Change (1 bar)": round(last - previous, 3),
        "Smoothed NPX": round(safe_float(npx.iloc[-1]), 3),
        "Last Price": fmt_price(symbol, close.iloc[-1]),
    }


# =========================
# Fresh upward Smoothed NPX zero-line crossings
# =========================
def scan_smoothed_npx_up_cross(symbol: str, timeframe: str, settings: dict, recent_bars: int):
    """Find an upward NPX zero cross that remains positive on the latest bar.

    The price-trend category is based on the same closing-price linear
    regression used by the chart, not on the NPX slope.
    """
    is_daily = timeframe == "Daily"
    period = settings.get("daily_period", "1y") if is_daily else "1mo"
    interval = "1d" if is_daily else "1h"
    raw = fetch_market_ohlc(symbol, period=period, interval=interval)
    if raw.empty or len(raw) < max(20, int(settings["ntd_window"]) // 3):
        return None

    close = coerce_series(raw["Close"])
    npx = normalized_price(close, int(settings["ntd_window"]), int(settings["npx_smooth"]))
    if len(npx.dropna()) < 3:
        return None

    # A cross occurs on the first bar strictly above zero, after a bar at/below it.
    crossed = (npx.shift(1) <= 0.0) & (npx > 0.0)
    indices = np.flatnonzero(crossed.fillna(False).to_numpy(dtype=bool))
    if len(indices) == 0:
        return None

    cross_pos = int(indices[-1])
    bars_since = len(npx) - 1 - cross_pos
    now = safe_float(npx.iloc[-1])
    prev = safe_float(npx.iloc[-2])
    if (bars_since > int(recent_bars)
            or not (np.isfinite(now) and np.isfinite(prev))
            or now <= 0.0 or now <= prev):
        return None

    _, slope, r2 = regression_line(close, int(settings["trend_lookback"]))
    if not np.isfinite(slope):
        return None
    if slope > 0:
        price_trend = "Upward ↑"
        alignment = "Aligned ✓"
    elif slope < 0:
        price_trend = "Downward ↓"
        alignment = "Opposing ⚠"
    else:
        price_trend = "Flat →"
        alignment = "Neutral"

    unit = "pips/bar" if "=X" in str(symbol).upper() else "points/bar"
    slope_in_units = slope / pip_size(symbol) if "=X" in str(symbol).upper() else slope
    return {
        "Symbol": symbol,
        "Price Trend": price_trend,
        "Trend Alignment": alignment,
        "Bars Since Cross": int(bars_since),
        "Cross Time (Pacific)": pd.Timestamp(npx.index[cross_pos]).strftime("%Y-%m-%d %H:%M"),
        "NPX at Cross": round(safe_float(npx.iloc[cross_pos]), 3),
        "Current Smoothed NPX": round(now, 3),
        "NPX Change (1 bar)": round(now - prev, 3),
        f"Price Trend Slope ({unit})": round(slope_in_units, 3),
        "Price Trend R²": round(r2, 3) if np.isfinite(r2) else np.nan,
        "Last Price": fmt_price(symbol, close.iloc[-1]),
    }



# =========================
# 30-period EMA upward price-cross scanner
# =========================
def scan_ema30_price_cross_up(symbol: str, timeframe: str, settings: dict, recent_bars: int):
    """Latest close-price upward crossing of 30 EMA, grouped by chart trend slope."""
    is_daily = timeframe == "Daily"
    period = settings.get("daily_period", "1y") if is_daily else "1mo"
    raw = fetch_market_ohlc(symbol, period=period, interval="1d" if is_daily else "1h")
    if raw.empty:
        return None
    close = coerce_series(raw["Close"]).dropna()
    if len(close) < max(12, int(settings["trend_lookback"]) // 3):
        return None
    ema30_cross = ema(close, 30)
    events = ((close.shift(1) <= ema30_cross.shift(1)) & (close > ema30_cross)).fillna(False)
    positions = np.flatnonzero(events.to_numpy(dtype=bool))
    if len(positions) == 0:
        return None
    pos = int(positions[-1])
    bars_since = len(close) - 1 - pos
    if bars_since > int(recent_bars):
        return None
    # Keep active upward crosses only, rather than showing stale crosses
    # where the price has subsequently moved back below the 30 EMA.
    if not (np.isfinite(close.iloc[-1]) and np.isfinite(ema30_cross.iloc[-1])
            and close.iloc[-1] > ema30_cross.iloc[-1]):
        return None
    _, slope, r2 = regression_line(close, int(settings["trend_lookback"]))
    if not np.isfinite(slope):
        return None
    direction = "Upward ↑" if slope > 0 else ("Downward ↓" if slope < 0 else "Flat →")
    fx = "=X" in symbol.upper()
    unit = "pips" if fx else "points"
    unit_size = pip_size(symbol) if fx else 1.0
    return {
        "Symbol": symbol,
        "Price Trend": direction,
        "Trend Alignment": "Aligned ✓" if slope > 0 else ("Opposing ⚠" if slope < 0 else "Neutral"),
        "Bars Since Cross": bars_since,
        "Cross Time (Pacific)": pd.Timestamp(close.index[pos]).strftime("%Y-%m-%d %H:%M"),
        "Price at Cross": fmt_price(symbol, close.iloc[pos]),
        "Last Price": fmt_price(symbol, close.iloc[-1]),
        "Current 30 EMA": fmt_price(symbol, ema30_cross.iloc[-1]),
        f"Price Above EMA ({unit})": round((close.iloc[-1] - ema30_cross.iloc[-1]) / unit_size, 2),
        f"Move Since Cross ({unit})": round((close.iloc[-1] - close.iloc[pos]) / unit_size, 2),
        f"Price Trend Slope ({unit}/bar)": round(slope / unit_size, 3),
        "Price Trend R²": round(r2, 3) if np.isfinite(r2) else np.nan,
    }


def calculate_chart_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder-smoothed RSI shared by the TradingView chart and RSI scanner."""
    close = coerce_series(close)
    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_gain = gains.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = losses.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    ratio = avg_gain / avg_loss.replace(0, np.nan)
    result = 100.0 - 100.0 / (1.0 + ratio)
    result = result.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    result = result.mask((avg_gain == 0) & (avg_loss > 0), 0.0)
    return result.mask((avg_gain == 0) & (avg_loss == 0), 50.0)


def scan_rsi_oversold(symbol: str, timeframe: str, settings: dict) -> dict | None:
    """Return current RSI <= 30 symbols with closing-price regression trend."""
    daily = timeframe == "Daily"
    period = settings.get("daily_period", "1y") if daily else "1mo"
    interval = "1d" if daily else "1h"
    raw = fetch_market_ohlc(symbol, period=period, interval=interval)
    if raw.empty or len(raw) < max(35, int(settings["trend_lookback"]) // 2):
        return None
    close = coerce_series(raw["Close"]).dropna()
    rsi = calculate_chart_rsi(close, 14)
    current_rsi = safe_float(rsi.iloc[-1])
    if not np.isfinite(current_rsi) or current_rsi > 30.0:
        return None

    _, slope, r2 = regression_line(close, int(settings["trend_lookback"]))
    if not np.isfinite(slope):
        return None
    direction = "Upward ↑" if slope > 0 else ("Downward ↓" if slope < 0 else "Flat →")
    size = pip_size(symbol) if "=X" in symbol.upper() else 1.0
    unit = "pips/bar" if "=X" in symbol.upper() else "points/bar"
    return {
        "Symbol": symbol,
        "RSI (14)": round(current_rsi, 2),
        "Price Trend": direction,
        "Last Price": fmt_price(symbol, close.iloc[-1]),
        "Trend Slope": round(slope / size, 3),
        "Slope Unit": unit,
        "Trend R²": round(r2, 3) if np.isfinite(r2) else np.nan,
        "RSI Change (1 bar)": round(current_rsi - safe_float(rsi.iloc[-2]), 2),
        "Last Bar (Pacific)": close.index[-1].strftime("%Y-%m-%d %H:%M"),
    }


# =========================
# TradingView-inspired chart (independent of trade-plan chart)
# =========================
def _supertrend_10_3(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Standard SuperTrend: Wilder ATR(10), multiplier 3, trailing final bands."""
    high = coerce_series(df["High"])
    low = coerce_series(df["Low"])
    close = coerce_series(df["Close"])
    mid = (high + low) / 2.0
    vol = atr(df, 10)
    upper = (mid + 3.0 * vol).to_numpy(dtype=float)
    lower = (mid - 3.0 * vol).to_numpy(dtype=float)
    prices = close.to_numpy(dtype=float)
    n = len(df)
    final_up, final_low = upper.copy(), lower.copy()
    bullish = np.ones(n, dtype=bool)
    for i in range(1, n):
        if upper[i] < final_up[i-1] or prices[i-1] > final_up[i-1]:
            final_up[i] = upper[i]
        else:
            final_up[i] = final_up[i-1]
        if lower[i] > final_low[i-1] or prices[i-1] < final_low[i-1]:
            final_low[i] = lower[i]
        else:
            final_low[i] = final_low[i-1]
        if prices[i] > final_up[i-1]:
            bullish[i] = True
        elif prices[i] < final_low[i-1]:
            bullish[i] = False
        else:
            bullish[i] = bullish[i-1]
    line = np.where(bullish, final_low, final_up)
    return pd.Series(line, index=df.index), pd.Series(bullish, index=df.index)


def render_tradingview_style_chart(symbol: str, df: pd.DataFrame, timeframe: str) -> None:
    """Candlesticks with a single, dual-axis RSI/MACD overlay panel."""
    from matplotlib.patches import Rectangle
    if df.empty or len(df) < 35:
        st.info("At least 35 price bars are needed to display this chart.")
        return

    display_df = df.tail(180 if timeframe == "Hourly" else 160).copy()
    x = np.arange(len(display_df), dtype=float)
    full_close = coerce_series(df["Close"])
    fast = ema(full_close, 9).loc[display_df.index]
    slow = full_close.rolling(35, min_periods=35).mean().loc[display_df.index]
    _, full_bb_up, full_bb_low = bollinger(full_close, 20, 2)
    bb_up = full_bb_up.loc[display_df.index]
    bb_low = full_bb_low.loc[display_df.index]
    superline, superup = _supertrend_10_3(df)
    superline = superline.loc[display_df.index]
    superup = superup.loc[display_df.index]
    full_macd = ema(full_close, 12) - ema(full_close, 26)
    full_signal = ema(full_macd, 9)
    macd = full_macd.loc[display_df.index]
    signal = full_signal.loc[display_df.index]
    histogram = macd - signal

    # Share RSI computation with the RSI <= 30 scanner to prevent divergences.
    full_rsi = calculate_chart_rsi(full_close, 14)
    rsi = full_rsi.loc[display_df.index]
    rsi_signal = full_rsi.ewm(span=9, adjust=False, min_periods=1).mean().loc[display_df.index]

    # One shared lower panel: RSI is on the right axis (0-100), while MACD
    # keeps its true units on a left-side secondary axis.
    fig = plt.figure(figsize=(15.2, 8.7), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[3.3, 1.45], hspace=0.13)
    ax = fig.add_subplot(gs[0])
    rsi_ax = fig.add_subplot(gs[1], sharex=ax)
    fig.subplots_adjust(left=0.09, right=0.865, top=0.93, bottom=0.105)
    fig.suptitle(f"{symbol.replace('=X', '').replace('USD', '/USD') if symbol == 'GBPUSD=X' else symbol} · {('1h' if timeframe == 'Hourly' else '1D')}  |  Candlesticks & Trend Indicators",
                 fontsize=14, fontweight="bold", y=0.975)

    up_color, down_color = "#0f9d82", "#e04451"
    candle_width = 0.65
    o = display_df["Open"].to_numpy(dtype=float)
    h = display_df["High"].to_numpy(dtype=float)
    l = display_df["Low"].to_numpy(dtype=float)
    c = display_df["Close"].to_numpy(dtype=float)
    for i in range(len(display_df)):
        rising = c[i] >= o[i]
        color = up_color if rising else down_color
        ax.vlines(x[i], l[i], h[i], color=color, linewidth=0.85, zorder=4)
        body_bottom = min(o[i], c[i])
        body_height = max(abs(c[i]-o[i]), 1e-8)
        ax.add_patch(Rectangle((x[i]-candle_width/2, body_bottom),
                               candle_width, body_height, facecolor=color,
                               edgecolor=color, lw=0.5, zorder=5))
    ax.fill_between(x, bb_low.to_numpy(dtype=float), bb_up.to_numpy(dtype=float),
                    color="#84bdea", alpha=0.12, label="BB (20, 2)", zorder=0)
    ax.plot(x, bb_up.to_numpy(dtype=float), color="#acc6dc", alpha=.55, linewidth=.75)
    ax.plot(x, bb_low.to_numpy(dtype=float), color="#acc6dc", alpha=.55, linewidth=.75)
    ax.plot(x, fast.to_numpy(dtype=float), color="#6034ae", linewidth=2.0, label="EMA 9", zorder=7)
    ax.plot(x, slow.to_numpy(dtype=float), color="#1686c4", linewidth=2.2, label="SMA 35", zorder=6)
    su = superup.to_numpy(dtype=bool)
    stline = superline.to_numpy(dtype=float)
    # Use separate series to avoid drawing vertical connections across trend flips.
    ax.plot(x, np.where(su, stline, np.nan), color="#237e52", linewidth=2.4,
            label="SuperTrend Bull", drawstyle="steps-post", zorder=6)
    ax.plot(x, np.where(~su, stline, np.nan), color="#f5a53b", linewidth=2.4,
            label="SuperTrend Bear", drawstyle="steps-post", zorder=6)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.grid(True, alpha=.13)
    ax.legend(loc="upper left", fontsize=8, ncol=3, framealpha=.85)
    ax.tick_params(axis="x", labelbottom=False)

    # Screenshot-style COMBINED RSI + MACD panel.
    # RSI reference levels and the true RSI curve use the right-hand scale.
    # MACD and its signal use a separate, zero-centered left scale; they are
    # overlaid in the same panel, NOT misrepresented as RSI numbers.
    rsi_ax.axhspan(30, 70, color="#8e72bc", alpha=0.10, zorder=0)
    rsi_ax.axhline(70, color="#404040", linewidth=2.0,
                   linestyle=(0, (7, 7)), zorder=1)
    rsi_ax.axhline(50, color="#5178ef", linewidth=1.25,
                   linestyle="--", zorder=1)
    rsi_ax.axhline(30, color="#777777", linewidth=1.8, zorder=1)
    rsi_ax.plot(x, rsi.to_numpy(dtype=float), color="#9774b5",
                linewidth=1.5, alpha=.72, label="RSI 14", zorder=3)
    rsi_ax.plot(x, rsi_signal.to_numpy(dtype=float), color="#b9a2cf",
                linewidth=1.35, linestyle=":", alpha=.85,
                label="RSI EMA 9", zorder=3)
    rsi_ax.set_ylim(15, 85)
    rsi_ax.set_yticks([30, 40, 50, 60, 70])
    rsi_ax.yaxis.tick_right()
    rsi_ax.yaxis.set_label_position("right")
    rsi_ax.grid(True, alpha=.12)

    # Make the left axis transparent so it does not obscure the RSI shading.
    macd_ax = rsi_ax.twinx()
    macd_ax.yaxis.tick_left()
    macd_ax.yaxis.set_label_position("left")
    macd_ax.patch.set_visible(False)
    macd_ax.spines["right"].set_visible(False)
    all_values = np.r_[macd.to_numpy(dtype=float),
                       signal.to_numpy(dtype=float),
                       histogram.to_numpy(dtype=float)]
    finite_values = all_values[np.isfinite(all_values)]
    limit = max(float(np.max(np.abs(finite_values))) * 1.16, 1e-8) if finite_values.size else 1.0
    # Zero MACD aligns precisely with the RSI 50 reference line.
    macd_ax.set_ylim(-limit * 1.75, limit * 1.75)
    macd_ax.axhline(0, color="#777777", linewidth=.7, alpha=.5, zorder=1)
    macd_ax.bar(x, histogram.to_numpy(dtype=float), width=.65,
                color=np.where(histogram.to_numpy(dtype=float) >= 0,
                               "#0f9d82", "#e04451"),
                alpha=.16, label="MACD histogram", zorder=2)
    macd_ax.plot(x, macd.to_numpy(dtype=float), color="#248ceb",
                 linewidth=2.9, label="MACD 12,26", zorder=5)
    macd_ax.plot(x, signal.to_numpy(dtype=float), color="#ee7c29",
                 linewidth=2.9, label="MACD signal 9", zorder=5)
    macd_ax.tick_params(axis="y", labelsize=8, colors="#555555")
    rsi_ax.set_title("RSI (right scale) + MACD (left scale) — combined",
                     loc="left", fontsize=10)
    # One compact legend outside the data-heavy portion of the plot.
    lines1, labels1 = rsi_ax.get_legend_handles_labels()
    lines2, labels2 = macd_ax.get_legend_handles_labels()
    rsi_ax.legend(lines2 + lines1, labels2 + labels1,
                  loc="upper left", fontsize=7, ncol=3,
                  framealpha=.82, borderpad=.35)

    tick_count = min(8, len(display_df))
    indices = np.linspace(0, len(display_df)-1, tick_count, dtype=int)
    rsi_ax.set_xticks(indices)
    rsi_ax.set_xticklabels([
        display_df.index[i].strftime(
            "%m-%d %H:%M" if timeframe == "Hourly" else "%Y-%m-%d"
        ) for i in indices
    ], fontsize=8)
    rsi_ax.set_xlim(-1, len(display_df) + 3)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# MTF Alignment is the first (default) tab; the page reloads every 2 minutes and the
# scans (shared by every visitor, see run_mtf_scan) rerun when older than MTF_REFRESH_SECONDS.
# The reloads stop after an hour without a click, so forgotten browser tabs don't keep
# the app busy (Streamlit Cloud's memory limit, Dec 2026).
MTF_REFRESH_SECONDS = 120
AUTO_REFRESH_LIMIT = 30
try:
    from streamlit_autorefresh import st_autorefresh
    if st_autorefresh(interval=MTF_REFRESH_SECONDS * 1000, limit=AUTO_REFRESH_LIMIT, key="mtf_autorefresh") >= AUTO_REFRESH_LIMIT:
        st.info("Auto-refresh paused after an hour. Reload the page to resume it.")
except ImportError:
    pass
tab_alignment, tab_trades, tab_paper, tab_d95, tab_daily, tab_chart = st.tabs(
    ["MTF Alignment", "Trades", "Paper trades", "Daily 95%", "Daily", "Trading Chart"])


def _chart_timeframe_config(base_cfg: dict, timeframe: str) -> dict:
    """Use current dashboard settings for hourly; full daily bars for Daily."""
    selected = base_cfg.copy()
    if timeframe == "Daily":
        selected["period"] = base_cfg.get("daily_period", "1y")
        selected["interval"] = "1d"
    selected["right_padding"] = max(4, int(base_cfg.get("right_padding", 12)))
    return selected


with tab_chart:
    st.subheader("Trading Chart")
    selected_chart_tf = st.radio(
        "Chart timeframe", ["Hourly", "Daily"], horizontal=True,
        key="merged_trading_chart_timeframe",
    )
    chart_cfg = _chart_timeframe_config(cfg, selected_chart_tf)
    chart_data = fetch_market_ohlc(symbol, chart_cfg["period"], chart_cfg["interval"])
    if chart_data.empty:
        st.warning(f"No {selected_chart_tf.lower()} price data is available for {symbol}.")
    else:
        chart_data = prepare_indicators(chart_data, chart_cfg, symbol)
        _, chart_slope, _ = regression_line(chart_data["Close"], chart_cfg["trend_lookback"])
        chart_trade = classify_trade(symbol, chart_data, chart_slope, chart_cfg)
        chart_state = chart_trade.get("State", "WAIT")
        chart_css = "signal-buy" if "BUY" in chart_state else ("signal-sell" if "SELL" in chart_state else "signal-wait")
        st.markdown(
            f"""<div class="{chart_css}">
            {chart_state} / {chart_trade.get('Trade Action', 'WAIT')} —
            {chart_trade.get('Reason', '')}<br>
            Long: {safe_float(chart_trade.get('Long Probability')):.0f}% |
            Short: {safe_float(chart_trade.get('Short Probability')):.0f}% |
            Edge: {safe_float(chart_trade.get('Probability Edge')):.0f}%<br>
            {chart_trade.get('Trade Instruction', '')}
            </div>""",
            unsafe_allow_html=True,
        )
        metrics = st.columns(7)
        metrics[0].metric("Last Close", fmt_price(symbol, chart_trade.get("Last Close")))
        metrics[1].metric("Trade Action", chart_trade.get("Trade Action", "WAIT"))
        metrics[2].metric("Long Prob.", f"{safe_float(chart_trade.get('Long Probability')):.0f}%")
        metrics[3].metric("Short Prob.", f"{safe_float(chart_trade.get('Short Probability')):.0f}%")
        metrics[4].metric("Structure", chart_trade.get("Current Structure", "Mixed"))
        render_structure_trend_badge(metrics[4], chart_trade)
        metrics[5].metric("S/R Reversal", f"{safe_float(chart_trade.get('S/R Reversal')):+.2f}")
        metrics[6].metric("ADX", f"{safe_float(chart_trade.get('ADX')):.1f}")
        render_probability_action_panel(chart_trade, view_label=selected_chart_tf)
        plot_forex_chart(symbol, chart_data, chart_cfg, chart_trade)
        with st.expander("Current setup details", expanded=False):
            st.dataframe(pd.DataFrame([format_trade_row(symbol, chart_trade)]),
                         use_container_width=True, hide_index=True)


# Removed unused tab_tv_chart page to keep only Trading Chart and MTF Alignment.


# Removed unused tab_rsi_oversold page to keep only Trading Chart and MTF Alignment.


# Removed unused tab_green_zone page to keep only Trading Chart and MTF Alignment.


# Removed unused tab_npx_up_cross page to keep only Trading Chart and MTF Alignment.



# Removed unused tab_ema30_cross page to keep only Trading Chart and MTF Alignment.


# Removed unused tab_scanner page to keep only Trading Chart and MTF Alignment.


# Removed unused tab_buy_sell page to keep only Trading Chart and MTF Alignment.





# =========================
# Probability Favorites — shares the chart's exact probability-read classifier.
# =========================
def scan_probability_favorites(symbol: str, scan_cfg: dict) -> dict | None:
    """Classify a symbol exactly as its chart probability panel does."""
    data = fetch_market_ohlc(symbol, scan_cfg["period"], scan_cfg["interval"])
    if data.empty or len(data) < max(60, scan_cfg["trend_lookback"] // 2):
        return None
    data = prepare_indicators(data, scan_cfg, symbol)
    _, slope, _ = regression_line(data["Close"], scan_cfg["trend_lookback"])
    trade = classify_trade(symbol, data, slope, scan_cfg)
    read = probability_trade_read(trade)
    label_map = {
        "BUY / Long favored": "Buy Favored",
        "SELL / Short favored": "Sell Favored",
        "BUY Watch": "Buy Watch",
        "SELL Watch": "Sell Watch",
    }
    category = label_map.get(read["Read"])
    if category is None:
        return None  # WAIT signals are not part of these four groups.
    timestamp = trade.get("Last Bar Timestamp")
    try:
        date_text = pd.Timestamp(timestamp).strftime("%Y-%m-%d %H:%M %Z")
    except Exception:
        date_text = "n/a"
    return {
        "Category": category,
        "Symbol": symbol,
        "Long %": round(read["Long Probability"], 1),
        "Short %": round(read["Short Probability"], 1),
        "Edge %": round(read["Probability Edge"], 1),
        "Price Trend": trade_trend_alignment(trade)["Trend Direction"],
        "Signal State": trade.get("State", "WAIT"),
        "Last Price": fmt_price(symbol, trade.get("Last Close")),
        "Entry Zone": trade.get("Entry Zone", "n/a"),
        "Target": trade.get("Target 1", "n/a"),
        "Stop": trade.get("Stop / Invalidation", "n/a"),
        "Plan": "Watch only" if trade.get("Plan Indicative") else "Setup",
        "Last Bar (Pacific)": date_text,
        "ADX": safe_float(trade.get("ADX")),
        "S/R Reversal": safe_float(trade.get("S/R Reversal")),
        "NTD": safe_float(trade.get("NTD")),
        "Price Slope": safe_float(slope),
        "EMA30": safe_float(data["EMA30"].iloc[-1]),
        # The panel's NTD trend line, as the chart draws it.
        "NTD Slope": safe_float(regression_line(data["NTD"], min(scan_cfg["trend_lookback"], max(5, len(data) // 2)))[1]),
    }


# Removed unused tab_favorites page to keep only Trading Chart and MTF Alignment.

# =========================
# Multi-Timeframe Alignment — compare the exact chart probability categories
# =========================
def classify_multitimeframe_alignment(daily_category: str, hourly_category: str) -> tuple[str, str]:
    """Return a non-trading directional interpretation and its display group.

    A Watch category is NOT a confirmed entry. Opposing directions remain
    conflicts even if one or both signals are only Watch.
    """
    d = str(daily_category or "WAIT")
    h = str(hourly_category or "WAIT")
    def side(value):
        if value.startswith("Buy "):
            return "buy"
        if value.startswith("Sell "):
            return "sell"
        return None

    ds, hs = side(d), side(h)
    if ds and hs and ds != hs:
        return "Conflicting", "Conflicting"
    if ds == hs == "buy":
        if d == "Buy Favored" and h == "Buy Favored":
            return "Bullish aligned — both favored", "Bullish"
        if d == "Buy Favored":
            return "Bullish aligned — hourly watch", "Bullish"
        if h == "Buy Favored":
            return "Early bullish — daily watch", "Bullish"
        return "Bullish watch — both developing", "Bullish"
    if ds == hs == "sell":
        if d == "Sell Favored" and h == "Sell Favored":
            return "Bearish aligned — both favored", "Bearish"
        if d == "Sell Favored":
            return "Bearish aligned — hourly watch", "Bearish"
        if h == "Sell Favored":
            return "Early bearish — daily watch", "Bearish"
        return "Bearish watch — both developing", "Bearish"
    if ds and not hs:
        return "Daily-only bias — hourly WAIT", "Unconfirmed"
    if hs and not ds:
        return "Hourly-only signal — daily WAIT", "Unconfirmed"
    return "WAIT — no directional edge", "Unconfirmed"


def _pips_or_dollars_value(symbol: str, pips: float) -> float:
    """Pips for FX; for stocks the same distance in dollars (pip_size is a cent)."""
    if "=X" in str(symbol).upper():
        return round(pips + 1e-8, 1)
    return round(pips * 0.01 + 1e-8, 2)


def _pips_or_dollars(symbol: str, pips: float, unit: bool = True) -> str:
    """'+23.5 pips' for FX, '+$4.49' for stocks."""
    if "=X" in str(symbol).upper():
        pips = 0.0 if abs(pips) < 0.05 else pips
        return f"{pips:+.1f}" + (" pips" if unit else "")
    dollars = pips * 0.01
    dollars = 0.0 if abs(dollars) < 0.005 else dollars
    return f"{'+' if dollars >= 0 else '−'}${abs(dollars):,.2f}"


def _vs_entry(symbol: str, price_text: str, entry: float) -> str:
    """How far the price now is above or below the suggested entry."""
    nums = _trade_level_numbers(price_text)
    if not nums or not np.isfinite(entry):
        return "—"
    gap = (nums[0] - entry) / pip_size(symbol)
    if abs(_pips_or_dollars_value(symbol, gap)) < 1e-9:
        return "at entry"
    return _pips_or_dollars(symbol, abs(gap), unit=True).lstrip("+") + (" above" if gap > 0 else " below")


def _read_side(read: str):
    if read in ("BUY / Long favored", "BUY Watch"):
        return "buy"
    if read in ("SELL / Short favored", "SELL Watch"):
        return "sell"
    return None


def _side_run_start(symbol: str, time_cfg: dict, side: str, max_back: int):
    """First bar of the current run where this chart has read `side` (buy/sell).

    Steps back one bar at a time, re-reading the chart as it looked then (the
    indicators only use past bars, so they're computed once). Returns
    (timestamp, close at that bar, capped, reads), capped=True when the run is
    longer than max_back bars; reads = [(bar time, read)] for the run, newest first.
    """
    data = fetch_market_ohlc(symbol, time_cfg["period"], time_cfg["interval"])
    if data.empty:
        return None
    df = prepare_indicators(data, time_cfg, symbol)
    min_bars = max(60, time_cfg["trend_lookback"] // 2)
    start, reads = len(df) - 1, []
    for n in range(len(df), max(min_bars, len(df) - max_back) - 1, -1):
        sub = df.iloc[:n]
        _, slope, _ = regression_line(sub["Close"], time_cfg["trend_lookback"])
        read = probability_trade_read(classify_trade(symbol, sub, slope, time_cfg))["Read"]
        if _read_side(read) != side:
            break
        start = n - 1
        reads.append((pd.Timestamp(sub.index[-1]), read))
    else:
        return df.index[start], safe_float(df["Close"].iloc[start]), True, reads
    return df.index[start], safe_float(df["Close"].iloc[start]), False, reads


def favored_window(d_reads: list, h_reads: list, side: str):
    """When both charts were last Favored together within the current alignment.

    Returns ("since", start, None) while both are Favored now, ("last", start,
    end) for the most recent stretch when they were, or None if they weren't.
    Each intraday bar is paired with the latest daily read at or before it.
    """
    fav = "BUY / Long favored" if side == "buy" else "SELL / Short favored"
    daily = sorted((t if t.tzinfo else t.tz_localize(PACIFIC), r) for t, r in d_reads)

    def daily_at(t):
        r = None
        for dt, dr in daily:
            if dt <= t.tz_convert(dt.tz):
                r = dr
        return r

    both = [(t, r == fav and daily_at(t) == fav) for t, r in h_reads]   # newest first
    first = next((i for i, (_, b) in enumerate(both) if b), None)
    if first is None:
        return None
    j = first
    while j + 1 < len(both) and both[j + 1][1]:
        j += 1
    return ("since", both[j][0], None) if first == 0 else ("last", both[j][0], both[first][0])


def alignment_start(symbol: str, daily_cfg: dict, hourly_cfg: dict, side: str):
    """When the Daily and Hourly charts last began agreeing on `side`: the later
    of the two runs' first bars. Daily runs are traced back up to 60 bars,
    Hourly up to 2 days of bars."""
    per_day = {"5m": 288, "15m": 96, "30m": 48, "60m": 24, "1h": 24, "2h": 12}.get(str(hourly_cfg.get("interval")), 96)
    d = _side_run_start(symbol, daily_cfg, side, 60)
    h = _side_run_start(symbol, hourly_cfg, side, 2 * per_day)
    if d is None or h is None:
        return None
    d_time, h_time = pd.Timestamp(d[0]), pd.Timestamp(h[0])
    if d_time.tzinfo is None:
        d_time = d_time.tz_localize(PACIFIC)
    later_is_hourly = h_time >= d_time.tz_convert(h_time.tz)
    when = h_time if later_is_hourly else d_time
    capped = h[2] if later_is_hourly else d[2]
    favored = favored_window(d[3], h[3], side)
    # Price when they began agreeing: the Hourly close at (or just after) that time.
    hourly = fetch_market_ohlc(symbol, hourly_cfg["period"], hourly_cfg["interval"])
    after = hourly.loc[hourly.index >= when.tz_convert(hourly.index.tz)] if not hourly.empty else hourly
    price = safe_float(after["Close"].iloc[0]) if len(after) else h[1]
    just = len(after) <= 1   # began on the latest (still forming) candle: no move to measure yet
    return when, price, capped, favored, just


def alert_grade(symbol: str, side: str, daily_row: dict, hourly_row: dict) -> str:
    """Forex only, as the email alerts. Strong: at least 2 of Daily ADX >= 25,
    Hourly S/R Reversal and Hourly NTD on the trade's side of 0.0. Lines: the price
    and NTD trend lines, Daily and Hourly, all four sloping the trade's way.
    Backtest (2-hour charts, 31 pairs, Apr 2024 - Dec 2026, the alerts' limit
    orders): Best (both) +20.5 pips a trade, 65% in profit; Good (one) about +8.5,
    51%; Standard +7.7, 47%."""
    if "=X" not in symbol.upper():
        return "—"
    sg = 1 if side == "Bullish" else -1
    adx = safe_float(daily_row.get("ADX"))
    n = int(adx >= 25) + int(sg * safe_float(hourly_row.get("S/R Reversal")) > 0) \
        + int(sg * safe_float(hourly_row.get("NTD")) > 0)
    lines = sum(sg * safe_float(row.get(k)) > 0 for row in (daily_row, hourly_row) for k in ("Price Slope", "NTD Slope"))
    strong, four = n >= 2, lines == 4
    name = "⭐⭐⭐ Best" if strong and four else "⭐⭐ Strong" if strong else "Standard"
    return f"{name} ({n}/3 · lines {lines}/4)"


def _ago(ts) -> str:
    """How long ago, for the time columns: '(25 min ago)', '(3 h 10 min ago)', '(2 d 4 h ago)'."""
    mins = max(0, int((pd.Timestamp.now(tz="UTC") - pd.Timestamp(ts).tz_convert("UTC")).total_seconds() // 60))
    if mins < 60:
        return f"({mins} min ago)"
    if mins < 24 * 60:
        return f"({mins // 60} h {mins % 60} min ago)"
    return f"({mins // 1440} d {mins % 1440 // 60} h ago)"


@st.cache_data(ttl=110, show_spinner=False)
def fetch_mtf_history(market: str) -> dict:
    """Every alignment of the last 7 days, recorded by the Stock Wizard server."""
    import requests
    r = requests.get("https://stock-wizard.onrender.com/api/mtf/history",
                     params={"market": market, "days": 7}, timeout=90)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=110, show_spinner=False)
def _latest_prices(symbols: tuple) -> dict:
    out = {}
    for s in symbols:
        d = fetch_market_ohlc(s, "5d", "15m")
        if not d.empty:
            out[s] = safe_float(d["Close"].iloc[-1])
    return out


@st.cache_data(ttl=110, show_spinner=False)
def fetch_mtf_trades(market: str, weeks_back: int) -> dict:
    """The email alerts' trades for one trading week, from the Stock Wizard server."""
    import requests
    r = requests.get("https://stock-wizard.onrender.com/api/mtf/trades",
                     params={"market": market, "weeks_back": weeks_back}, timeout=90)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=110, show_spinner=False)
def fetch_sr_paper() -> dict:
    """The S/R turn-back paper trades, from the Stock Wizard server."""
    import requests
    r = requests.get("https://stock-wizard.onrender.com/api/sr/paper", params={"days": 120}, timeout=90)
    r.raise_for_status()
    return r.json()


@st.cache_resource
def _d95_store() -> dict:
    return {}


def daily95_history(symbol: str, settings: dict) -> pd.DataFrame | None:
    """The Daily chart's Long % and Short % at the end of every hour since the week's
    open, as the Daily chart read then (the day's candle so far, from 1-hour bars;
    days are UTC days, as the Daily chart's candles). Finished hours are kept."""
    dcfg = _chart_timeframe_config(settings, "Daily")
    daily = fetch_market_ohlc(symbol, dcfg["period"], "1d")
    hourly = fetch_market_ohlc(symbol, "1mo", "60m")
    if daily.empty or hourly.empty or len(daily) < 60:
        return None
    utc = lambda idx: pd.DatetimeIndex(idx).tz_convert("UTC")
    daily = daily.copy(); daily.index = utc(daily.index).normalize()
    hourly = hourly.copy(); hourly.index = utc(hourly.index)
    hourly = hourly[hourly.index >= week_open(symbol) - pd.Timedelta(hours=1)]
    key = (symbol, repr(sorted((k, repr(v)) for k, v in dcfg.items() if k not in ("right_padding",))))
    store = _d95_store().setdefault(key, {})
    rows, last_t = [], hourly.index[-1] if len(hourly) else None
    for t in hourly.index:
        got = None if t == last_t else store.get(t)
        if got is None:
            day = t.normalize(); today = hourly[(hourly.index.normalize() == day) & (hourly.index <= t)]
            bar = pd.DataFrame({"Open": [today.Open.iloc[0]], "High": [today.High.max()], "Low": [today.Low.min()],
                                "Close": [today.Close.iloc[-1]], "Volume": [0.0]}, index=[day])
            data = pd.concat([daily[daily.index < day][["Open", "High", "Low", "Close", "Volume"]] if "Volume" in daily
                              else daily[daily.index < day].assign(Volume=0.0), bar])
            data.index = data.index.tz_convert(PACIFIC)
            df = prepare_indicators(data, dcfg, symbol)
            _, slope, _ = regression_line(df["Close"], dcfg["trend_lookback"])
            p = probability_trade_read(classify_trade(symbol, df, slope, dcfg))
            got = (safe_float(p["Long Probability"]), safe_float(p["Short Probability"]))
            if t != last_t:
                store[t] = got
        rows.append((t, *got, float(hourly.loc[t, "Open"]), float(hourly.loc[t, "Close"])))
    if len(store) > 400:
        for t in [t for t in store if t < hourly.index[0]]:
            del store[t]
    return pd.DataFrame(rows, columns=["t", "long", "short", "open", "close"]).set_index("t")


def hourly95_history(symbol: str, settings: dict) -> pd.DataFrame | None:
    """The 1-hour chart's Long % and Short % at every finished hour since the week's
    open (the 480 candles up to it, as the alerts read). Finished hours are kept."""
    hcfg = dict(_chart_timeframe_config(settings, "Hourly"), period="1mo", interval="60m")
    data = fetch_market_ohlc(symbol, "1mo", "60m")
    min_bars = max(60, int(hcfg["trend_lookback"]) // 2)
    if data.empty or len(data) <= min_bars:
        return None
    utc_idx = pd.DatetimeIndex(data.index).tz_convert("UTC")
    key = ("1h", symbol, repr(sorted((k, repr(v)) for k, v in hcfg.items() if k not in ("right_padding",))))
    store = _d95_store().setdefault(key, {})
    first = max(min_bars, int((utc_idx < week_open(symbol)).sum()))
    rows = []
    for n in range(first + 1, len(data) + 1):
        t, last = utc_idx[n - 1], n == len(data)
        got = None if last else store.get(t)
        if got is None:
            df = prepare_indicators(data.iloc[max(0, n - 480):n], hcfg, symbol)
            _, slope, _ = regression_line(df["Close"], hcfg["trend_lookback"])
            p = probability_trade_read(classify_trade(symbol, df, slope, hcfg))
            got = (safe_float(p["Long Probability"]), safe_float(p["Short Probability"]))
            if not last:
                store[t] = got
        rows.append((t, *got, float(data["Open"].iat[n - 1]), float(data["Close"].iat[n - 1])))
    if len(store) > 400:
        for t in [t for t in store if t < utc_idx[first]]:
            del store[t]
    return pd.DataFrame(rows, columns=["t", "long", "short", "open", "close"]).set_index("t")


@st.cache_data(ttl=MTF_REFRESH_SECONDS - 10, max_entries=4, show_spinner="Reading each symbol's chart hour by hour…")
def run_daily95_scan(universe: tuple, settings: dict, level: float, timeframe: str = "Daily") -> dict:
    """Every time a symbol's Daily Long % or Short % reached `level` this week: when,
    the price then, the price at the end of that trading day (or now), and whether it is still there."""
    now_rows, day_rows, errors = [], [], []
    for sym in universe:
        try:
            h = (daily95_history if timeframe == "Daily" else hourly95_history)(sym, settings)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{sym}: {exc}"); continue
        if h is None or h.empty:
            continue
        pip = pip_size(sym)
        for col, side, sg in (("long", "Buy", 1), ("short", "Sell", -1)):
            on = (h[col] >= level).to_numpy()
            seen_days = set()
            for i in range(len(h)):
                if not on[i] or (i > 0 and on[i - 1]):
                    continue
                t = h.index[i]; then = h["close"].iat[i]      # read at the end of hour t: the price then is its close
                at_open = i == 0                                # already there when the week opened: not counted
                first_today = t.normalize() not in seen_days    # a flicker back to 95% the same day is not a new turn
                seen_days.add(t.normalize())
                day = h[h.index.normalize() == t.normalize()]
                ended = t.normalize() < pd.Timestamp.now(tz="UTC").normalize()
                end_px = day["close"].iat[-1]
                j = i
                while j + 1 < len(h) and on[j + 1]:
                    j += 1
                still = j == len(h) - 1
                drop_t = None if still else h.index[j + 1]
                drop_px = None if still else h["close"].iat[j + 1]
                if first_today and not at_open:   # already there at the week's open: not actionable
                    now_px = h["close"].iat[-1]
                    now_rows.append({"Symbol": sym, "Side": side, "t": t, "then": then, "now": now_px, "at_open": at_open,
                                     "Pips": sg * (now_px - then) / pip, "Daily %": h[col].iat[-1], "still": still,
                                     "drop_t": drop_t, "drop_pips": None if still else sg * (drop_px - then) / pip})
                if not at_open and first_today:
                    day_rows.append({"Symbol": sym, "Side": side, "Turned (UTC day)": t.normalize(), "t": t, "then": then,
                                     "end": end_px, "Day pips": sg * (end_px - then) / pip, "day_over": ended, "still": still})
    return {"now": now_rows, "days": day_rows, "errors": errors, "at": time.time(),
            "timestamp": pd.Timestamp.now(tz=PACIFIC).strftime("%Y-%m-%d %H:%M:%S %Z")}


def render_daily95() -> None:
    """Symbols whose Daily chart is at 95% (Long or Short): since when, pips since, and how
    each one did by the end of its trading day."""
    level = 95.0
    tf = st.radio("Chart", ["Daily", "Hourly"], horizontal=True, key="d95_chart")
    st.subheader(f"{tf} at {level:.0f}%")
    how = ("read at the end of every hour with the day's candle so far (as the Daily chart shows it then)"
           if tf == "Daily" else "read at the close of every 1-hour candle (the 1-hour chart, with the sidebar's other settings)")
    st.caption(f"Buy side only: the {tf} chart's Long % at {level:.0f}% or more, {how}. Turned = the hour it first "
               f"reached {level:.0f}%; Price then = that hour's close. A trading day ends at midnight UTC (4 pm Pacific), as the "
               "Daily chart's candles. Pips are before spreads. Refreshed every 2 minutes. "
               "For tracking only: in backtests (Mar 2024 - Dec 2026, after spreads) a turn to 95% lost on average: "
               "1-hour chart about -4 pips a trade held to the day end, 43% in profit; Daily + 2-hour also lost.")
    if st.button(f"Scan {tf} 95% now", key="d95_run", use_container_width=True):
        run_daily95_scan.clear()
    res = run_daily95_scan(tuple(sorted(current_universe)), cfg, level, tf)
    for err in res["errors"]:
        st.caption(err)
    st.caption(f"Last scan: {res['timestamp']}")
    now_df, days = pd.DataFrame(res["now"]), pd.DataFrame(res["days"])

    def first_turns(d: pd.DataFrame) -> pd.DataFrame:
        """One row per symbol and side: its first turn this week, with how many turns it had."""
        if d.empty:
            return d
        d = d.sort_values("t").copy()
        d["Turns"] = d.groupby(["Symbol", "Side"])["t"].transform("size")
        return d.drop_duplicates(["Symbol", "Side"], keep="first")

    if tf == "Daily":   # no duplicates on the Daily view (user, 9 Dec 2026)
        now_df, days = first_turns(now_df), first_turns(days)
    when = lambda t: t.tz_convert(PACIFIC).strftime("%a %d %b, %H:%M")
    ago = lambda t: _ago(t).strip("()")
    pips_txt = lambda v: f"{v:+.1f} pips".replace("-", "−") if pd.notna(v) else ""

    def show(frame: pd.DataFrame, tone: list[str], config: dict) -> None:
        try:
            styled = frame.style.map(_stretch_tone, subset=tone)
        except AttributeError:  # pandas < 2.1
            styled = frame.style.applymap(_stretch_tone, subset=tone)
        st.dataframe(styled, hide_index=True, use_container_width=True, column_config=config)

    sides = (("Buy", "🟢 Buy", "Long %"),)   # Buy only (user, 9 Dec 2026)
    st.markdown(f"#### 🎯 Every turn to {level:.0f}% this week")
    st.caption(f"Only turns after the week's open (symbols already there at the open are left out). "
               f"Kept after they drop below {level:.0f}%, so every one can be judged (a table of only those still at "
               f"{level:.0f}% would show just the winners). Pips now = price now against the price then; "
               f"Pips at drop = at the close of the hour it fell below {level:.0f}%."
               + (" Daily: one row per symbol, its first turn this week." if tf == "Daily" else ""))
    for side, label, pct in sides:
        part = now_df[now_df["Side"] == side].sort_values("t", ascending=False) if not now_df.empty else now_df
        on = int(part["still"].sum()) if len(part) else 0
        unit = "symbols" if tf == "Daily" else "turns"
        st.markdown(f"**{label} — {len(part)} {unit}, {on} still at {level:.0f}%** ({tf} {pct}, newest first)")
        if part.empty:
            st.caption("None this week.")
            continue
        avg = part["Pips"].mean()
        st.caption(f"In profit now: {(part['Pips'] > 0).mean() * 100:.0f}% · average {avg:+.1f} pips · total {part['Pips'].sum():+.0f} pips"
                   " (before spreads)")
        frame = pd.DataFrame({
            "Symbol": part["Symbol"].str.replace("=X", "").to_numpy(),
            "Turned 95%": [when(t) for t in part["t"]],
            "Ago": [ago(t) for t in part["t"]],
            "Price then": [fmt_price(s_, v) for s_, v in zip(part["Symbol"], part["then"])],
            "Status": [f"🟢 Still at {level:.0f}%" if st_ else f"⚪ Dropped {when(d)}" for st_, d in zip(part["still"], part["drop_t"])],
            "Pips at drop": ["" if st_ else pips_txt(v) for st_, v in zip(part["still"], part["drop_pips"])],
            "Price now": [fmt_price(s_, v) for s_, v in zip(part["Symbol"], part["now"])],
            "Pips since": [pips_txt(v) for v in part["Pips"]],
            f"{pct} now": [f"{v:.0f}%" for v in part["Daily %"]]})
        if "Turns" in part:
            frame["Turns this week"] = part["Turns"].to_numpy()
        show(frame, ["Pips at drop", "Pips since"], {
            "Turned 95%": st.column_config.TextColumn("Turned 95% (Pacific)", help=f"The hour the {tf} chart first reached {level:.0f}%."),
            "Price then": st.column_config.TextColumn("Price then", help="That hour's close."),
            "Pips since": st.column_config.TextColumn("Pips now", help="Price now against the price then; positive = in the trade's favour."),
            "Status": st.column_config.TextColumn("Status", help=f"Still at {level:.0f}%, or when (Pacific) it fell below."),
            "Pips at drop": st.column_config.TextColumn("Pips at drop", help=f"At the close of the hour it fell below {level:.0f}%.")})

    st.markdown(f"#### 📅 This week — pips by the end of the trading day")
    st.caption("Each turn to 95% since the week's open (the first one of the day per symbol and side; a dip to 94% and back "
               "the same day is not a new turn), and the pips from the price then to the day's close at midnight UTC "
               "(4 pm Pacific), or to now while the day is still running.")
    if days.empty:
        st.caption("No turns to 95% since the week's open.")
        return
    for side, label, pct in sides:
        part = days[days["Side"] == side].sort_values("t", ascending=False)
        over = part[part["day_over"]]
        st.markdown(f"**{label} — {len(part)} {'symbols' if tf == 'Daily' else 'turns'}**")
        if part.empty:
            st.caption("None this week.")
            continue
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Finished days", len(over))
        c2.metric("In profit at day end", f"{(over['Day pips'] > 0).mean() * 100:.0f}%" if len(over) else "–")
        c3.metric("Avg pips at day end", f"{over['Day pips'].mean():+.1f}" if len(over) else "–")
        c4.metric("Total pips", f"{over['Day pips'].sum():+.0f}" if len(over) else "–")
        frame = pd.DataFrame({
            "Day": part["Turned (UTC day)"].dt.strftime("%a %d %b").to_numpy(),
            "Symbol": part["Symbol"].str.replace("=X", "").to_numpy(),
            "Turned 95%": [when(t) for t in part["t"]],
            "Price then": [fmt_price(s_, v) for s_, v in zip(part["Symbol"], part["then"])],
            "Day end / now": [fmt_price(s_, v) for s_, v in zip(part["Symbol"], part["end"])],
            "Pips": [pips_txt(v) for v in part["Day pips"]],
            "Status": ["✅ Day over" if o else "⏳ Day still running" for o in part["day_over"]]})
        show(frame, ["Pips"], {
            "Day": st.column_config.TextColumn("Day (UTC)", help="The trading day, midnight to midnight UTC."),
            "Turned 95%": st.column_config.TextColumn("Turned 95% (Pacific)"),
            "Day end / now": st.column_config.TextColumn("Day end / now", help="The day's close, or the price now while the day is running."),
            "Pips": st.column_config.TextColumn("Pips", help="Price at the day's end (or now) against the price then; positive = in the trade's favour.")})
        by_day = over.groupby(over["Turned (UTC day)"].dt.strftime("%a %d %b"), sort=False)["Day pips"].agg(["count", "sum", "mean"])
        if len(by_day):
            st.caption("By day: " + " · ".join(f"{d}: {int(r['count'])} turns, {r['sum']:+.0f} pips ({r['mean']:+.1f} each)"
                                             for d, r in by_day.iloc[::-1].iterrows()))


def render_paper() -> None:
    """Paper trades of the S/R turn-back signal (Forex), kept by the server without emails."""
    st.subheader("Paper trades — S/R turn-back (Forex)")
    try:
        with st.spinner("Loading the paper trades from the Stock Wizard server (up to a minute if it was asleep)..."):
            data = fetch_sr_paper()
    except Exception as err:
        st.warning(f"Couldn't load the paper trades from the Stock Wizard server: {err}")
        return
    st.caption(f"Buy when the 2-hour S/R Reversal climbs back above -{data['level']:.2f} after being below it; sell when it "
               f"falls back below +{data['level']:.2f} from above; only while the daily ADX is at least {data['daily_adx']:.0f}. "
               f"Entry at that candle's close, out at the close of the {data['hold_bars']}th 2-hour candle (about 5 trading days). "
               "One open trade per pair. No emails: this is being tested on live data before it may become an alert "
               "(backtest Apr 2024 - Dec 2026: +25 pips a trade, 52% in profit, but uneven over time). "
               "Pips are before spreads (about 1-2.5 pips a trade).")
    items = data.get("items") or []
    if not items:
        st.info("No paper trades yet. Signals are rare (a few a week); the first ones will show here.")
        return
    rows = []
    for t in items:
        sg = 1 if t["side"] == "Bullish" else -1
        px = t["exit"] if t["status"] == "closed" else t["last_price"]
        pips = sg * (px - t["entry"]) / pip_size(t["symbol"]) if px is not None else np.nan
        opened = pd.Timestamp(t["signal_at"]).tz_convert(PACIFIC)
        rows.append({"Symbol": t["symbol"].replace("=X", ""), "Side": "Buy" if sg > 0 else "Sell",
                     "Opened": f"{opened.strftime('%a %d %b %H:%M')} {_ago(opened)}",
                     "Entry": fmt_price(t["symbol"], t["entry"]),
                     "Now / Exit": fmt_price(t["symbol"], px) if px is not None else "",
                     "Pips": round(pips, 1),
                     "Status": "Open" if t["status"] == "open" else
                               "Closed " + pd.Timestamp(t["closed_at"]).tz_convert(PACIFIC).strftime("%a %d %b %H:%M"),
                     "Daily ADX": round(t["daily_adx"] or 0, 1)})
    df = pd.DataFrame(rows)
    closed = df[df["Status"] != "Open"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Closed trades", len(closed))
    c2.metric("In profit", f"{(closed['Pips'] > 0).mean() * 100:.0f}%" if len(closed) else "–")
    c3.metric("Avg pips (closed)", f"{closed['Pips'].mean():+.1f}" if len(closed) else "–")
    c4.metric("Open now", int((df["Status"] == "Open").sum()))
    st.dataframe(df, hide_index=True, use_container_width=True)


def render_trades(market: str) -> None:
    """The trades the email alerts entered, week by week from the market's open:
    open ones with the result so far, closed ones with how they ended."""
    st.subheader("Alert trades")
    weeks = {0: "This week", 1: "Last week", 2: "2 weeks ago", 3: "3 weeks ago", 4: "4 weeks ago"}
    weeks_back = st.radio("Week", list(weeks), format_func=weeks.get, horizontal=True, key=f"trades_week_{market}")
    try:
        with st.spinner("Loading the trades from the Stock Wizard server (up to a minute if it was asleep)..."):
            data = fetch_mtf_trades(market, weeks_back)
    except Exception as err:
        st.warning(f"Couldn't load the trades from the Stock Wizard server: {err}")
        return
    opened = pd.Timestamp(data["week_open"]).tz_convert(PACIFIC)
    trail = data.get("trail_pct")
    st.caption(f"The trades the email alerts told you to enter (the entry price was reached), Daily + {data.get('timeframe')} "
               f"charts, for the week from {opened.strftime('%a %d %b %H:%M %Z')} (the market's open)."
               + (f" Exits: a trailing stop of {trail:.2f}% of the price, the chart's stop, or the charts no longer agreeing; "
                  "no take-profit." if trail else " Exits: the chart's target or stop, or the charts no longer agreeing.")
               + " Results are before spreads and fees. Trades before 4 Dec 2026 followed earlier rules;"
               " from 8 Dec 2026 they are paper only (no emails).")
    items = data.get("items") or []
    if not items:
        st.info("No alert trades this week yet." if weeks_back == 0 else "No alert trades that week.")
        return
    prices = _latest_prices(tuple(sorted({i["symbol"] for i in items})))
    fmt = lambda t: pd.Timestamp(t).tz_convert(PACIFIC).strftime("%a %d %b %H:%M")
    stars = {"Best": "⭐⭐⭐ Best", "Strong": "⭐⭐ Strong"}
    def held(a, b):
        mins = int((pd.Timestamp(b) - pd.Timestamp(a)).total_seconds() // 60)
        return f"{mins // 60} h {mins % 60} min" if mins < 1440 else f"{mins // 1440} d {mins % 1440 // 60} h"
    rows = []
    for i in items:
        s, sg = i["symbol"], (1 if i["side"] == "Bullish" else -1)
        entry = i["limit_price"]
        now = prices.get(s, np.nan)
        out = i["exit"] if i["status"] == "closed" else now
        res = sg * (out - entry) if out is not None and np.isfinite(out) else np.nan
        rows.append({
            "Symbol": s, "Side": "BUY" if sg > 0 else "SELL", "Grade": stars.get(i.get("grade"), i.get("grade") or "—"),
            "status": i["status"],
            "Set": fmt(i["signal_at"]) + " " + _ago(i["signal_at"]),
            "Entered": fmt(i["filled_at"]) + " " + _ago(i["filled_at"]) if i.get("filled_at") else "—",
            "Closed": fmt(i["closed_at"]) + " " + _ago(i["closed_at"]) if i.get("closed_at") else "—",
            "Held": held(i["filled_at"], i.get("closed_at") or pd.Timestamp.now(tz="UTC")) if i.get("filled_at") else "—",
            "Entry": fmt_price(s, entry), "Exit": fmt_price(s, i["exit"]) if i.get("exit") is not None else "—",
            "Price Now": fmt_price(s, now) if np.isfinite(now) else "—",
            "Result": _pips_or_dollars(s, res / pip_size(s)) if np.isfinite(res) else "—",
            "Result %": f"{100 * res / entry:+.2f}%" if np.isfinite(res) else "—",
            "How It Closed": i.get("reason") or "—",
            "Stop": fmt_price(s, i["stop"]), "First Target": fmt_price(s, i["target"]),
            "To Entry": _pips_or_dollars(s, abs(now - entry) / pip_size(s), unit=True).lstrip("+") if np.isfinite(now) else "—",
            "_pct": 100 * res / entry if np.isfinite(res) else np.nan, "_pips": res / pip_size(s) if np.isfinite(res) else np.nan,
        })
    t = pd.DataFrame(rows)
    done, live, wait = t[t.status == "closed"], t[t.status == "open"], t[t.status == "pending"]
    entered = pd.concat([done, live])
    if len(entered):
        unit = "$" if market == "Stocks" else "pips"
        avg = lambda v: _pips_or_dollars("STOCK" if market == "Stocks" else "FX=X", v)
        st.markdown(
            f"**{len(entered)} trades entered** · closed {len(done)}"
            + (f": {int((done._pct > 0).sum())} won ({100 * (done._pct > 0).mean():.0f}%), total {done._pct.sum():+.2f}%, "
               f"average {done._pct.mean():+.3f}% ({avg(done._pips.mean())} a trade)" if len(done) else "")
            + (f" · open {len(live)}: {live._pct.sum():+.2f}% so far" if len(live) else ""))
    def show(frame, cols, title):
        st.markdown(title)
        if frame.empty:
            st.caption("None.")
            return
        tone = [c for c in ("Side", "Result", "Result %") if c in cols]
        try:
            styled = frame[cols].style.map(_stretch_tone, subset=tone)
        except AttributeError:  # pandas < 2.1
            styled = frame[cols].style.applymap(_stretch_tone, subset=tone)
        st.dataframe(styled, hide_index=True, use_container_width=True, column_config={
            "Result": st.column_config.TextColumn("$" if market == "Stocks" else "Pips",
                                                  help="Exit (or the price now, for open trades) against the entry."),
            "Held": st.column_config.TextColumn("Held", help="From the entry to the close (or until now)."),
        })
    show(live, ["Symbol", "Side", "Grade", "Entered", "Entry", "Price Now", "Result", "Result %", "Held", "Stop", "First Target"],
         f"**🟢 Open — {len(live)}** (newest first)")
    show(done, ["Symbol", "Side", "Grade", "Entered", "Closed", "Held", "Entry", "Exit", "Result", "Result %", "How It Closed"],
         f"**🏁 Closed — {len(done)}** (newest first)")
    if weeks_back == 0:
        show(wait, ["Symbol", "Side", "Grade", "Set", "Entry", "Price Now", "To Entry"],
             f"**⏳ Waiting for the entry price — {len(wait)}** (an email goes out if the price reaches it within 8 candles)")


def render_mtf_history(market: str) -> None:
    """Alignments stay listed after they end, to see how they did over time."""
    st.markdown("#### 📜 Every alignment the email server saw, last 7 days")
    try:
        with st.spinner("Loading the history from the Stock Wizard server (up to a minute if it was asleep)..."):
            data = fetch_mtf_history(market)
    except Exception as err:
        st.warning(f"Couldn't load the history from the Stock Wizard server: {err}")
        return
    items = data.get("items") or []
    tf = data.get("timeframe", "intraday")
    st.caption(f"Recorded by the Stock Wizard server (Daily + {tf} charts, the same as the email alerts; Watch counts as "
               "aligned) every 15 minutes while it's awake. Alignments stay here after they end. Times are candle starts, Pacific.")
    if not items:
        st.info("Nothing recorded yet. The server records every alignment from now on.")
        return
    prices = _latest_prices(tuple(sorted({i["symbol"] for i in items})))
    fmt = lambda t: pd.Timestamp(t).tz_convert(PACIFIC).strftime("%a %d %b %H:%M")
    rows = []
    for i in items:
        s, sg = i["symbol"], (1 if i["side"] == "Bullish" else -1)
        unit = lambda diff: _pips_or_dollars(s, sg * diff / pip_size(s))
        now = prices.get(s, safe_float(i.get("last_price")))
        tgt = i.get("target")
        rows.append({
            "Symbol": s,
            "Side": "BUY" if sg > 0 else "SELL",
            "Aligned (Pacific)": ("before recording · first seen " if i.get("before_start") else "")
                                 + fmt(i["aligned_at"]) + " " + _ago(i["aligned_at"]),
            "Aligned Price": fmt_price(s, i["aligned_price"]),
            "Status": "Still aligned" if i["status"] == "aligned" else
                      f"Ended {fmt(i['ended_at'])} {_ago(i['ended_at'])}",
            "Pips at End": unit(i["ended_price"] - i["aligned_price"]) if i.get("ended_price") is not None else "—",
            "Price Now": fmt_price(s, now) if np.isfinite(now) else "—",
            "Pips Now": unit(now - i["aligned_price"]) if np.isfinite(now) else "—",
            "Target Price": fmt_price(s, tgt) if tgt is not None else "—",
            "Target Reached (Pacific)": (f"Yes · {fmt(i['target_at'])} {_ago(i['target_at'])}" if i.get("target_at")
                                         else "Not yet" if tgt is not None else "—"),
            "_pips": sg * (now - i["aligned_price"]) / pip_size(s) if np.isfinite(now) else np.nan,
            "_known": not i.get("before_start"),
            "_hit": bool(i.get("target_at")), "_has_target": tgt is not None,
            "_ended": i["status"] != "aligned",
        })
    table = pd.DataFrame(rows)
    known = table[table["_known"]]
    base = known if len(known) else table
    if len(base):
        hit = base["_hit"].sum(); with_target = base["_has_target"].sum()
        st.markdown(
            f"**{len(base)} alignments** · still aligned {int((~base['_ended']).sum())} · ended {int(base['_ended'].sum())} · "
            f"target reached {int(hit)} of {int(with_target)}"
            + (f" ({100 * hit / with_target:.0f}%)" if with_target else "")
            + f" · in profit now {100 * (base['_pips'] > 0).mean():.0f}% · average now "
            + _pips_or_dollars(market == "Stocks" and "STOCK" or "FX=X", base["_pips"].mean())
            + ("" if len(known) else " (all were already aligned when recording started)")
        )
    shown = table.drop(columns=[c for c in table.columns if c.startswith("_")])

    def _tone(v):
        t = str(v).strip()
        if t == "BUY" or (t.startswith("+") and t not in ("+0.0 pips", "+$0.00")):
            return "color: #16a34a; font-weight: 600"
        if t == "SELL" or t.startswith(("−", "-")):
            return "color: #dc2626; font-weight: 600"
        return ""
    cols = ["Side", "Pips at End", "Pips Now"]
    try:
        styled = shown.style.map(_tone, subset=cols)
    except AttributeError:  # pandas < 2.1
        styled = shown.style.applymap(_tone, subset=cols)
    st.dataframe(styled, hide_index=True, use_container_width=True, column_config={
        "Status": st.column_config.TextColumn("Status", help="Still aligned, or when the charts stopped pointing the same way."),
        "Pips at End": st.column_config.TextColumn("$ at End" if market == "Stocks" else "Pips at End",
                                                   help="Price when the alignment ended against the aligned price."),
        "Pips Now": st.column_config.TextColumn("$ Now" if market == "Stocks" else "Pips Now",
                                                help="Price now against the aligned price, positive = in the trade's favour."),
        "Target Reached (Pacific)": st.column_config.TextColumn(
            "Target Reached (Pacific)", help="First candle since it aligned that touched the target noted then."),
    })


HOURLY_LABEL = {"BUY / Long favored": "Long favored", "SELL / Short favored": "Short favored",
                "BUY Watch": "Buy Watch", "SELL Watch": "Sell Watch"}


def scan_hourly_only(symbol: str, settings: dict, timeframe: str = "Hourly") -> dict | None:
    """One chart alone (Hourly or Daily): its read now, since when it has read that
    (Favored and Watch kept apart), the price then and now, and the chart's target."""
    hourly_cfg = _chart_timeframe_config(settings, timeframe)
    daily = timeframe == "Daily"
    data = fetch_market_ohlc(symbol, hourly_cfg["period"], hourly_cfg["interval"])
    if data.empty or len(data) < max(60, hourly_cfg["trend_lookback"] // 2):
        return None
    df = prepare_indicators(data, hourly_cfg, symbol)
    _, slope, _ = regression_line(df["Close"], hourly_cfg["trend_lookback"])
    trade = classify_trade(symbol, df, slope, hourly_cfg)
    read = probability_trade_read(trade)["Read"]
    now = safe_float(df["Close"].iloc[-1])
    row = {"Symbol": symbol, "Read": HOURLY_LABEL.get(read, "WAIT"), "Side": "—", "Since (Pacific)": "—",
           "Price Then": "—", "Price Now": fmt_price(symbol, now), "Pips": "—", "Target Price": "—",
           "Target Pips": "—", "Reached At (Pacific)": "—", "_since": pd.NaT, "_reached": pd.NaT}
    side = _read_side(read)
    if side is None:
        return row
    per_day = {"5m": 288, "15m": 96, "30m": 48, "60m": 24, "1h": 24, "2h": 12}.get(str(hourly_cfg.get("interval")), 96)
    run = _side_run_start(symbol, hourly_cfg, side, 60 if daily else 2 * per_day)   # Daily: up to 60 days back
    if run is None:
        return row
    _, _, capped, reads = run
    same = []
    for t, r in reads:          # newest first: the stretch with exactly this read
        if r != read:
            break
        same.append(t)
    since = same[-1] if same else df.index[-1]
    capped = capped and len(same) == len(reads)
    then = safe_float(data["Close"].loc[since]) if since in data.index else now
    sg = 1 if side == "buy" else -1
    if daily:   # daily candles are dated by their day
        day = lambda t: (pd.Timestamp(t).tz_convert("UTC") if pd.Timestamp(t).tzinfo else pd.Timestamp(t)).tz_localize(None).normalize()
        fmt = lambda t: day(t).strftime("%a %d %b")
        ago = lambda t: (lambda d: "(today)" if d == 0 else "(1 day ago)" if d == 1 else f"({d} days ago)")(
            max(0, (pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - day(t)).days))
    else:
        fmt = lambda t: pd.Timestamp(t).tz_convert(PACIFIC).strftime("%a %d %b %H:%M")
        ago = _ago
    row.update({
        "Side": "BUY" if sg > 0 else "SELL",
        "Since (Pacific)": ("before " if capped else "") + fmt(since) + " " + ago(since),
        "Price Then": fmt_price(symbol, then),
        "Pips": "just turned" if pd.Timestamp(since) == df.index[-1] else _pips_or_dollars(symbol, sg * (now - then) / pip_size(symbol)),
        "_since": pd.Timestamp(since).tz_localize(None),
    })
    tg = _trade_level_numbers(trade.get("Target 1", ""))
    if tg and sg * (tg[0] - then) > pip_size(symbol) / 2:
        after = data.loc[data.index > since]
        hit = after["High"] >= tg[0] if sg > 0 else after["Low"] <= tg[0]
        row.update({"Target Price": fmt_price(symbol, tg[0]),
                    "Target Pips": _pips_or_dollars(symbol, sg * (tg[0] - then) / pip_size(symbol))})
        if hit.any():
            at = after.index[int(hit.to_numpy().argmax())]
            row.update({"Reached At (Pacific)": fmt(at) + " " + ago(at), "_reached": pd.Timestamp(at).tz_localize(None)})
    return row


# ─── The week's history: every stretch of a read, rebuilt from the charts ─────
# Each finished candle's read is worked out once (as the chart looked then) and
# kept for all visitors of the app; only the candle still forming is re-read.
FLICKER = pd.Timedelta(hours=1)   # a break shorter than this doesn't end a stretch (intraday charts)
CATEGORY_OF = {"BUY / Long favored": "Buy Favored", "SELL / Short favored": "Sell Favored",
               "BUY Watch": "Buy Watch", "SELL Watch": "Sell Watch"}


def week_open(symbol: str, daily: bool = False) -> pd.Timestamp:
    """When this trading week began (UTC): Forex Sunday 22:00, stocks Monday's US
    open; for daily candles, Monday's date. On the weekend it is the week just ended."""
    now = pd.Timestamp.now(tz="UTC")
    if "=X" in str(symbol).upper():
        start = (now - pd.Timedelta(days=(now.weekday() + 1) % 7)).normalize() + pd.Timedelta(hours=22)
        if start > now:
            start -= pd.Timedelta(days=7)
    else:
        ny = now.tz_convert("America/New_York")
        start = (ny - pd.Timedelta(days=ny.weekday())).normalize() + pd.Timedelta(hours=9, minutes=30)
        if start > ny:
            start -= pd.Timedelta(days=7)
        start = start.tz_convert("UTC")
    if daily:   # Monday's candle (Forex's Sunday evening belongs to Monday)
        start = (start + pd.Timedelta(hours=3)).normalize()
    return start


@st.cache_resource
def _read_store() -> dict:
    return {}


def chart_read_history(symbol: str, time_cfg: dict, since: pd.Timestamp) -> pd.DataFrame | None:
    """The chart's read at every candle from `since` (as far as the chart's data
    reaches): read, target, close, high, low; indexed by candle."""
    data = fetch_market_ohlc(symbol, time_cfg["period"], time_cfg["interval"])
    min_bars = max(60, int(time_cfg["trend_lookback"]) // 2)
    if data.empty or len(data) <= min_bars:
        return None
    df = prepare_indicators(data, time_cfg, symbol)
    settings_key = repr(sorted((k, repr(v)) for k, v in time_cfg.items()
                               if k not in ("period", "daily_period", "right_padding")))
    store = _read_store().setdefault((symbol, settings_key), {})
    start = since
    first = max(min_bars, int((df.index < start).sum()))
    rows = []
    for n in range(first + 1, len(df) + 1):
        t, last = df.index[n - 1], n == len(df)
        got = None if last else store.get(t)
        if got is None:
            sub = df.iloc[:n]
            _, slope, _ = regression_line(sub["Close"], time_cfg["trend_lookback"])
            trade = classify_trade(symbol, sub, slope, time_cfg)
            tg = _trade_level_numbers(trade.get("Target 1", ""))
            got = (probability_trade_read(trade)["Read"], float(tg[0]) if tg else np.nan)
            if not last:
                store[t] = got
        rows.append((t, *got))
    if len(store) > 3000:   # keep the shared store small
        for t in [t for t in store if t < start]:
            del store[t]
    h = pd.DataFrame(rows, columns=["t", "read", "target"]).set_index("t")
    return h.join(df[["Open", "Close", "High", "Low"]])


def _smooth(state: pd.Series, gap: pd.Timedelta) -> pd.Series:
    """Fills a break shorter than `gap` between two stretches of the same state."""
    vals, times = list(state.to_numpy()), state.index
    runs, i = [], 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        runs.append([vals[i], i, j])
        i = j + 1
    for k in range(1, len(runs) - 1):
        prev, mid, nxt = runs[k - 1], runs[k], runs[k + 1]
        if prev[0] is not None and prev[0] == nxt[0] and times[nxt[1]] - times[mid[1]] < gap:
            for x in range(mid[1], mid[2] + 1):
                vals[x] = prev[0]
            mid[0] = prev[0]
    return pd.Series(vals, index=times, dtype=object)


def _stretches(h: pd.DataFrame, state: pd.Series, symbol: str, side_of, gap: pd.Timedelta = FLICKER) -> list[dict]:
    """Each stretch of the same state (breaks shorter than `gap` don't count):
    start, end (or still on), the price then, at the end and now, the target noted
    at the start and when it was first touched (from the next candle on)."""
    state = _smooth(state, gap) if gap > pd.Timedelta(0) else state
    out, vals, times = [], state.to_numpy(), state.index
    now_price = safe_float(h["Close"].iloc[-1])
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        if vals[i] is not None:
            sg = side_of(vals[i])
            # The price it is measured from: the close of the candle where it began; the open
            # of that candle while it is still forming (its close is just the price now); and
            # for one already on when the week opened, the price at the open.
            then = safe_float(h["Open"].iloc[i] if i == 0 or i == len(vals) - 1 else h["Close"].iloc[i])
            ended = j + 1 < len(vals)
            tgt = safe_float(h["target"].iloc[i])
            if not (np.isfinite(tgt) and sg * (tgt - then) > pip_size(symbol) / 2):
                tgt = np.nan
            reached = pd.NaT
            if np.isfinite(tgt):
                after = h.iloc[i + 1:]
                hit = after["High"] >= tgt if sg > 0 else after["Low"] <= tgt
                if hit.any():
                    reached = after.index[int(hit.to_numpy().argmax())]
            out.append({"Symbol": symbol, "state": vals[i], "sg": sg, "start": times[i], "before": i == 0,
                        "end": times[j + 1] if ended else pd.NaT,
                        "then": then, "at_end": safe_float(h["Close"].iloc[j + 1]) if ended else np.nan,
                        "now": now_price, "target": tgt, "reached": reached})
        i = j + 1
    return out


def single_chart_stretches(symbol: str, settings: dict, timeframe: str) -> list[dict]:
    """The week's stretches of each read (Long / Short favored, Buy / Sell Watch) on one chart."""
    h = chart_read_history(symbol, _chart_timeframe_config(settings, timeframe), week_open(symbol, timeframe == "Daily"))
    if h is None or h.empty:
        return []
    state = pd.Series([HOURLY_LABEL.get(r) for r in h["read"]], index=h.index, dtype=object)
    return _stretches(h, state, symbol, lambda v: 1 if v in ("Long favored", "Buy Watch") else -1,
                      gap=pd.Timedelta(0) if timeframe == "Daily" else FLICKER)


def alignment_stretches(symbol: str, settings: dict) -> list[dict]:
    """The week's Daily + Hourly alignments (both pointing the same way, Watch counts).
    Each intraday candle is paired with the Daily read of its day (UTC)."""
    h = chart_read_history(symbol, _chart_timeframe_config(settings, "Hourly"), week_open(symbol))
    d = chart_read_history(symbol, _chart_timeframe_config(settings, "Daily"), week_open(symbol, True) - pd.Timedelta(days=10))
    if h is None or d is None or h.empty or d.empty:
        return []
    utc_day = lambda idx: pd.DatetimeIndex(idx).tz_convert("UTC").tz_localize(None).normalize()
    daily = pd.Series(d["read"].to_numpy(), index=utc_day(d.index))
    daily = daily[~daily.index.duplicated(keep="last")].sort_index()
    pos = np.searchsorted(daily.index.values, utc_day(h.index).values, side="right") - 1
    d_read = [daily.iloc[k] if k >= 0 else "WAIT" for k in pos]
    groups = [classify_multitimeframe_alignment(CATEGORY_OF.get(dr, "WAIT"), CATEGORY_OF.get(hr, "WAIT"))[1]
              for dr, hr in zip(d_read, h["read"])]
    state = pd.Series([g if g in ("Bullish", "Bearish") else None for g in groups], index=h.index, dtype=object)
    return _stretches(h, state, symbol, lambda v: 1 if v == "Bullish" else -1)


def _stretch_tone(v):
    t = str(v).strip()
    if t == "BUY" or (t.startswith("+") and t not in ("+0.0 pips", "+$0.00")):
        return "color: #16a34a; font-weight: 600"
    if t == "SELL" or t.startswith(("−", "-")):
        return "color: #dc2626; font-weight: 600"
    return ""


def render_stretch_tables(week: pd.DataFrame, word: str, daily: bool, stocks: bool, show_read: bool = False,
                          title: str | None = None, full_week: bool = False) -> None:
    """Two tables for one group: the stretches on now (newest first), then every
    stretch of the week with how it did, newest first, so new ones join the top."""
    if daily:   # daily candles are dated by their UTC day
        day = lambda t: (pd.Timestamp(t).tz_convert("UTC") if pd.Timestamp(t).tzinfo else pd.Timestamp(t)).tz_localize(None).normalize()
        when = lambda t: day(t).strftime("%a %d %b") + " " + (lambda d: "(today)" if d == 0 else "(1 day ago)" if d == 1 else f"({d} days ago)")(
            max(0, (pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - day(t)).days))
    else:
        when = lambda t: pd.Timestamp(t).tz_convert(PACIFIC).strftime("%a %d %b %H:%M") + " " + _ago(t)
    money = "$" if stocks else "Pips"
    if week.empty:
        st.info("Nothing this week yet.")
        return
    rows = []
    for e in week.sort_values("start", ascending=False).to_dict("records"):
        s, sg = e["Symbol"], e["sg"]
        unit = lambda a, b: _pips_or_dollars(s, sg * (a - b) / pip_size(s)) if np.isfinite(a) and np.isfinite(b) else "—"
        on = pd.isna(e["end"])
        rows.append({
            "Symbol": s, "Side": "BUY" if sg > 0 else "SELL", "Read": e["state"],
            "Since": when(e["start"]),
            "Status": "on now" if on else "ended " + when(e["end"]),
            "Price Then": fmt_price(s, e["then"]),
            "Ended": "still on" if on else when(e["end"]),
            "At End": "—" if on else unit(e["at_end"], e["then"]),
            "Price Now": fmt_price(s, e["now"]),
            "Now": unit(e["now"], e["then"]),
            "Target Price": fmt_price(s, e["target"]) if np.isfinite(e["target"]) else "—",
            "Target": unit(e["target"], e["then"]) if np.isfinite(e["target"]) else "—",
            "Target Reached": ("—" if not np.isfinite(e["target"]) else "Not yet" if pd.isna(e["reached"]) else when(e["reached"])),
            "_on": on, "_old": bool(e["before"]), "_now": sg * (e["now"] - e["then"]) / pip_size(s),
            "_end": sg * (e["at_end"] - e["then"]) / pip_size(s) if not on else np.nan,
            "_hit": pd.notna(e["reached"]), "_tgt": bool(np.isfinite(e["target"])),
        })
    t = pd.DataFrame(rows)
    since_label = f"{word} (Pacific)" if not daily else word
    config = {
        "Since": st.column_config.TextColumn(since_label, help=f"When it began ({'candle start' if not daily else 'the day'}); "
                                                         "'already on at the week's open' = it began before this week; the time is the first candle checked."),
        "Price Then": st.column_config.TextColumn("Price Then", help="The close of the candle where it began."),
        "Ended": st.column_config.TextColumn("Ended", help="When it stopped (a break under an hour doesn't count), or 'still on'."),
        "At End": st.column_config.TextColumn(f"{money} at End", help="The price when it ended against the price then."),
        "Now": st.column_config.TextColumn(money if True else money, help="Price now against the price then, positive = in the trade's favour."),
        "Target": st.column_config.TextColumn(f"Target {money}", help="The chart's target when it began, against the price then."),
        "Target Reached": st.column_config.TextColumn("Target Reached", help="The first candle after it began that touched that target."),
    }

    def show(frame, cols):
        tone = [c for c in ("Side", "At End", "Now", "Target") if c in cols]
        try:
            styled = frame[cols].style.map(_stretch_tone, subset=tone)
        except AttributeError:  # pandas < 2.1
            styled = frame[cols].style.applymap(_stretch_tone, subset=tone)
        st.dataframe(styled, hide_index=True, use_container_width=True, column_config=config)

    read = ["Read"] if show_read else []
    if full_week:   # every one that began this week, on now or ended
        old = int(t["_old"].sum())
        t = t[~t["_old"]]
        on_now = int(t["_on"].sum())
        st.markdown(f"**📅 {title or word} this week — {len(t)}** (began after the week's open; {on_now} on now; newest first)")
        st.caption((f"{old} already on when the week opened are left out. " if old else "")
                   + "Measured from the price when it began (the open of the day while that day's candle is still "
                   "forming). How the alert trades did: see the Trades tab.")
        if t.empty:
            st.caption("None began this week yet.")
            return
        show(t, ["Symbol", "Side"] + read + ["Since", "Price Then", "Status", "Price Now", "Now",
                                             "Target Price", "Target", "Target Reached"])
        return
    # Only what began after this week's open: those are the actionable ones.
    now_rows, old = t[t["_on"] & ~t["_old"]], int((t["_on"] & t["_old"]).sum())
    st.markdown(f"**🆕 {title or word} now — {len(now_rows)}** (began after the week's open; newest first)")
    if old:
        st.caption(f"{old} more were already on when the week opened and are left out (their start is last week).")
    if now_rows.empty:
        st.caption("None since the week opened.")
    else:
        show(now_rows, ["Symbol", "Side"] + read + ["Since", "Price Then", "Price Now", "Now", "Target Price", "Target", "Target Reached"])
    st.caption("How the alert trades did, week by week: see the Trades tab.")


def scan_multitimeframe_alignment(symbol: str, settings: dict) -> dict | None:
    """Use one independent chart-probability scan per timeframe for each symbol."""
    daily_cfg = _chart_timeframe_config(settings, "Daily")
    hourly_cfg = _chart_timeframe_config(settings, "Hourly")
    daily_row = scan_probability_favorites(symbol, daily_cfg)
    hourly_row = scan_probability_favorites(symbol, hourly_cfg)

    # scan_probability_favorites deliberately omits WAIT; None can also mean
    # unavailable/insufficient data. Check this separately to prevent falsely
    # identifying missing market data as WAIT.
    def read_full(time_cfg, row):
        if row is not None:
            return row
        data = fetch_market_ohlc(symbol, time_cfg["period"], time_cfg["interval"])
        if data.empty or len(data) < max(60, time_cfg["trend_lookback"] // 2):
            return None
        data = prepare_indicators(data, time_cfg, symbol)
        _, slope, _ = regression_line(data["Close"], time_cfg["trend_lookback"])
        trade = classify_trade(symbol, data, slope, time_cfg)
        read = probability_trade_read(trade)
        return {
            "Category": "WAIT",
            "Long %": round(read["Long Probability"], 1),
            "Short %": round(read["Short Probability"], 1),
            "Edge %": round(read["Probability Edge"], 1),
            "Price Trend": trade_trend_alignment(trade)["Trend Direction"],
            "Last Price": fmt_price(symbol, trade.get("Last Close")),
            "Signal State": trade.get("State", "WAIT"),
            "Last Bar (Pacific)": str(trade.get("Last Bar Timestamp", "n/a")),
        }

    daily_row = read_full(daily_cfg, daily_row)
    hourly_row = read_full(hourly_cfg, hourly_row)
    if daily_row is None or hourly_row is None:
        return None

    label, group = classify_multitimeframe_alignment(
        daily_row["Category"], hourly_row["Category"]
    )

    # When the two charts began agreeing, and the move since then.
    since_fields = {"Aligned Since (Pacific)": "—", "_Aligned At": pd.NaT, "Aligned Price": "—", "Target From Aligned": "—", "Target Reached (Pacific)": "—",
                    "Reached At (Pacific)": "—", "_Reached At": pd.NaT, "Both Favored (Pacific)": "—", "Move Since Aligned": "—",
                    "Move Since Both Favored": "—"}
    if group in ("Bullish", "Bearish"):
        try:
            started = alignment_start(symbol, daily_cfg, hourly_cfg, "buy" if group == "Bullish" else "sell")
        except Exception:
            started = None
        if started is not None:
            when, start_price, capped, favored, just = started
            fmt = lambda t: pd.Timestamp(t).tz_convert(PACIFIC).strftime("%a %d %b %H:%M")
            since_fields["Aligned Since (Pacific)"] = ("before " if capped else "") + fmt(when) + " " + _ago(when)
            since_fields["Aligned Price"] = fmt_price(symbol, start_price)
            since_fields["_Aligned At"] = pd.Timestamp(when).tz_convert("UTC")
            tg = _trade_level_numbers(hourly_row.get("Target", ""))
            if tg and np.isfinite(start_price):
                since_fields["Target From Aligned"] = _pips_or_dollars(
                    symbol, (tg[0] - start_price) * (1 if group == "Bullish" else -1) / pip_size(symbol))
                # First candle since the alignment that touched today's target.
                bars = fetch_market_ohlc(symbol, hourly_cfg["period"], hourly_cfg["interval"])
                if not bars.empty:
                    since = bars.loc[bars.index > pd.Timestamp(when).tz_convert(bars.index.tz)]   # from the next candle
                    hit = since["High"] >= tg[0] if group == "Bullish" else since["Low"] <= tg[0]
                    since_fields["Target Reached (Pacific)"] = (
                        "Yes · " + fmt(since.index[int(hit.to_numpy().argmax())]) if hit.any() else "Not yet")
                    if hit.any():
                        reached_at = since.index[int(hit.to_numpy().argmax())]
                        since_fields["Reached At (Pacific)"] = fmt(reached_at) + " " + _ago(reached_at)
                        since_fields["_Reached At"] = pd.Timestamp(reached_at).tz_convert("UTC")
            if favored is None:
                since_fields["Both Favored (Pacific)"] = "not yet"
            else:
                # The move from the close of the candle where both turned Favored
                # (for "last ...", the start of that last stretch).
                hourly = fetch_market_ohlc(symbol, hourly_cfg["period"], hourly_cfg["interval"])
                at = hourly.loc[hourly.index >= pd.Timestamp(favored[1]).tz_convert(hourly.index.tz)] if not hourly.empty else hourly
                lp = _trade_level_numbers(hourly_row.get("Last Price", ""))
                if len(at) and lp:
                    fav_move = (lp[0] - safe_float(at["Close"].iloc[0])) * (1 if group == "Bullish" else -1) / pip_size(symbol)
                    since_fields["Move Since Both Favored"] = "just turned" if len(at) <= 1 else _pips_or_dollars(symbol, fav_move)
            if favored is not None and favored[0] == "since":
                since_fields["Both Favored (Pacific)"] = "since " + fmt(favored[1])
            elif favored is not None:
                start, end = pd.Timestamp(favored[1]).tz_convert(PACIFIC), pd.Timestamp(favored[2]).tz_convert(PACIFIC)
                since_fields["Both Favored (Pacific)"] = "last " + fmt(start) + (
                    "" if end == start else "–" + (end.strftime("%H:%M") if end.date() == start.date() else fmt(end)))
            last_price = safe_float(_trade_level_numbers(hourly_row.get("Last Price", ""))[0]) if _trade_level_numbers(hourly_row.get("Last Price", "")) else np.nan
            if np.isfinite(start_price) and np.isfinite(last_price):
                move = (last_price - start_price) * (1 if group == "Bullish" else -1) / pip_size(symbol)
                since_fields["Move Since Aligned"] = "just aligned" if just else _pips_or_dollars(symbol, move)

    # Use the existing Hourly chart trade plan as an indicative execution plan.
    # No new target prices or stops are invented by this scanner.
    plan_fields = {
        "Side": "—",
        "Suggested Entry": "—",
        "Entry Zone": "—",
        "Target Price": "—",
        "Target Pips": np.nan,
        "Target Pips Range": "—",
        "Stop Price": "—",
        "Risk Pips": np.nan,
        "Risk:Reward": "—",
        "Plan Status": "Not aligned",
        "Vs Entry": "—",
        "Grade": "—",
        "Best Entry (30 EMA)": "—",
        "Vs Best Entry": "—",
    }
    if group in ("Bullish", "Bearish"):
        direction = "Long" if group == "Bullish" else "Short"
        trade_plan = {
            "Entry Zone": hourly_row.get("Entry Zone", ""),
            "Target 1": hourly_row.get("Target", ""),
            "Stop / Invalidation": hourly_row.get("Stop", ""),
            "Plan Direction": direction,
            "Trade Action": "BUY" if direction == "Long" else "SELL",
        }
        levels = trade_pip_distances(symbol, trade_plan)
        if levels is not None:
            reward, risk = levels["reward"], levels["risk"]
            valid = (
                np.isfinite(reward) and reward > 0
                and np.isfinite(risk) and risk > 0
            )
            developing = (
                "Watch" in daily_row["Category"]
                or "Watch" in hourly_row["Category"]
                or daily_row.get("Plan") == "Watch only"
                or hourly_row.get("Plan") == "Watch only"
            )
            plan_fields.update({
                "Side": "BUY" if direction == "Long" else "SELL",
                "Grade": alert_grade(symbol, group, daily_row, hourly_row),
                "Best Entry (30 EMA)": fmt_price(symbol, hourly_row.get("EMA30")),
                "Vs Best Entry": _vs_entry(symbol, hourly_row.get("Last Price", ""), safe_float(hourly_row.get("EMA30"))),
                "Suggested Entry": fmt_price(symbol, levels["midpoint"]),
                "Vs Entry": _vs_entry(symbol, hourly_row.get("Last Price", ""), levels["midpoint"]),
                "Entry Zone": hourly_row.get("Entry Zone", "—"),
                "Target Price": hourly_row.get("Target", "—"),
                "Target Pips": _pips_or_dollars_value(symbol, reward) if valid else np.nan,
                "Target Pips Range": (
                    f"{_pips_or_dollars(symbol, levels['reward_range'][0], unit=False)} to "
                    f"{_pips_or_dollars(symbol, levels['reward_range'][1], unit=False)}"
                    if valid and len(levels["reward_range"]) == 2 else "—"
                ),
                "Stop Price": hourly_row.get("Stop", "—"),
                "Risk Pips": _pips_or_dollars_value(symbol, risk) if valid else np.nan,
                "Risk:Reward": f"1 : {levels['rr']:.2f}"
                    if valid and np.isfinite(levels["rr"]) else "—",
                "Plan Status": (
                    "Watch only — confirmation needed" if developing else
                    "Aligned setup — confirm entry"
                ) if valid else "Invalid target/stop geometry — review chart",
            })
        else:
            plan_fields["Plan Status"] = "Trade levels unavailable — review chart"
    return {
        **plan_fields,
        "Symbol": symbol,
        "Alignment": label,
        "Group": group,
        "Daily": daily_row["Category"],
        "Hourly": hourly_row["Category"],
        "Daily Trend": daily_row.get("Price Trend", "n/a"),
        "Hourly Trend": hourly_row.get("Price Trend", "n/a"),
        "Daily Long %": daily_row.get("Long %", np.nan),
        "Daily Short %": daily_row.get("Short %", np.nan),
        "Hourly Long %": hourly_row.get("Long %", np.nan),
        "Hourly Short %": hourly_row.get("Short %", np.nan),
        "Daily Edge %": daily_row.get("Edge %", np.nan),
        "Hourly Edge %": hourly_row.get("Edge %", np.nan),
        "Daily State": daily_row.get("Signal State", "WAIT"),
        "Hourly State": hourly_row.get("Signal State", "WAIT"),
        "Daily Last Bar": daily_row.get("Last Bar (Pacific)", "n/a"),
        "Hourly Last Bar": hourly_row.get("Last Bar (Pacific)", "n/a"),
        "Daily Price": daily_row.get("Last Price", "n/a"),
        "Hourly Price": hourly_row.get("Last Price", "n/a"),
        "Price Now": hourly_row.get("Last Price", "n/a"),
        **since_fields,
    }


@st.cache_data(ttl=MTF_REFRESH_SECONDS - 10, max_entries=6, show_spinner="Comparing Daily and Hourly for each symbol…")
def run_mtf_scan(symbols: tuple, settings: dict, signature: str) -> dict:
    """The alignment scan, done once every 2 minutes for all visitors with the same settings."""
    rows, errors, insufficient, stretches = [], [], [], []
    for mtf_symbol in symbols:
        try:
            stretches.extend(alignment_stretches(mtf_symbol, settings))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{mtf_symbol} (week): {exc}")
        try:
            result = scan_multitimeframe_alignment(mtf_symbol, settings)
            if result is None:
                insufficient.append(mtf_symbol)
            else:
                rows.append(result)
        except Exception as exc:
            errors.append(f"{mtf_symbol}: {exc}")
    gc.collect()
    return {"signature": signature, "rows": rows, "errors": errors, "insufficient": insufficient,
            "stretches": stretches, "at": time.time(),
            "timestamp": pd.Timestamp.now(tz=PACIFIC).strftime("%Y-%m-%d %H:%M:%S %Z")}


@st.cache_data(ttl=MTF_REFRESH_SECONDS - 10, max_entries=4, show_spinner="Reading each symbol's chart…")
def run_single_chart_scan(universe: tuple, settings: dict, timeframe: str, signature: str) -> dict:
    """One chart's scan (the Daily tab), done once every 2 minutes for all visitors."""
    h_rows, h_stretches, errors = [], [], []
    for sym in universe:
        try:
            r = scan_hourly_only(sym, settings, timeframe)
            if r is not None:
                h_rows.append(r)
            h_stretches.extend(single_chart_stretches(sym, settings, timeframe))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{sym}: {exc}")
    gc.collect()
    return {"signature": signature, "rows": h_rows, "stretches": h_stretches, "errors": errors, "at": time.time(),
            "timestamp": pd.Timestamp.now(tz=PACIFIC).strftime("%Y-%m-%d %H:%M:%S %Z")}


with tab_alignment:
    st.subheader(f"{asset_class} — Daily / Hourly Signal Alignment")
    st.caption(
        "Compares the same Buy Favored, Sell Favored, Buy Watch and Sell Watch "
        "classifications used by the Trading Chart. Daily provides the directional "
        "bias; Hourly provides suggested entry/target/stop levels for aligned symbols. "
        "Watch signals are NOT confirmed entries. Scores are not calibrated probabilities."
    )
    with st.expander("📧 Email alerts — paused", expanded=False):
        st.warning("Trade emails are paused (8 Dec 2026). A corrected backtest, which judges each fill only on "
                   "what was known at the time, showed these alignment trades lose slightly on average. The "
                   "server still follows them on paper (Trades tab), and the Paper trades tab follows a new "
                   "signal before it may become an email.")
        st.write(
            "How the paused alerts worked: when a symbol newly turns Buy Favored (or Sell Favored) on both the Daily and the "
            "intraday chart (2-hour candles for Forex, 1-hour for Stocks), the Stock Wizard server "
            "watches for the price to come back to the best entry, that chart's 30 EMA, within the "
            "next 8 candles. You get an email as soon as they align, with the best entry for a limit order "
            "and the time to cancel it if it isn't filled, then one when the entry price is reached, "
            "then one when to close: on Forex a trailing stop of 0.10% of the price or the charts no "
            "longer agreeing (no take-profit, so winners can run past the target); stocks also close "
            "at the target. Forex alerts go out only for ⭐⭐ Strong and ⭐⭐⭐ Best setups, never for "
            "HKDJPY or USDHKD, and warn when several open trades bet on the same currency. "
            "Forex is checked every 15 minutes on weekdays, Stocks while the US market is open. "
            "To see the same charts here, set Hourly chart period to 90d and Hourly bar interval "
            "to 2h for Forex (30d and 60m for Stocks)."
        )
        if st.button("Check email alignments now", key="mtf_email_check_now"):
            try:
                import requests
                with st.spinner("Asking the Stock Wizard server to check (up to a minute if it was asleep)..."):
                    r = requests.post("https://stock-wizard.onrender.com/api/mtf/check", timeout=150)
                    r.raise_for_status()
                    res = r.json()
                if not res.get("enabled"):
                    st.warning(res.get("message", "Email alerts are off."))
                else:
                    st.success(res.get("message", "Checked."))
                    for m, v in (res.get("last") or {}).items():
                        if v.get("error"):
                            st.error(f"{m}: {v['error']}")
                            continue
                        sent = ", ".join(v.get("items") or []) or "none"
                        watching = ", ".join(v.get("watching") or [])
                        status = {"sent": "email sent", "nothing new": "nothing to email",
                                  "nothing to email": "nothing to email",
                                  "daily email limit": "daily email limit reached"}.get(v.get("status"), v.get("status", ""))
                        st.caption(f"{m}: {v.get('aligned', 0)} of {v.get('symbols', 0)} aligned now · "
                                   f"waiting for the entry: {v.get('pending', 0)} · in a trade: {v.get('open', 0)} · {status} · "
                                   f"emailed: {sent}" + (f" · new to watch: {watching}" if watching else "")
                                   + f" (checked {str(v.get('at', ''))[:16].replace('T', ' ')} UTC)")
            except Exception as alert_error:
                st.error(f"Couldn't reach the Stock Wizard server: {alert_error}")

    mtf_symbols = st.multiselect(
        "Symbols to compare", options=sorted(current_universe),
        default=sorted(current_universe),
        key=f"mtf_symbols_{asset_class}",
    )
    mtf_cfg_sig = repr((
        asset_class, tuple(sorted(mtf_symbols)),
        tuple(sorted((k, repr(v)) for k, v in cfg.items())),
    ))
    mtf_key = f"mtf_alignment_results_{asset_class}"

    if st.button(
        "Scan Daily + Hourly Alignment now",
        type="primary", use_container_width=True,
        key=f"mtf_run_{asset_class}",
    ):
        run_mtf_scan.clear()
    st.session_state[mtf_key] = run_mtf_scan(tuple(sorted(mtf_symbols)), cfg, mtf_cfg_sig)

    mtf_saved = st.session_state.get(mtf_key)
    if mtf_saved is None:
        st.info("Select symbols and click Scan to compare their Daily and Hourly signals.")
    elif mtf_saved["signature"] != mtf_cfg_sig:
        st.warning("Symbols or settings changed. Scan again to refresh the comparison.")
    else:
        mtf_df = pd.DataFrame(mtf_saved["rows"])
        groups = (
            ("Bullish", "🟢 Bullish aligned"),
            ("Bearish", "🔴 Bearish aligned"),
            ("Conflicting", "🟠 Conflicting"),
            ("Unconfirmed", "⚪ Not aligned / WAIT"),
        )
        st.caption(
            f"Last scan: {mtf_saved['timestamp']} · "
            f"{len(mtf_df)} comparable symbols · "
            f"{len(mtf_saved['insufficient'])} lacking sufficient data · "
            f"{len(mtf_saved['errors'])} errors"
        )
        metrics = st.columns(4)
        for col, (group, label) in zip(metrics, groups):
            count = int(mtf_df["Group"].eq(group).sum()) if not mtf_df.empty else 0
            col.metric(label, count)

        if mtf_df.empty:
            st.info("No symbols had sufficient Daily and Hourly data.")
        else:
            # Sort aligned candidates by the weaker of the two probability edges.
            mtf_df["_Joint Edge"] = mtf_df[["Daily Edge %", "Hourly Edge %"]].min(axis=1)
            # Compact nested category tabs: only one result table is visible at a time.
            st.caption(
                "Aligned entry = midpoint of the Hourly entry zone. Target/risk pips "
                "are calculated from that midpoint. Watch signals require confirmation; "
                "all trade levels are estimates."
            )
            # Decision order: what and when, entry vs. now, then the plan;
            # the chart reads last. Alignment label, target range and the
            # Aligned Since columns (Watch counts; not the email timing) stay in
            # "All signal details" and the CSV.
            aligned_columns = [
                "Symbol", "Side", "Grade", "Both Favored (Pacific)",
                "Best Entry (30 EMA)", "Price Now", "Vs Best Entry", "Move Since Both Favored",
                "Suggested Entry", "Entry Zone", "Target Price", "Target Pips",
                "Stop Price", "Risk Pips", "Risk:Reward",
                "Daily", "Hourly", "Plan Status",
            ]
            other_columns = [
                "Symbol", "Price Now", "Daily", "Hourly", "Alignment",
                "Daily Trend", "Hourly Trend", "Daily Edge %", "Hourly Edge %",
            ]
            mtf_sections = (
                ("Bullish", "🟢 Bullish", "No bullish-aligned symbols in this scan."),
                ("Bearish", "🔴 Bearish", "No bearish-aligned symbols in this scan."),
                ("Conflicting", "🟠 Conflicting", "No conflicting symbols in this scan."),
                ("Unconfirmed", "⚪ WAIT / Other", "No unconfirmed symbols in this scan."),
            )
            category_tabs = st.tabs([
                f"{label} ({int(mtf_df['Group'].eq(group).sum())})"
                for group, label, _ in mtf_sections
            ] + ["📜 Server history (2-hour, emails)"])
            with category_tabs[-1]:
                render_mtf_history(asset_class)
            for category_tab, (group, heading, empty_message) in zip(category_tabs, mtf_sections):
                with category_tab:
                    subset = mtf_df.loc[mtf_df["Group"].eq(group)].copy()
                    if group in ("Bullish", "Bearish"):   # most recent alignments first
                        subset = subset.sort_values(["_Aligned At", "Symbol"], ascending=[False, True], na_position="last")
                    else:
                        subset = subset.sort_values(
                            ["_Joint Edge", "Symbol"], ascending=[False, True]
                        )
                    st.markdown(f"#### {heading} — {len(subset)} symbols")
                    if subset.empty:
                        st.info(empty_message)
                    else:
                        visible_columns = (
                            aligned_columns if group in ("Bullish", "Bearish")
                            else other_columns
                        )
                        config = {}
                        if group in ("Bullish", "Bearish"):
                            stocks = asset_class == "Stocks"
                            unit = "dollars and cents a share" if stocks else "pips"
                            config = {
                                "Grade": st.column_config.TextColumn(
                                    "Grade",
                                    help="Forex only. Signals (x/3): Daily ADX at least 25, Hourly S/R Reversal and "
                                         "Hourly NTD on the trade's side of 0.0 (below 0 for a SELL); 2 or 3 = Strong. "
                                         "Lines (x/4): the price and NTD trend lines, Daily and Hourly, sloping the trade's way. "
                                         "Best = Strong and 4/4 lines. The email alerts only go out for Strong and Best "
                                         "(on the most recent 40% of the 2-hour backtest: Strong +0.081% a trade, 56% in "
                                         "profit; Best +0.084%, 59%; all setups +0.053%, 49%). "
                                         "Matches the email alerts when the Hourly chart is 90d / 2h.",
                                ),
                                "Aligned Since (Pacific)": st.column_config.TextColumn(
                                    "Aligned Since (Pacific)",
                                    help="When the Daily and Hourly charts began pointing the same way "
                                         "(Favored or Watch). 'before' means longer than the look-back.",
                                ),
                                "Both Favored (Pacific)": st.column_config.TextColumn(
                                    "Both Favored (Pacific)",
                                    help="The timing that matters, as the email alerts. 'since': both charts are Favored "
                                         "now, from that time (a new setup). 'last': when both were last Favored together; "
                                         "'not yet': never together in this alignment. Neither emails now.",
                                ),
                                "Best Entry (30 EMA)": st.column_config.TextColumn(
                                    "Best Entry (30 EMA)",
                                    help="The email alerts' limit order: the Hourly 30 EMA. The entry with the most pips a "
                                         "trade in testing (2-hour: +9.7 pips, 52% in profit); entering at the price when "
                                         "both charts turned Favored lost about 2.7 pips a trade.",
                                ),
                                "Vs Best Entry": st.column_config.TextColumn(
                                    "Vs Best Entry",
                                    help="Price now against the Best Entry. A BUY limit fills if the price falls back to it; "
                                         "a SELL limit if it rises back to it.",
                                ),
                                "Move Since Both Favored": st.column_config.TextColumn(
                                    "Move Since Both Favored",
                                    help=f"Price now against the close of the candle where both charts turned Favored ({unit}, "
                                         "positive = in the trade's favour); for 'last', from the start of that stretch. "
                                         "'—' = both have not been Favored together yet. Only the pairs still aligned are "
                                         "listed, so this looks better than buying there was on average.",
                                ),
                                "Suggested Entry": st.column_config.TextColumn(
                                    "Suggested Entry",
                                    help="Midpoint of the Hourly entry zone (between the 30 EMA and the price). Fills more "
                                         "often than the Best Entry but averaged fewer pips a trade (2-hour: +6.7, 47% in profit).",
                                ),
                                "Price Now": st.column_config.TextColumn(
                                    "Price Now", help="Latest price, including the candle still forming.",
                                ),
                                "Vs Entry": st.column_config.TextColumn(
                                    "Vs Entry",
                                    help="Price now against the Suggested Entry: how far above or below it the price is.",
                                ),
                                "Move Since Aligned": st.column_config.TextColumn(
                                    "Move Since Aligned",
                                    help=f"Price now against the price when the charts began agreeing ({unit}, "
                                         "positive = in the trade's favour). Not measured from the Suggested Entry. "
                                         "'just aligned' = it began on the latest candle.",
                                ),
                                "Target Pips": st.column_config.NumberColumn(
                                    "Target ($)" if stocks else "Target pips",
                                    format="$%.2f" if stocks else "%.1f",
                                ),
                                "Target Pips Range": st.column_config.TextColumn(
                                    "Target range ($)" if stocks else "Target pips range"
                                ),
                                "Risk Pips": st.column_config.NumberColumn(
                                    "Risk ($)" if stocks else "Risk pips",
                                    format="$%.2f" if stocks else "%.1f",
                                ),
                            }
                        def _tone(v):
                            t = str(v).strip()
                            if t in ("BUY",) or t.startswith("+") and t not in ("+0.0 pips", "+$0.00"):
                                return "color: #16a34a; font-weight: 600"
                            if t in ("SELL",) or t.startswith(("−", "-")):
                                return "color: #dc2626; font-weight: 600"
                            return ""
                        table = subset[visible_columns]
                        tone_cols = [c for c in ("Side", "Move Since Both Favored", "Move Since Aligned") if c in table.columns]
                        try:
                            shown = table.style.map(_tone, subset=tone_cols) if tone_cols else table
                        except AttributeError:  # pandas < 2.1
                            shown = table.style.applymap(_tone, subset=tone_cols) if tone_cols else table
                        try:
                            config["Symbol"] = st.column_config.TextColumn("Symbol", pinned=True)
                        except TypeError:  # older Streamlit without pinned columns
                            pass
                        if group in ("Bullish", "Bearish"):
                            week = pd.DataFrame([e for e in (mtf_saved.get("stretches") or []) if e["state"] == group])
                            render_stretch_tables(week, "Aligned", daily=False, stocks=stocks)
                            with st.expander("More details: grade, best entry, target and stop"):
                                st.dataframe(shown, hide_index=True, use_container_width=True, column_config=config)
                        else:
                            st.dataframe(
                                shown,
                                hide_index=True,
                                use_container_width=True,
                                column_config=config,
                            )
                        st.download_button(
                            f"Download {heading} CSV",
                            data=subset.drop(columns=["_Joint Edge", "_Aligned At", "_Reached At"], errors="ignore").to_csv(index=False).encode("utf-8"),
                            file_name=(
                                f"stock_wizard_mtf_{asset_class.lower()}_"
                                f"{group.lower()}.csv"
                            ),
                            mime="text/csv",
                            key=f"mtf_csv_{asset_class}_{group.lower()}",
                        )
            with st.expander("All signal details"):
                complete = mtf_df.sort_values(
                    ["Group", "_Joint Edge", "Symbol"],
                    ascending=[True, False, True],
                ).drop(columns=["_Joint Edge", "_Aligned At", "_Reached At"], errors="ignore")
                st.dataframe(complete, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download all comparisons CSV",
                    data=complete.to_csv(index=False).encode("utf-8"),
                    file_name=f"stock_wizard_mtf_{asset_class.lower()}_all.csv",
                    mime="text/csv",
                    key=f"mtf_csv_{asset_class}_all",
                )
        if mtf_saved["insufficient"]:
            with st.expander(f"Insufficient data ({len(mtf_saved['insufficient'])})"):
                st.write(", ".join(mtf_saved["insufficient"]))
        if mtf_saved["errors"]:
            with st.expander(f"Scan errors ({len(mtf_saved['errors'])})"):
                st.code("\n".join(mtf_saved["errors"]))
        st.caption(
            "Bullish/bearish alignment means the two directional categories agree; "
            "Watch and WAIT are not confirmed trade entries. Check price action, "
            "stop placement, spread and position sizing before trading."
        )

# =========================
# Confirmed trade-action scanner — uses the same engine as chart and existing scanner.
# =========================
# Removed unused tab_trade_action page to keep only Trading Chart and MTF Alignment.


# Removed unused tab_daily_sr_cross page to keep only Trading Chart and MTF Alignment.




# Removed unused tab_daily_dips page to keep only Trading Chart and MTF Alignment.


# Removed unused tab_ntd_cross page to keep only Trading Chart and MTF Alignment.




# Removed unused tab_hma_cross page to keep only Trading Chart and MTF Alignment.


# Removed unused tab_rules page to keep only Trading Chart and MTF Alignment.


def render_single_chart(timeframe: str) -> None:
    """The Hourly or Daily tab: one chart's read for every symbol, grouped."""
    st.subheader(f"{timeframe} chart only")
    chart_set = (f"{cfg.get('daily_period')} of daily candles" if timeframe == "Daily"
                 else f"{cfg.get('period')} of {cfg.get('interval')} candles")
    st.caption(f"The {timeframe} chart's read on its own, refreshed every 2 minutes. "
               f"{timeframe} chart: {chart_set} (set in the sidebar). "
               f"Since = when the {timeframe} chart began this read; Pips = price now against the price then. "
               "Only reads that began after the week's open are listed.")
    hourly_key = f"{timeframe.lower()}_only_results_{asset_class}"
    hourly_sig = repr((asset_class, tuple(sorted((k, repr(v)) for k, v in cfg.items()))))
    if st.button(f"Scan {timeframe} now", key=f"{timeframe.lower()}_run_{asset_class}", use_container_width=True):
        run_single_chart_scan.clear()
    st.session_state[hourly_key] = run_single_chart_scan(tuple(sorted(current_universe)), cfg, timeframe, hourly_sig)
    for err in st.session_state[hourly_key].get("errors", []):
        st.caption(err)
    hourly_saved = st.session_state.get(hourly_key)
    if hourly_saved and hourly_saved["rows"]:
        st.caption(f"Last scan: {hourly_saved['timestamp']}")
        hdf = pd.DataFrame(hourly_saved["rows"])
        stocks_h = asset_class == "Stocks"
        week = pd.DataFrame(hourly_saved.get("stretches") or [])
        groups = (("Long favored", "🟢 Long favored"), ("Short favored", "🔴 Short favored"),
                  ("Watch", "🟡 Watch"), ("WAIT", "⚪ WAIT"))
        pick = lambda g: hdf[hdf["Read"].isin(["Buy Watch", "Sell Watch"])] if g == "Watch" else hdf[hdf["Read"].eq(g)]
        h_tabs = st.tabs([f"{label} ({len(pick(g))})" for g, label in groups])
        for h_tab, (g, label) in zip(h_tabs, groups):
            with h_tab:
                if g == "WAIT":
                    part = pick(g)
                    if part.empty:
                        st.info("No WAIT symbols in this scan.")
                    else:
                        st.dataframe(part[["Symbol", "Price Now"]], hide_index=True, use_container_width=True)
                    continue
                states = ["Buy Watch", "Sell Watch"] if g == "Watch" else [g]
                mine = week[week["state"].isin(states)] if not week.empty else week
                render_stretch_tables(mine, "Since", daily=timeframe == "Daily", stocks=stocks_h, show_read=g == "Watch",
                                      title=label.split(" ", 1)[1], full_week=timeframe == "Daily")


with tab_daily:
    render_single_chart("Daily")

with tab_trades:
    render_trades(asset_class)

with tab_paper:
    render_paper()

with tab_d95:
    render_daily95()
