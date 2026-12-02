# forex_hourly_trading_indicator.py
# Clean Stocks/FX Streamlit dashboard with hourly and daily trading indicators.
# Focus: compressed intraday chart (no weekend/closure gaps), trend-aligned support/resistance reversals,
# 30 EMA crosses, NTD/S/R reversal confirmation, Stocks/FX scanner,
# and chart-level probability trade instructions for easier BUY/SELL decision-making.
# (UPDATED) Structure metric now uses directional red/green trend badges and action/trend alignment text.
# (UPDATED) Chart trade instruction box is moved outside the plot area so it does not block candles/indicators.
# (UPDATED) Symbol lists and scanner tables are alphabetized; Buy/Sell List is split into Daily and Hourly tables.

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


/* Main tab list only: prevents BaseWeb's horizontal-scrolling strip from
   clipping the second row. */
div[data-testid="stTabs"] [data-baseweb="tab-list"]:has(> [data-baseweb="tab"]:nth-child(16)) {
    display: grid !important;
    grid-template-columns: repeat(8, minmax(0, 1fr)) !important;
    width: 100% !important;
    min-width: 0 !important;
    max-width: 100% !important;
    height: auto !important;
    gap: 0.35rem !important;
    overflow: visible !important;
    white-space: normal !important;
}
div[data-testid="stTabs"] [data-baseweb="tab-list"]:has(> [data-baseweb="tab"]:nth-child(16))
> [data-baseweb="tab"] {
    min-width: 0 !important;
    width: 100% !important;
    max-width: 100% !important;
    min-height: 2.6rem !important;
    height: auto !important;
    padding: 0.45rem 0.25rem !important;
    justify-content: center !important;
    text-align: center !important;
    white-space: normal !important;
    overflow-wrap: anywhere !important;
    line-height: 1.15 !important;
}
/* Streamlit's tab scroll container and end controls should not obscure
   the main tab grid. */
div[data-testid="stTabs"]:has([data-baseweb="tab-list"] > [data-baseweb="tab"]:nth-child(16))
[data-testid="stTabBar"] {
    overflow: visible !important;
    max-width: 100% !important;
}
@media (max-width: 1099px) {
  div[data-testid="stTabs"] [data-baseweb="tab-list"]:has(> [data-baseweb="tab"]:nth-child(16)) {
      grid-template-columns: repeat(4, minmax(0, 1fr)) !important;
  }
}
@media (max-width: 580px) {
  div[data-testid="stTabs"] [data-baseweb="tab-list"]:has(> [data-baseweb="tab"]:nth-child(16)) {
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


@st.cache_data(ttl=120, show_spinner=False)
def fetch_market_ohlc(symbol: str, period: str = "5d", interval: str = "15m") -> pd.DataFrame:
    """Fetch real trading bars only. Do not forward-fill weekend/closure gaps."""
    df = yf.download(symbol, period=period, interval=interval, progress=False, auto_adjust=False)
    df = flatten_yf_columns(df, ticker=symbol)
    needed = ["Open", "High", "Low", "Close"]
    if df.empty or any(c not in df.columns for c in needed):
        return pd.DataFrame(columns=needed + ["Volume"])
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
PERIOD_OPTIONS = ["1d", "2d", "5d", "7d", "10d", "30d"]
INTERVAL_OPTIONS = ["5m", "15m", "30m", "60m"]
DAILY_PERIOD_OPTIONS = ["3mo", "6mo", "1y", "2y", "5y"]
DEFAULT_ASSET_CLASS = "Forex"
DEFAULT_SYMBOL_BY_ASSET = {"Forex": "EURUSD=X", "Stocks": "SPY"}
DEFAULT_PERIOD = "5d"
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


tab_chart, tab_tv_chart, tab_rsi_oversold, tab_green_zone, tab_npx_up_cross, tab_ema30_cross, tab_scanner, tab_buy_sell, tab_favorites, tab_alignment, tab_trade_action, tab_daily_sr_cross, tab_daily_dips, tab_ntd_cross, tab_hma_cross, tab_rules = st.tabs([
    "Trading Chart",
    "TradingView Chart",
    "RSI ≤ 30",
    "Green Zone",
    "NPX Cross",
    "30EMA Cross",
    "Scanner",
    "Buy/Sell",
    "Favorites",
    "MTF Alignment",
    "Trade Action",
    "S/R Cross",
    "Dips",
    "NTD Cross",
    "HMA Cross",
    "Rules",
])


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


with tab_tv_chart:
    st.subheader("TradingView-style Candlestick Chart")
    tv_tf = st.radio(
        "Chart timeframe", ["Hourly", "Daily"], horizontal=True,
        key="tradingview_chart_timeframe",
    )
    tv_cfg = _chart_timeframe_config(cfg, tv_tf)
    # This chart explicitly uses 1-hour candles, not the existing chart's possibly 15m interval.
    if tv_tf == "Hourly":
        tv_cfg["interval"] = "1h"
        tv_cfg["period"] = "1mo"
    tv_data = fetch_market_ohlc(symbol, tv_cfg["period"], tv_cfg["interval"])
    if tv_data.empty:
        st.warning(f"No {tv_tf.lower()} candlestick data is available for {symbol}.")
    else:
        render_tradingview_style_chart(symbol, tv_data, tv_tf)
        st.caption(
            "TradingView-inspired chart (not a TradingView embed): SuperTrend (10, 3), "
            "EMA (9), SMA (35), Bollinger Bands (20, 2), RSI (14) with an EMA (9) "
            "signal overlay, and independent MACD (12, 26, 9). "
            "The RSI signal is a clearly labeled approximation of the reference screenshot, "
            "not a verified SMIIO (5, 20) implementation. Values may differ from TradingView."
        )


with tab_rsi_oversold:
    st.subheader(f"{asset_class} — RSI at or below 30")
    st.caption(
        "Scans the latest RSI (14) on completed/available Daily or 1-hour bars. "
        "Results are separated using the same closing-price regression trend as the "
        "price charts. RSI <= 30 indicates an oversold reading, not a guaranteed reversal."
    )
    rsi_tf_col, rsi_symbols_col = st.columns([1, 3])
    rsi_timeframe = rsi_tf_col.radio(
        "Timeframe", ["Daily", "Hourly"], horizontal=True,
        key=f"rsi_oversold_timeframe_{asset_class}",
    )
    rsi_symbols = rsi_symbols_col.multiselect(
        "Symbols to scan", sorted(current_universe),
        default=sorted(current_universe),
        key=f"rsi_oversold_symbols_{asset_class}",
    )
    rsi_signature = (
        rsi_timeframe, tuple(sorted(rsi_symbols)),
        int(cfg["trend_lookback"]),
        str(cfg.get("daily_period", "1y")),
    )
    if st.button(
        "Scan RSI ≤ 30", key=f"rsi_oversold_run_{asset_class}",
        use_container_width=True, disabled=not bool(rsi_symbols),
    ):
        found, failures = [], []
        progress = st.progress(0)
        for i, sym in enumerate(rsi_symbols):
            try:
                result = scan_rsi_oversold(sym, rsi_timeframe, cfg)
                if result is not None:
                    found.append(result)
            except Exception as exc:
                failures.append(f"{sym}: {exc}")
            progress.progress((i + 1) / max(1, len(rsi_symbols)))
        progress.empty()
        st.session_state[f"rsi_oversold_results_{asset_class}"] = {
            "signature": rsi_signature, "rows": found, "errors": failures,
        }

    saved_rsi = st.session_state.get(f"rsi_oversold_results_{asset_class}")
    if saved_rsi and saved_rsi["signature"] == rsi_signature:
        rsi_results = pd.DataFrame(saved_rsi["rows"])
        if rsi_results.empty:
            st.info("No symbols currently have RSI (14) at or below 30 for this timeframe.")
        else:
            rising = rsi_results[rsi_results["Price Trend"] == "Upward ↑"].sort_values(
                ["RSI (14)", "Symbol"]
            )
            falling = rsi_results[rsi_results["Price Trend"] == "Downward ↓"].sort_values(
                ["RSI (14)", "Symbol"]
            )
            flat = rsi_results[rsi_results["Price Trend"] == "Flat →"].sort_values(
                ["RSI (14)", "Symbol"]
            )
            summary_up, summary_down = st.columns(2)
            summary_up.metric("RSI ≤ 30 · Upward Trend", len(rising))
            summary_down.metric("RSI ≤ 30 · Downward Trend", len(falling))
            st.markdown("#### 🟢 RSI ≤ 30 — Price Trend Upward")
            if rising.empty:
                st.info("No oversold symbols with an upward price trend.")
            else:
                st.dataframe(rising, use_container_width=True, hide_index=True)
            st.markdown("#### 🔴 RSI ≤ 30 — Price Trend Downward")
            if falling.empty:
                st.info("No oversold symbols with a downward price trend.")
            else:
                st.dataframe(falling, use_container_width=True, hide_index=True)
            if not flat.empty:
                with st.expander(f"Flat price trends ({len(flat)})"):
                    st.dataframe(flat, use_container_width=True, hide_index=True)
        if saved_rsi["errors"]:
            with st.expander(f"Symbols that could not be scanned ({len(saved_rsi['errors'])})"):
                st.write(saved_rsi["errors"])
    else:
        st.info("Choose Daily or Hourly, then click **Scan RSI ≤ 30** to view results.")


with tab_green_zone:
    st.subheader(f"{asset_class} — Fresh Green / Red Zones")
    st.caption(
        "Zones use the NTD zero-line shading shown in the indicator chart. "
        "Green starts when NTD crosses above zero and continues rising; "
        "red starts when NTD crosses below zero and continues falling. "
        "Price Trend uses the same price regression slope as the chart (upward or downward); "
        "Trend Alignment shows whether price trend agrees with the fresh NTD zone. "
        "These are early watchlist alerts, not confirmed trade entries."
    )
    gz_left, gz_mid, gz_right = st.columns([1, 1, 3])
    gz_timeframe = gz_left.radio(
        "Timeframe", ["Daily", "Hourly"], horizontal=True,
        key=f"green_zone_timeframe_{asset_class}",
    )
    gz_recent = gz_mid.slider(
        "Just started (bars ago)", min_value=0, max_value=15, value=3,
        key=f"green_zone_recent_{asset_class}",
    )
    gz_symbols = gz_right.multiselect(
        "Symbols to scan", sorted(current_universe),
        default=sorted(current_universe),
        key=f"green_zone_symbols_{asset_class}",
    )
    gz_signature = (
        gz_timeframe, gz_recent, tuple(sorted(gz_symbols)),
        int(cfg["ntd_window"]), int(cfg["npx_smooth"]),
        int(cfg["trend_lookback"]),
        str(cfg.get("daily_period", "1y")),
    )
    if st.button("Scan Fresh Zones", key=f"green_zone_run_{asset_class}",
                 use_container_width=True):
        gz_results, gz_errors = [], []
        gz_progress = st.progress(0)
        for gz_i, gz_symbol in enumerate(gz_symbols):
            try:
                candidate = scan_fresh_color_zone(
                    gz_symbol, gz_timeframe, cfg, gz_recent,
                )
                if candidate is not None:
                    gz_results.append(candidate)
            except Exception as exc:
                gz_errors.append(f"{gz_symbol}: {exc}")
            gz_progress.progress((gz_i + 1) / max(1, len(gz_symbols)))
        gz_progress.empty()
        st.session_state[f"green_zone_results_{asset_class}"] = {
            "signature": gz_signature,
            "rows": gz_results,
            "errors": gz_errors,
        }

    gz_saved = st.session_state.get(f"green_zone_results_{asset_class}")
    if gz_saved and gz_saved["signature"] == gz_signature:
        gz_df = pd.DataFrame(gz_saved["rows"])
        if gz_df.empty:
            st.info("No newly rising green or newly falling red NTD zones were found in the selected window.")
        else:
            greens = gz_df[gz_df["Zone"].str.contains("Green")].sort_values(
                ["Bars Since Start", "Symbol"]
            )
            reds = gz_df[gz_df["Zone"].str.contains("Red")].sort_values(
                ["Bars Since Start", "Symbol"]
            )
            a, b = st.columns(2)
            a.metric("Fresh Green Zones", len(greens))
            b.metric("Fresh Red Zones", len(reds))
            st.caption(
                "Price Trend is calculated from the selected Daily/Hourly close-price regression line. "
                "Aligned means Green + upward price trend or Red + downward price trend; "
                "Opposing means the NTD zone and price trend disagree."
            )
            st.markdown("#### 🟢 Green Zone Just Started — NTD Rising")
            if greens.empty:
                st.info("No fresh green zones.")
            else:
                st.dataframe(greens, use_container_width=True, hide_index=True)
            st.markdown("#### 🔴 Red Zone Just Started — NTD Falling")
            if reds.empty:
                st.info("No fresh red zones.")
            else:
                st.dataframe(reds, use_container_width=True, hide_index=True)
        if gz_saved["errors"]:
            with st.expander(f"Scan errors ({len(gz_saved['errors'])})"):
                st.write("\\n".join(gz_saved["errors"]))
    elif gz_saved:
        st.info("The scan settings changed. Click Scan Fresh Zones to update the results.")
    else:
        st.info("Select Daily or Hourly and click Scan Fresh Zones.")


with tab_npx_up_cross:
    st.subheader(f"{asset_class} — Smoothed NPX Upward Zero Cross")
    st.caption(
        "Find symbols where Smoothed NPX recently crossed upward through 0.0, "
        "is still above zero, and is rising on the latest bar. "
        "Results are grouped by the same regression-based price trend displayed "
        "on the selected timeframe's price chart. Opposing price trends are "
        "shown separately, not excluded. Watchlist signals only."
    )
    npx_left, npx_mid, npx_right = st.columns([1, 1, 3])
    npx_timeframe = npx_left.radio(
        "Timeframe", ["Daily", "Hourly"], horizontal=True,
        key=f"npx_up_timeframe_{asset_class}",
    )
    npx_recent = npx_mid.slider(
        "Cross within (bars)", min_value=0, max_value=15, value=3,
        key=f"npx_up_recent_{asset_class}",
    )
    npx_symbols = npx_right.multiselect(
        "Symbols to scan", sorted(current_universe),
        default=sorted(current_universe),
        key=f"npx_up_symbols_{asset_class}",
    )
    npx_signature = (
        npx_timeframe, npx_recent, tuple(sorted(npx_symbols)),
        int(cfg["ntd_window"]), int(cfg["npx_smooth"]),
        int(cfg["trend_lookback"]), str(cfg.get("daily_period", "1y")),
    )
    if st.button("Scan NPX Upward Crosses", key=f"npx_up_run_{asset_class}",
                 use_container_width=True):
        npx_rows, npx_errors = [], []
        npx_progress = st.progress(0)
        for npx_i, npx_symbol in enumerate(npx_symbols):
            try:
                candidate = scan_smoothed_npx_up_cross(
                    npx_symbol, npx_timeframe, cfg, npx_recent,
                )
                if candidate is not None:
                    npx_rows.append(candidate)
            except Exception as exc:
                npx_errors.append(f"{npx_symbol}: {exc}")
            npx_progress.progress((npx_i + 1) / max(1, len(npx_symbols)))
        npx_progress.empty()
        st.session_state[f"npx_up_results_{asset_class}"] = {
            "signature": npx_signature, "rows": npx_rows, "errors": npx_errors,
        }

    npx_saved = st.session_state.get(f"npx_up_results_{asset_class}")
    if npx_saved and npx_saved["signature"] == npx_signature:
        npx_df = pd.DataFrame(npx_saved["rows"])
        if npx_df.empty:
            st.info("No recent upward Smoothed NPX zero crosses found for the selected settings.")
        else:
            rising = npx_df[npx_df["Price Trend"] == "Upward ↑"].sort_values(
                ["Bars Since Cross", "Symbol"]
            )
            falling = npx_df[npx_df["Price Trend"] == "Downward ↓"].sort_values(
                ["Bars Since Cross", "Symbol"]
            )
            flat = npx_df[npx_df["Price Trend"] == "Flat →"].sort_values(
                ["Bars Since Cross", "Symbol"]
            )
            c1, c2 = st.columns(2)
            c1.metric("NPX Cross + Upward Price Trend", len(rising))
            c2.metric("NPX Cross + Downward Price Trend", len(falling))
            st.markdown("#### 🟢 NPX Crossed Up — Price Trend Upward")
            if rising.empty:
                st.info("No matching symbols with upward price trend.")
            else:
                st.dataframe(rising, use_container_width=True, hide_index=True)
            st.markdown("#### 🔴 NPX Crossed Up — Price Trend Downward")
            if falling.empty:
                st.info("No matching symbols with downward price trend.")
            else:
                st.dataframe(falling, use_container_width=True, hide_index=True)
            if not flat.empty:
                st.markdown("#### ⚪ Flat Price Trend")
                st.dataframe(flat, use_container_width=True, hide_index=True)
        if npx_saved["errors"]:
            with st.expander(f"Scan errors ({len(npx_saved['errors'])})"):
                st.write("\\n".join(npx_saved["errors"]))
    elif npx_saved:
        st.info("The scan settings changed. Click Scan NPX Upward Crosses to refresh.")
    else:
        st.info("Choose Daily or Hourly, then click Scan NPX Upward Crosses.")



with tab_ema30_cross:
    st.subheader(f"{asset_class} — 30EMA Upward Price Cross")
    st.caption(
        "Find symbols whose close price recently crossed upward through the "
        "30-period EMA and remains above it. Results are separated by the "
        "same price regression trend shown on your price chart. "
        "Crosses are potential watchlist signals, not confirmed trades."
    )
    ema30_cross_left, ema30_cross_mid, ema30_cross_right = st.columns([1, 1, 3])
    ema30_cross_timeframe = ema30_cross_left.radio(
        "Timeframe", ["Daily", "Hourly"], horizontal=True,
        key=f"ema30_cross_timeframe_{asset_class}",
    )
    ema30_cross_recent = ema30_cross_mid.slider(
        "Cross within (bars)", min_value=0, max_value=15, value=3,
        key=f"ema30_cross_recent_{asset_class}",
    )
    ema30_cross_symbols = ema30_cross_right.multiselect(
        "Symbols to scan", sorted(current_universe),
        default=sorted(current_universe),
        key=f"ema30_cross_symbols_{asset_class}",
    )
    ema30_cross_signature = (
        ema30_cross_timeframe, int(ema30_cross_recent), tuple(sorted(ema30_cross_symbols)),
        int(cfg["trend_lookback"]), str(cfg.get("daily_period", "1y")),
    )
    if st.button("Scan Recent 30EMA Crosses", key=f"ema30_cross_run_{asset_class}",
                 use_container_width=True):
        ema30_cross_rows, ema30_cross_errors = [], []
        ema30_cross_progress = st.progress(0)
        for ema30_cross_i, ema30_cross_symbol in enumerate(ema30_cross_symbols):
            try:
                match = scan_ema30_price_cross_up(
                    ema30_cross_symbol, ema30_cross_timeframe, cfg, ema30_cross_recent,
                )
                if match is not None:
                    ema30_cross_rows.append(match)
            except Exception as exc:
                ema30_cross_errors.append(f"{ema30_cross_symbol}: {exc}")
            ema30_cross_progress.progress((ema30_cross_i + 1) / max(1, len(ema30_cross_symbols)))
        ema30_cross_progress.empty()
        st.session_state[f"ema30_cross_results_{asset_class}"] = {
            "signature": ema30_cross_signature, "rows": ema30_cross_rows, "errors": ema30_cross_errors,
        }
    ema30_cross_saved = st.session_state.get(f"ema30_cross_results_{asset_class}")
    if ema30_cross_saved and ema30_cross_saved["signature"] == ema30_cross_signature:
        ema30_cross_df = pd.DataFrame(ema30_cross_saved["rows"])
        if ema30_cross_df.empty:
            st.info("No active recent upward 30EMA price crosses found for these settings.")
        else:
            ema30_cross_up = ema30_cross_df[ema30_cross_df["Price Trend"] == "Upward ↑"].sort_values(
                ["Bars Since Cross", "Symbol"]
            )
            ema30_cross_down = ema30_cross_df[ema30_cross_df["Price Trend"] == "Downward ↓"].sort_values(
                ["Bars Since Cross", "Symbol"]
            )
            ema30_cross_flat = ema30_cross_df[ema30_cross_df["Price Trend"] == "Flat →"].sort_values(
                ["Bars Since Cross", "Symbol"]
            )
            k1, k2 = st.columns(2)
            k1.metric("Cross Up + Upward Price Trend", len(ema30_cross_up))
            k2.metric("Cross Up + Downward Price Trend", len(ema30_cross_down))
            st.markdown("#### 🟢 30EMA Cross Up — Price Trend Upward")
            if ema30_cross_up.empty:
                st.info("No matching symbols with upward price trend.")
            else:
                st.dataframe(ema30_cross_up, use_container_width=True, hide_index=True)
            st.markdown("#### 🔴 30EMA Cross Up — Price Trend Downward")
            if ema30_cross_down.empty:
                st.info("No matching symbols with downward price trend.")
            else:
                st.dataframe(ema30_cross_down, use_container_width=True, hide_index=True)
            if not ema30_cross_flat.empty:
                st.markdown("#### ⚪ Flat Price Trend")
                st.dataframe(ema30_cross_flat, use_container_width=True, hide_index=True)
        if ema30_cross_saved["errors"]:
            with st.expander(f"Scan errors ({len(ema30_cross_saved['errors'])})"):
                st.write("\\n".join(ema30_cross_saved["errors"]))
    elif ema30_cross_saved:
        st.info("The scan settings changed. Click Scan Recent 30EMA Crosses to update.")
    else:
        st.info("Select Daily or Hourly, then click Scan Recent 30EMA Crosses.")


with tab_scanner:
    st.subheader(f"{asset_class} Scanner")
    st.caption(
        "Scans the selected market universe for trend-aligned support/resistance reversals, 30 EMA crosses, and pullbacks. "
        "BUY/SELL CONFIRMED rows are strongest; SETUP rows require confirmation."
    )

    c1, c2, c3 = st.columns([1, 1, 1])
    scan_max = int(c1.number_input("Max rows per table", min_value=5, max_value=200, value=100, step=5))
    scan_universe = c2.multiselect(f"{asset_class} symbols to scan", current_universe, default=current_universe, key=f"scan_universe_{asset_class}")
    show_all = c3.checkbox("Also show WAIT rows", value=False)

    if st.button(f"Run {asset_class} Scan", use_container_width=True):
        rows = []
        progress = st.progress(0)
        status = st.empty()
        for i, sym in enumerate(scan_universe):
            status.write(f"Scanning {sym}...")
            try:
                row = scan_symbol(sym, cfg)
                if row is not None:
                    rows.append(row)
            except Exception as exc:
                rows.append({"Symbol": sym, "State": "ERROR", "Reason": str(exc)})
            progress.progress((i + 1) / max(1, len(scan_universe)))
        status.empty()

        out = pd.DataFrame(rows)
        if out.empty:
            st.info("No scanner results.")
        else:
            state_order = {
                "BUY CONFIRMED": 0,
                "SELL CONFIRMED": 1,
                "BUY SETUP": 2,
                "SELL SETUP": 3,
                "WAIT": 4,
                "ERROR": 5,
            }
            out["_StateOrder"] = out["State"].map(state_order).fillna(9)
            out["_BullSort"] = pd.to_numeric(out.get("Bull S/R Bars"), errors="coerce").fillna(9999)
            out["_BearSort"] = pd.to_numeric(out.get("Bear S/R Bars"), errors="coerce").fillna(9999)
            out["_EmaUpSort"] = pd.to_numeric(out.get("Bars Since 30 EMA Up"), errors="coerce").fillna(9999)
            out["_EmaDownSort"] = pd.to_numeric(out.get("Bars Since 30 EMA Down"), errors="coerce").fillna(9999)

            buy_df = out[out["State"].isin(["BUY CONFIRMED", "BUY SETUP"])].sort_values(
                ["_StateOrder", "_BullSort", "_EmaUpSort", "ADX", "Symbol"],
                ascending=[True, True, True, False, True],
            ).drop(columns=[c for c in out.columns if c.startswith("_")], errors="ignore").head(scan_max)

            sell_df = out[out["State"].isin(["SELL CONFIRMED", "SELL SETUP"])].sort_values(
                ["_StateOrder", "_BearSort", "_EmaDownSort", "ADX", "Symbol"],
                ascending=[True, True, True, False, True],
            ).drop(columns=[c for c in out.columns if c.startswith("_")], errors="ignore").head(scan_max)

            ema_up_df = out[out["Bars Since 30 EMA Up"].notna()].sort_values(
                ["_EmaUpSort", "ADX", "Symbol"], ascending=[True, False, True]
            ).drop(columns=[c for c in out.columns if c.startswith("_")], errors="ignore").head(scan_max)

            ema_down_df = out[out["Bars Since 30 EMA Down"].notna()].sort_values(
                ["_EmaDownSort", "ADX", "Symbol"], ascending=[True, False, True]
            ).drop(columns=[c for c in out.columns if c.startswith("_")], errors="ignore").head(scan_max)

            st.subheader("Long Watchlist — trend-aligned support/EMA pullbacks")
            if buy_df.empty:
                st.info("No long setups found.")
            else:
                st.dataframe(buy_df, use_container_width=True, hide_index=True)

            st.subheader("Short Watchlist — trend-aligned resistance/EMA pullbacks")
            if sell_df.empty:
                st.info("No short setups found.")
            else:
                st.dataframe(sell_df, use_container_width=True, hide_index=True)

            st.subheader("Recent 30 EMA Cross Up")
            if ema_up_df.empty:
                st.info("No recent 30 EMA upward crosses found.")
            else:
                st.dataframe(ema_up_df, use_container_width=True, hide_index=True)

            st.subheader("Recent 30 EMA Cross Down")
            if ema_down_df.empty:
                st.info("No recent 30 EMA downward crosses found.")
            else:
                st.dataframe(ema_down_df, use_container_width=True, hide_index=True)

            if show_all:
                st.subheader("All scan rows")
                all_df = out.sort_values(["_StateOrder", "Symbol"]).drop(
                    columns=[c for c in out.columns if c.startswith("_")], errors="ignore"
                )
                st.dataframe(all_df, use_container_width=True, hide_index=True)


with tab_buy_sell:
    st.subheader(f"{asset_class} Buy/Sell List")
    st.caption(
        "Builds a clean trade-action list from both the Hourly and Daily trading engines. "
        "Use the Daily rows for broader bias and the Hourly rows for entry timing."
    )

    bs_col1, bs_col2, bs_col3 = st.columns([1, 1, 1])
    bs_max_rows = int(bs_col1.number_input(
        "Max rows per Buy/Sell table",
        min_value=5,
        max_value=200,
        value=100,
        step=5,
        key=f"buy_sell_max_rows_{asset_class}",
    ))
    bs_universe = bs_col2.multiselect(
        f"{asset_class} symbols for Buy/Sell list",
        current_universe,
        default=current_universe,
        key=f"buy_sell_universe_{asset_class}",
    )
    bs_include_wait = bs_col3.checkbox(
        "Include WAIT rows in all-results table",
        value=False,
        key=f"buy_sell_include_wait_{asset_class}",
    )

    st.markdown(
        """
**How to use this tab**

- **BUY list**: Long probability is stronger than short probability and the setup is BUY CONFIRMED or BUY SETUP.
- **SELL list**: Short probability is stronger than long probability and the setup is SELL CONFIRMED or SELL SETUP.
- **Daily timeframe**: use for market bias and swing direction.
- **Hourly timeframe**: use for entry timing, pullbacks, and near-term confirmation.
- Stronger rows generally have higher probability edge, aligned trend, and clearer support/resistance instructions.
"""
    )

    def _pct_sort_value(value):
        try:
            return float(str(value).replace("%", "").strip())
        except Exception:
            return float("nan")

    def _column_as_series(df: pd.DataFrame, column: str, default_value="") -> pd.Series:
        """
        Return exactly one Series for a possibly missing or duplicate-named column.
        Streamlit reruns/session-state can occasionally preserve older DataFrames
        with duplicate columns; pandas then returns a DataFrame instead of a Series,
        which breaks .str/.map calls. This helper normalizes that safely.
        """
        if df is None or df.empty:
            return pd.Series(dtype=object)
        if column not in df.columns:
            return pd.Series(default_value, index=df.index, dtype=object)
        values = df.loc[:, column]
        if isinstance(values, pd.DataFrame):
            if values.shape[1] == 0:
                return pd.Series(default_value, index=df.index, dtype=object)
            values = values.iloc[:, 0]
        return pd.Series(values, index=df.index)

    def _upper_text_series(df: pd.DataFrame, column: str) -> pd.Series:
        return _column_as_series(df, column, "").fillna("").astype(str).str.upper()

    def _text_series(df: pd.DataFrame, column: str) -> pd.Series:
        return _column_as_series(df, column, "").fillna("").astype(str)

    def _text_eq_mask(df: pd.DataFrame, column: str, value: str) -> pd.Series:
        """
        Safe equality mask for text columns that may be missing or duplicated.
        Always returns a boolean Series aligned to df.index, avoiding DataFrame.str errors.
        """
        if df is None or df.empty:
            return pd.Series(dtype=bool)
        s = _column_as_series(df, column, "").fillna("").astype(str)
        target = str(value)
        return pd.Series(s.to_numpy(dtype=object) == target, index=df.index, dtype=bool)

    def _prepare_buy_sell_table(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        preferred_cols = [
            "Timeframe", "Symbol", "State", "Bias", "Trade Action",
            "Long Probability", "Short Probability", "Probability Edge",
            "Trend", "Current Structure", "S/R Rev", "NTD", "ADX", "Last Close",
            "Support", "Resistance", "Entry Zone", "Stop / Invalidation",
            "Target 1", "Trade Instruction", "Reason",
        ]
        cols = [c for c in preferred_cols if c in df.columns]
        other_cols = [c for c in df.columns if c not in cols and not str(c).startswith("_")]
        return df[cols + other_cols]

    def _sort_buy_sell_list(df: pd.DataFrame, side: str) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        out = df.copy()
        state_order = {
            "BUY CONFIRMED": 0,
            "SELL CONFIRMED": 0,
            "BUY SETUP": 1,
            "SELL SETUP": 1,
            "WAIT": 4,
            "ERROR": 9,
        }
        timeframe_order = {"Daily": 0, "Hourly": 1}
        out["_StateOrder"] = _column_as_series(out, "State", "").map(state_order).fillna(8)
        out["_TimeframeOrder"] = _column_as_series(out, "Timeframe", "").map(timeframe_order).fillna(9)
        out["_LongProbSort"] = _column_as_series(out, "Long Probability", "").map(_pct_sort_value).fillna(-1)
        out["_ShortProbSort"] = _column_as_series(out, "Short Probability", "").map(_pct_sort_value).fillna(-1)
        out["_EdgeSort"] = _column_as_series(out, "Probability Edge", "").map(_pct_sort_value).abs().fillna(-1)
        prob_col = "_LongProbSort" if side == "BUY" else "_ShortProbSort"
        # User-facing Buy/Sell lists are alphabetized by symbol for easier browsing.
        # Daily rows still appear before Hourly rows for the same symbol, and
        # state/probability are retained as secondary ordering only.
        out = out.sort_values(
            ["Symbol", "_TimeframeOrder", "_StateOrder", prob_col, "_EdgeSort"],
            ascending=[True, True, True, False, False],
            kind="mergesort",
        )
        return out.drop(columns=[c for c in out.columns if str(c).startswith("_")], errors="ignore")

    if st.button(f"Build {asset_class} Buy/Sell List", use_container_width=True, key=f"build_buy_sell_list_{asset_class}"):
        rows = []
        progress = st.progress(0)
        status = st.empty()
        total_steps = max(1, len(bs_universe) * 2)
        step = 0

        hourly_cfg = cfg.copy()
        daily_cfg_for_scan = cfg.copy()
        daily_cfg_for_scan["period"] = cfg.get("daily_period", "1y")
        daily_cfg_for_scan["interval"] = "1d"
        daily_cfg_for_scan["right_padding"] = max(4, int(cfg.get("right_padding", 12)))

        for sym in bs_universe:
            for timeframe_name, scan_cfg in [("Daily", daily_cfg_for_scan), ("Hourly", hourly_cfg)]:
                status.write(f"Scanning {timeframe_name} {sym}...")
                try:
                    row = scan_symbol(sym, scan_cfg)
                    if row is not None:
                        row["Timeframe"] = timeframe_name
                        rows.append(row)
                except Exception as exc:
                    rows.append({
                        "Timeframe": timeframe_name,
                        "Symbol": sym,
                        "State": "ERROR",
                        "Bias": "ERROR",
                        "Trade Action": "WAIT",
                        "Reason": str(exc),
                    })
                step += 1
                progress.progress(step / total_steps)

        status.empty()
        progress.empty()

        results = pd.DataFrame(rows)
        st.session_state[f"buy_sell_results_{asset_class}"] = results

    results = st.session_state.get(f"buy_sell_results_{asset_class}", pd.DataFrame())

    if results is None or results.empty:
        st.info("Click the button above to build the Buy/Sell list.")
    else:
        action_series = _upper_text_series(results, "Trade Action")
        state_series = _upper_text_series(results, "State")

        buy_mask = action_series.str.contains("BUY", na=False) | state_series.str.contains("BUY", na=False)
        sell_mask = action_series.str.contains("SELL", na=False) | state_series.str.contains("SELL", na=False)

        timeframe_series = _text_series(results, "Timeframe")

        buy_daily = _prepare_buy_sell_table(
            _sort_buy_sell_list(results[buy_mask & _text_eq_mask(results, "Timeframe", "Daily")], "BUY")
        ).head(bs_max_rows)
        buy_hourly = _prepare_buy_sell_table(
            _sort_buy_sell_list(results[buy_mask & _text_eq_mask(results, "Timeframe", "Hourly")], "BUY")
        ).head(bs_max_rows)
        sell_daily = _prepare_buy_sell_table(
            _sort_buy_sell_list(results[sell_mask & _text_eq_mask(results, "Timeframe", "Daily")], "SELL")
        ).head(bs_max_rows)
        sell_hourly = _prepare_buy_sell_table(
            _sort_buy_sell_list(results[sell_mask & _text_eq_mask(results, "Timeframe", "Hourly")], "SELL")
        ).head(bs_max_rows)

        metric_cols = st.columns(6)
        metric_cols[0].metric("Daily BUY", int(len(buy_daily)))
        metric_cols[1].metric("Hourly BUY", int(len(buy_hourly)))
        metric_cols[2].metric("Daily SELL", int(len(sell_daily)))
        metric_cols[3].metric("Hourly SELL", int(len(sell_hourly)))
        metric_cols[4].metric("Symbols scanned", int(_column_as_series(results, "Symbol", "").replace("", np.nan).dropna().nunique()) if "Symbol" in results.columns else 0)
        metric_cols[5].metric("Rows scanned", int(len(results)))

        buy_tab_daily, buy_tab_hourly, sell_tab_daily, sell_tab_hourly = st.tabs([
            "🟢 Daily BUY",
            "🟢 Hourly BUY",
            "🔴 Daily SELL",
            "🔴 Hourly SELL",
        ])

        with buy_tab_daily:
            st.markdown("#### Daily BUY List")
            st.caption("Daily BUY candidates show broader bullish bias and swing-trade setup context.")
            if buy_daily.empty:
                st.info("No Daily BUY candidates found.")
            else:
                st.dataframe(buy_daily, use_container_width=True, hide_index=True)

        with buy_tab_hourly:
            st.markdown("#### Hourly BUY List")
            st.caption("Hourly BUY candidates show shorter-term entry timing and intraday confirmation.")
            if buy_hourly.empty:
                st.info("No Hourly BUY candidates found.")
            else:
                st.dataframe(buy_hourly, use_container_width=True, hide_index=True)

        with sell_tab_daily:
            st.markdown("#### Daily SELL List")
            st.caption("Daily SELL candidates show broader bearish bias and swing-trade setup context.")
            if sell_daily.empty:
                st.info("No Daily SELL candidates found.")
            else:
                st.dataframe(sell_daily, use_container_width=True, hide_index=True)

        with sell_tab_hourly:
            st.markdown("#### Hourly SELL List")
            st.caption("Hourly SELL candidates show shorter-term entry timing and intraday confirmation.")
            if sell_hourly.empty:
                st.info("No Hourly SELL candidates found.")
            else:
                st.dataframe(sell_hourly, use_container_width=True, hide_index=True)

        all_results = results.copy()
        if not bs_include_wait:
            all_results = all_results[buy_mask | sell_mask]

        all_timeframe_series = _text_series(all_results, "Timeframe")
        all_daily = _prepare_buy_sell_table(
            _sort_buy_sell_list(all_results[_text_eq_mask(all_results, "Timeframe", "Daily")], "BUY")
        ).head(max(bs_max_rows * 2, bs_max_rows))
        all_hourly = _prepare_buy_sell_table(
            _sort_buy_sell_list(all_results[_text_eq_mask(all_results, "Timeframe", "Hourly")], "BUY")
        ).head(max(bs_max_rows * 2, bs_max_rows))

        with st.expander("All Daily scan results", expanded=False):
            if all_daily.empty:
                st.info("No Daily rows to show.")
            else:
                st.dataframe(all_daily, use_container_width=True, hide_index=True)

        with st.expander("All Hourly scan results", expanded=False):
            if all_hourly.empty:
                st.info("No Hourly rows to show.")
            else:
                st.dataframe(all_hourly, use_container_width=True, hide_index=True)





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
    }


with tab_favorites:
    st.subheader(f"{asset_class} — Buy / Sell Favorites & Watchlists")
    st.caption(
        "Uses the exact same rule-based probability thresholds as the chart panel. "
        "These percentages are heuristic signal scores, not measured win probabilities. "
        "WATCH is not a confirmed trade signal."
    )
    fav_left, fav_right = st.columns([1, 2])
    fav_tf = fav_left.radio(
        "Timeframe", ["Daily", "Hourly"], horizontal=True,
        key=f"prob_favorites_tf_{asset_class}",
    )
    fav_symbols = fav_right.multiselect(
        "Symbols to scan", options=sorted(current_universe),
        default=sorted(current_universe),
        key=f"prob_favorites_symbols_{asset_class}",
    )
    fav_cfg = _chart_timeframe_config(cfg, fav_tf)
    fav_signature = repr((
        asset_class, fav_tf, tuple(sorted(fav_symbols)),
        tuple(sorted((k, repr(v)) for k, v in fav_cfg.items())),
    ))
    fav_cache_key = f"prob_favorites_results_{asset_class}"

    if st.button(
        f"Scan {fav_tf} Favorites", type="primary",
        key=f"prob_favorites_run_{asset_class}", use_container_width=True,
    ):
        rows, errors = [], []
        progress = st.progress(0)
        status = st.empty()
        for idx, fav_symbol in enumerate(fav_symbols):
            status.caption(f"Scanning {fav_symbol} ({fav_tf})")
            try:
                row = scan_probability_favorites(fav_symbol, fav_cfg)
                if row is not None:
                    rows.append(row)
            except Exception as exc:
                errors.append(f"{fav_symbol}: {exc}")
            progress.progress((idx + 1) / max(1, len(fav_symbols)))
        progress.empty()
        status.empty()
        st.session_state[fav_cache_key] = {
            "signature": fav_signature,
            "rows": rows,
            "errors": errors,
            "scanned": len(fav_symbols),
            "timestamp": pd.Timestamp.now(tz=PACIFIC).strftime("%Y-%m-%d %H:%M:%S %Z"),
        }

    fav_saved = st.session_state.get(fav_cache_key)
    categories = ("Buy Favored", "Sell Favored", "Buy Watch", "Sell Watch")
    if not fav_saved:
        st.info("Choose Daily or Hourly and click Scan to populate all four tables.")
    elif fav_saved["signature"] != fav_signature:
        st.warning("Timeframe, symbols, or indicator settings changed. Run Scan again to refresh.")
    else:
        favorites = pd.DataFrame(fav_saved["rows"])
        st.caption(
            f"Last scan: {fav_saved['timestamp']} · "
            f"{fav_saved['scanned']} symbols requested · "
            f"{len(favorites)} matching symbols · "
            f"{len(fav_saved['errors'])} errors"
        )
        count_cols = st.columns(4)
        for col, category in zip(count_cols, categories):
            count = int((favorites["Category"] == category).sum()) if not favorites.empty else 0
            col.metric(category, count)

        st.markdown("### Signal groups")
        group_tabs = st.tabs(["🟢 Buy Favored", "🔴 Sell Favored",
                              "🟡 Buy Watch", "🟠 Sell Watch"])
        for group_tab, category in zip(group_tabs, categories):
            with group_tab:
                if favorites.empty:
                    subset = pd.DataFrame()
                else:
                    subset = favorites.loc[favorites["Category"] == category].copy()
                if subset.empty:
                    st.info(f"No {category} symbols found for {fav_tf}.")
                else:
                    subset = subset.sort_values(
                        ["Edge %", "Symbol"], ascending=[False, True],
                    )
                    st.dataframe(
                        subset.drop(columns=["Category"]),
                        use_container_width=True, hide_index=True,
                    )
                    st.download_button(
                        f"Download {category} CSV",
                        data=subset.to_csv(index=False).encode("utf-8"),
                        file_name=f"stock_wizard_{fav_tf.lower()}_{category.lower().replace(' ', '_')}.csv",
                        mime="text/csv",
                        key=f"fav_csv_{asset_class}_{category.replace(' ', '_')}",
                    )
        if fav_saved["errors"]:
            with st.expander(f"Scan errors ({len(fav_saved['errors'])})"):
                st.code("\n".join(fav_saved["errors"]))
        st.caption("WAIT outcomes are intentionally excluded. Entry/target/stop for neutral signals can be hypothetical.")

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
    return {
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
    }


with tab_alignment:
    st.subheader(f"{asset_class} — Daily / Hourly Signal Alignment")
    st.caption(
        "Compares the same Buy Favored, Sell Favored, Buy Watch and Sell Watch "
        "classifications used by the chart and Favorites scanner. Daily provides "
        "context; Hourly provides a separate, faster signal. Rule-based scores "
        "are not calibrated win probabilities."
    )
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
        "Scan Daily + Hourly Alignment",
        type="primary", use_container_width=True,
        key=f"mtf_run_{asset_class}",
    ):
        rows, errors, insufficient = [], [], []
        progress = st.progress(0)
        status = st.empty()
        for idx, mtf_symbol in enumerate(mtf_symbols):
            status.caption(f"Comparing {mtf_symbol} — Daily and Hourly")
            try:
                result = scan_multitimeframe_alignment(mtf_symbol, cfg)
                if result is None:
                    insufficient.append(mtf_symbol)
                else:
                    rows.append(result)
            except Exception as exc:
                errors.append(f"{mtf_symbol}: {exc}")
            progress.progress((idx + 1) / max(1, len(mtf_symbols)))
        progress.empty()
        status.empty()
        st.session_state[mtf_key] = {
            "signature": mtf_cfg_sig,
            "rows": rows,
            "errors": errors,
            "insufficient": insufficient,
            "timestamp": pd.Timestamp.now(tz=PACIFIC).strftime("%Y-%m-%d %H:%M:%S %Z"),
        }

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
            mtf_tabs = st.tabs([label for _, label in groups] + ["All symbols"])
            for group_idx, (group, label) in enumerate(groups):
                with mtf_tabs[group_idx]:
                    subset = mtf_df.loc[mtf_df["Group"] == group].copy()
                    if subset.empty:
                        st.info(f"No {label} symbols in this scan.")
                    else:
                        subset = subset.sort_values(
                            ["_Joint Edge", "Symbol"], ascending=[False, True]
                        ).drop(columns=["_Joint Edge"])
                        st.dataframe(subset.drop(columns=["Group"]), hide_index=True,
                                     use_container_width=True)
                        st.download_button(
                            f"Download {group} CSV",
                            data=subset.to_csv(index=False).encode("utf-8"),
                            file_name=f"stock_wizard_mtf_{asset_class.lower()}_{group.lower()}.csv",
                            mime="text/csv",
                            key=f"mtf_csv_{asset_class}_{group}",
                        )
            with mtf_tabs[4]:
                complete = mtf_df.sort_values(
                    ["Group", "_Joint Edge", "Symbol"],
                    ascending=[True, False, True],
                ).drop(columns=["_Joint Edge"])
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
with tab_trade_action:
    st.subheader(f"{asset_class} Trade Action — Confirmed Signals")
    st.caption(
        "Select Daily or Hourly chart settings, then scan for BUY CONFIRMED and "
        "SELL CONFIRMED only. Preliminary BUY/SELL SETUP and WAIT rows are excluded. "
        "Probabilities are rule-based signal scores, not calibrated win probabilities."
    )

    ta_controls = st.columns([1, 2])
    ta_timeframe = ta_controls[0].selectbox(
        "Trade Action timeframe",
        ["Daily", "Hourly"],
        key=f"trade_action_timeframe_{asset_class}",
    )
    ta_symbols = ta_controls[1].multiselect(
        "Symbols to scan",
        options=sorted(current_universe),
        default=sorted(current_universe),
        key=f"trade_action_symbols_{asset_class}",
    )
    ta_scan_cfg = cfg.copy()
    if ta_timeframe == "Daily":
        ta_scan_cfg["period"] = cfg.get("daily_period", "1y")
        ta_scan_cfg["interval"] = "1d"
        ta_scan_cfg["right_padding"] = max(4, int(cfg.get("right_padding", 12)))

    ta_key = f"trade_action_confirmed_{asset_class}"
    ta_signature = repr((
        asset_class, ta_timeframe, tuple(sorted(ta_symbols)),
        tuple(sorted((k, repr(v)) for k, v in ta_scan_cfg.items())),
    ))
    if st.button(
        f"Scan {ta_timeframe} for confirmed BUY / SELL",
        key=f"trade_action_scan_{asset_class}",
        use_container_width=True,
    ):
        ta_rows = []
        ta_errors = []
        ta_progress = st.progress(0)
        ta_status = st.empty()
        for ta_idx, ta_symbol in enumerate(ta_symbols):
            ta_status.caption(f"Scanning {ta_symbol} ({ta_timeframe})")
            try:
                ta_row = scan_symbol(ta_symbol, ta_scan_cfg)
                if ta_row is not None:
                    ta_row["Timeframe"] = ta_timeframe
                    ta_rows.append(ta_row)
            except Exception as ta_exc:
                ta_errors.append(f"{ta_symbol}: {ta_exc}")
            ta_progress.progress((ta_idx + 1) / max(len(ta_symbols), 1))
        ta_progress.empty()
        ta_status.empty()
        st.session_state[ta_key] = {
            "signature": ta_signature,
            "rows": ta_rows,
            "errors": ta_errors,
            "built_at": pd.Timestamp.now(tz=PACIFIC).strftime("%Y-%m-%d %H:%M:%S %Z"),
        }

    ta_saved = st.session_state.get(ta_key)
    if not ta_saved:
        st.info("Select a timeframe and click Scan to build the confirmed trade list.")
    elif ta_saved.get("signature") != ta_signature:
        st.warning("The timeframe, symbols, or indicator settings changed. Run the scan again to avoid stale signals.")
    else:
        ta_df = pd.DataFrame(ta_saved.get("rows", []))
        ta_errors = ta_saved.get("errors", [])
        st.caption(
            "Confirmation Trigger and Time Since Trigger refer to the most recent "
            "S/R reversal or EMA crossover bar supporting the confirmed signal. "
            "They are not the exact time every confirmation condition first aligned."
        )
        st.caption(
            f"Last scan: {ta_saved.get('built_at', 'n/a')} | "
            f"Timeframe: {ta_timeframe} | "
            f"Symbols with data: {len(ta_df)} | Errors: {len(ta_errors)}"
        )
        if ta_df.empty:
            st.info("No symbols returned usable scan data.")
        else:
            # Display age from the underlying confirmation trigger bar, not
            # from when the user last pressed Scan. Recalculate on every rerun.
            ta_now = pd.Timestamp.now(tz=PACIFIC)

            def _trade_action_time_details(value):
                if value is None or pd.isna(value):
                    return ("Not available", "Unknown")
                try:
                    timestamp = pd.Timestamp(value)
                    if timestamp.tzinfo is None:
                        timestamp = timestamp.tz_localize(PACIFIC)
                    else:
                        timestamp = timestamp.tz_convert(PACIFIC)
                    seconds = max(0, int((ta_now - timestamp).total_seconds()))
                    if seconds < 60:
                        age = "just now"
                    elif seconds < 3600:
                        age = f"{seconds // 60} minutes ago"
                    elif seconds < 86400:
                        age = f"{seconds // 3600} hours ago"
                    else:
                        age = f"{seconds // 86400} days ago"
                    return (timestamp.strftime("%Y-%m-%d %H:%M %Z"), age)
                except (TypeError, ValueError, OverflowError):
                    return ("Not available", "Unknown")

            ta_time_details = ta_df.get("Confirmation Trigger Time")
            if ta_time_details is None:
                ta_time_details = pd.Series([None] * len(ta_df), index=ta_df.index)
            ta_details = ta_time_details.apply(_trade_action_time_details)
            ta_df["Confirmation Trigger"] = ta_details.apply(lambda item: item[0])
            ta_df["Time Since Trigger"] = ta_details.apply(lambda item: item[1])
            # No historical state-transition replay is performed. Therefore
            # this is a signal-trigger timestamp, not an exact confirmation time.
            # Strict state matching; do not treat SETUP/WATCH or conflicting actions as confirmed.
            ta_states = ta_df["State"].fillna("").astype(str).str.upper().str.strip()
            ta_actions = ta_df["Trade Action"].fillna("").astype(str).str.upper().str.strip()
            ta_buy = ta_df.loc[
                ta_states.eq("BUY CONFIRMED") & ta_actions.eq("BUY")
            ].copy()
            ta_sell = ta_df.loc[
                ta_states.eq("SELL CONFIRMED") & ta_actions.eq("SELL")
            ].copy()

            def _rank_confirmed_trade_actions(frame, probability_column):
                if frame.empty:
                    return frame
                frame = frame.copy()
                frame["_Prob"] = pd.to_numeric(
                    frame[probability_column].astype(str).str.replace("%", "", regex=False),
                    errors="coerce",
                ).fillna(-1)
                frame["_Edge"] = pd.to_numeric(
                    frame["Probability Edge"].astype(str).str.replace("%", "", regex=False),
                    errors="coerce",
                ).fillna(-1)
                frame = frame.sort_values(
                    ["_Prob", "_Edge", "Symbol"],
                    ascending=[False, False, True],
                    kind="mergesort",
                )
                preferred = [
                    "Symbol", "State", "Trade Action", "Confirmation Trigger",
                    "Time Since Trigger", "Long Probability", "Short Probability",
                    "Probability Edge", "Trend", "Current Structure", "Last Close",
                    "S/R Rev", "NTD", "ADX", "Entry Zone", "Stop / Invalidation",
                    "Target 1", "Trade Instruction", "Reason",
                ]
                ordered = [col for col in preferred if col in frame.columns]
                return frame[ordered + [
                    col for col in frame.columns
                    if col not in ordered and not col.startswith("_")
                ]]

            ta_buy = _rank_confirmed_trade_actions(ta_buy, "Long Probability")
            ta_sell = _rank_confirmed_trade_actions(ta_sell, "Short Probability")
            count_cols = st.columns(3)
            count_cols[0].metric("BUY Confirmed", len(ta_buy))
            count_cols[1].metric("SELL Confirmed", len(ta_sell))
            count_cols[2].metric("Other / Unconfirmed", len(ta_df) - len(ta_buy) - len(ta_sell))

            st.markdown("#### 🟢 BUY Confirmed")
            if ta_buy.empty:
                st.info(f"No BUY CONFIRMED symbols for the selected {ta_timeframe.lower()} view.")
            else:
                st.dataframe(ta_buy, use_container_width=True, hide_index=True)

            st.markdown("#### 🔴 SELL Confirmed")
            if ta_sell.empty:
                st.info(f"No SELL CONFIRMED symbols for the selected {ta_timeframe.lower()} view.")
            else:
                st.dataframe(ta_sell, use_container_width=True, hide_index=True)

            with st.expander("Other signals (SETUP / WAIT)", expanded=False):
                ta_other = ta_df.loc[
                    ~(ta_states.eq("BUY CONFIRMED") & ta_actions.eq("BUY"))
                    & ~(ta_states.eq("SELL CONFIRMED") & ta_actions.eq("SELL"))
                ]
                if ta_other.empty:
                    st.info("No other signals.")
                else:
                    st.dataframe(ta_other, use_container_width=True, hide_index=True)

        if ta_errors:
            with st.expander(f"Scan errors ({len(ta_errors)})", expanded=False):
                for ta_error in ta_errors:
                    st.caption(ta_error)


with tab_daily_sr_cross:
    st.subheader(f"{asset_class} Daily S/R Cross")
    st.caption(
        "Daily scan for S/R Reversal line crosses. "
        "Section (a) finds recent S/R-vs-NTD line crosses and groups them by price trend direction. "
        "Section (b) finds recent S/R Reversal crosses upward through -0.5 and 0.0. "
        "Pips are used for FX pairs; points/cents-equivalent units are used for stocks/ETFs."
    )

    sr_col1, sr_col2, sr_col3 = st.columns([1, 1, 1])
    daily_sr_lookback = int(sr_col1.slider(
        "Recent cross window (daily bars)",
        min_value=5,
        max_value=180,
        value=min(60, max(5, int(cfg.get("signal_lookback", 40)))),
        step=5,
        key="daily_sr_cross_recent_window",
    ))
    daily_sr_max_symbols = int(sr_col2.number_input(
        "Max symbols to scan",
        min_value=5,
        max_value=len(current_universe),
        value=min(len(current_universe), 80),
        step=5,
        key="daily_sr_cross_max_symbols",
    ))
    daily_sr_sort_note = sr_col3.empty()
    daily_sr_sort_note.markdown("**Sort:** trend/S/R direction, then pips since cross.")

    daily_sr_symbols = st.multiselect(
        "Symbols to scan for Daily S/R Cross",
        current_universe,
        default=current_universe[:daily_sr_max_symbols],
        key="daily_sr_cross_symbols",
    )

    daily_sr_top3_view = st.radio(
        "Top 3 timeframe view",
        ["Both", "Daily only", "Hourly only"],
        index=0,
        horizontal=True,
        key="daily_sr_cross_top3_timeframe_filter",
        help="Choose whether the Top 3 quick-pick sections show Daily tables, Hourly tables, or both."
    )

    if not daily_sr_symbols:
        st.info("Select at least one symbol to scan.")
    elif st.button("Build Daily S/R Cross tables", key="build_daily_sr_cross_tables"):
        sr_ntd_rows = []
        minus05_rows = []
        zero_rows = []
        hourly_sr_ntd_rows = []
        hourly_minus05_rows = []
        hourly_zero_rows = []

        hourly_sr_lookback = max(10, int(daily_sr_lookback))
        progress = st.progress(0.0)
        status = st.empty()
        with st.spinner("Scanning daily and hourly S/R cross conditions..."):
            total_steps = max(1, len(daily_sr_symbols) * 2)
            step = 0
            for i, sym in enumerate(daily_sr_symbols):
                status.write(f"Scanning Daily {sym} ({i + 1}/{len(daily_sr_symbols)})")
                try:
                    result = _daily_sr_cross_row(sym, cfg, daily_sr_lookback)
                    if result:
                        if result.get("sr_ntd_cross") is not None:
                            sr_ntd_rows.append(result["sr_ntd_cross"])
                        if result.get("minus05_up") is not None:
                            minus05_rows.append(result["minus05_up"])
                        if result.get("zero_up") is not None:
                            zero_rows.append(result["zero_up"])
                except Exception as exc:
                    st.warning(f"{sym}: daily scan skipped ({exc})")
                step += 1
                progress.progress(step / total_steps)

                status.write(f"Scanning Hourly {sym} ({i + 1}/{len(daily_sr_symbols)})")
                try:
                    hourly_result = _hourly_sr_cross_row(sym, cfg, hourly_sr_lookback)
                    if hourly_result:
                        if hourly_result.get("sr_ntd_cross") is not None:
                            hourly_sr_ntd_rows.append(hourly_result["sr_ntd_cross"])
                        if hourly_result.get("minus05_up") is not None:
                            hourly_minus05_rows.append(hourly_result["minus05_up"])
                        if hourly_result.get("zero_up") is not None:
                            hourly_zero_rows.append(hourly_result["zero_up"])
                except Exception as exc:
                    st.warning(f"{sym}: hourly scan skipped ({exc})")
                step += 1
                progress.progress(step / total_steps)
            status.empty()
            progress.empty()

        sr_ntd_df = _sort_daily_sr_cross_table(pd.DataFrame(sr_ntd_rows))
        minus05_df = _sort_daily_sr_cross_table(pd.DataFrame(minus05_rows))
        zero_df = _sort_daily_sr_cross_table(pd.DataFrame(zero_rows))

        hourly_sr_ntd_df = _sort_daily_sr_cross_table(pd.DataFrame(hourly_sr_ntd_rows))
        hourly_minus05_df = _sort_daily_sr_cross_table(pd.DataFrame(hourly_minus05_rows))
        hourly_zero_df = _sort_daily_sr_cross_table(pd.DataFrame(hourly_zero_rows))

        top_buy_df = _top_daily_sr_buy_opportunities(sr_ntd_df, minus05_df, zero_df, limit=3)
        top_level_cross_buy_df = _top_daily_sr_buy_opportunities(minus05_df, zero_df, limit=3)
        top_downtrend_reversal_watch_df = _top_downtrend_sr_ntd_upward_reversal_candidates(sr_ntd_df, limit=3)

        top_hourly_buy_df = _top_daily_sr_buy_opportunities(hourly_sr_ntd_df, hourly_minus05_df, hourly_zero_df, limit=3)
        top_hourly_level_cross_buy_df = _top_daily_sr_buy_opportunities(hourly_minus05_df, hourly_zero_df, limit=3)
        top_hourly_downtrend_reversal_watch_df = _top_downtrend_sr_ntd_upward_reversal_candidates(hourly_sr_ntd_df, limit=3)

        show_daily_top3 = daily_sr_top3_view in ("Both", "Daily only")
        show_hourly_top3 = daily_sr_top3_view in ("Both", "Hourly only")

        st.markdown("### Top 3 Quick Picks")
        st.caption(
            f"Showing **{daily_sr_top3_view}** Top 3 tables. "
            "Use this filter to focus on Daily swing candidates, Hourly entry candidates, or both."
        )

        if show_daily_top3:
            st.markdown("#### Daily Top 3 Buy Opportunities")
            st.caption(
                "Quick view of the strongest Daily S/R Cross buy candidates. "
                "Ranking favors upward S/R crosses, upward S/R direction, upward price trend, "
                "upward NTD trend, and fewer pips/points since the cross."
            )
            if top_buy_df.empty:
                st.info("No Daily top buy opportunities found from the current Daily S/R Cross scan.")
            else:
                st.dataframe(top_buy_df, use_container_width=True, hide_index=True)

            st.markdown("#### Daily Top 3 Buy Opportunities from -0.5 / 0.0 Crosses")
            st.caption(
                "This quick table only uses the Daily S/R Reversal level-cross signals: "
                "crossing -0.5 upward and crossing 0.0 upward."
            )
            if top_level_cross_buy_df.empty:
                st.info("No Daily top buy opportunities found from the -0.5 and 0.0 upward-cross tables.")
            else:
                st.dataframe(top_level_cross_buy_df, use_container_width=True, hide_index=True)

            st.markdown("#### Daily Top 3 Downtrend Reversal Watch — S/R Upward + NTD Trend Upward")
            st.caption(
                "This quick table is pulled only from the **Daily Price Trend Downward — S/R crossed NTD** table. "
                "It shows symbols where the broader price trend is still downward, but both **S/R Direction** "
                "and **NTD Trend Direction** are upward."
            )
            if top_downtrend_reversal_watch_df.empty:
                st.info("No Daily Price Trend Downward S/R-vs-NTD rows currently have both S/R Direction and NTD Trend Direction upward.")
            else:
                st.dataframe(top_downtrend_reversal_watch_df, use_container_width=True, hide_index=True)

        if show_hourly_top3:
            st.markdown("#### Hourly Top 3 S/R Cross Buy Opportunities")
            st.caption(
                "Short-term quick view using the active hourly period/interval. "
                "Use this to find hourly entries that may pair with the daily setup."
            )
            if top_hourly_buy_df.empty:
                st.info("No hourly S/R Cross buy opportunities found.")
            else:
                st.dataframe(top_hourly_buy_df, use_container_width=True, hide_index=True)

            st.markdown("#### Hourly Top 3 Buy Opportunities from -0.5 / 0.0 Crosses")
            if top_hourly_level_cross_buy_df.empty:
                st.info("No hourly -0.5 / 0.0 upward level-cross opportunities found.")
            else:
                st.dataframe(top_hourly_level_cross_buy_df, use_container_width=True, hide_index=True)

            st.markdown("#### Hourly Top 3 Downtrend Reversal Watch — S/R Upward + NTD Trend Upward")
            if top_hourly_downtrend_reversal_watch_df.empty:
                st.info("No hourly downtrend reversal-watch rows currently have both S/R Direction and NTD Trend Direction upward.")
            else:
                st.dataframe(top_hourly_downtrend_reversal_watch_df, use_container_width=True, hide_index=True)

        st.markdown("### (a) S/R Reversal Line crossing the NTD Line")
        st.caption("These tables show the most recent daily S/R-vs-NTD line cross, split by daily price trend direction and ordered by pips/points since the cross.")

        sr_ntd_up = sr_ntd_df[sr_ntd_df["Price Trend Direction"].eq("Upward")] if not sr_ntd_df.empty else pd.DataFrame()
        sr_ntd_down = sr_ntd_df[sr_ntd_df["Price Trend Direction"].eq("Downward")] if not sr_ntd_df.empty else pd.DataFrame()

        _display_daily_sr_cross_table(
            "Price Trend Upward — S/R crossed NTD",
            sr_ntd_up,
            "No symbols found where S/R Reversal recently crossed the NTD line while the daily price trend is upward.",
        )
        _display_daily_sr_cross_table(
            "Price Trend Downward — S/R crossed NTD",
            sr_ntd_down,
            "No symbols found where S/R Reversal recently crossed the NTD line while the daily price trend is downward.",
        )

        st.markdown("### (b) S/R Reversal Line upward level crosses")
        level_tab1, level_tab2 = st.tabs(["S/R crossed -0.5 upward", "S/R crossed 0.0 upward"])

        with level_tab1:
            _display_daily_sr_cross_table(
                "Daily — S/R Reversal crossed -0.5 upward",
                minus05_df,
                "No symbols found where S/R Reversal recently crossed -0.5 upward.",
            )

        with level_tab2:
            _display_daily_sr_cross_table(
                "Daily — S/R Reversal crossed 0.0 upward",
                zero_df,
                "No symbols found where S/R Reversal recently crossed 0.0 upward.",
            )

        with st.expander("Show combined Daily S/R Cross results", expanded=False):
            combined = pd.concat(
                [
                    sr_ntd_df.assign(Section="S/R crossed NTD") if not sr_ntd_df.empty else pd.DataFrame(),
                    minus05_df.assign(Section="S/R crossed -0.5 upward") if not minus05_df.empty else pd.DataFrame(),
                    zero_df.assign(Section="S/R crossed 0.0 upward") if not zero_df.empty else pd.DataFrame(),
                ],
                ignore_index=True,
            )
            if combined.empty:
                st.info("No combined results to show.")
            else:
                _display_daily_sr_cross_table("Combined results", _sort_daily_sr_cross_table(combined), "No combined results to show.")

        with st.expander("Show combined Hourly S/R Cross results", expanded=False):
            hourly_combined = pd.concat(
                [
                    hourly_sr_ntd_df.assign(Section="Hourly S/R crossed NTD") if not hourly_sr_ntd_df.empty else pd.DataFrame(),
                    hourly_minus05_df.assign(Section="Hourly S/R crossed -0.5 upward") if not hourly_minus05_df.empty else pd.DataFrame(),
                    hourly_zero_df.assign(Section="Hourly S/R crossed 0.0 upward") if not hourly_zero_df.empty else pd.DataFrame(),
                ],
                ignore_index=True,
            )
            if hourly_combined.empty:
                st.info("No hourly combined results to show.")
            else:
                _display_daily_sr_cross_table("Combined hourly results", _sort_daily_sr_cross_table(hourly_combined), "No hourly combined results to show.")
    else:
        st.info("Click **Build Daily S/R Cross tables** to scan the selected symbols.")




with tab_daily_dips:
    st.subheader(f"{asset_class} Daily Long-term NTD Dips")
    st.caption(
        "Daily-chart scanner for symbols where the NTD line is currently below the selected dip line. "
        "Each threshold is split into upward and downward price-trend groups, with Top 3 tables shown first."
    )

    dips_col1, dips_col2, dips_col3 = st.columns([1, 2, 1])
    dips_lookback = int(dips_col1.slider(
        "Recent dip/cross lookback (daily bars)",
        10, 360, 180, 10,
        key=f"daily_ntd_dip_lookback_{asset_class}",
    ))
    dips_universe = dips_col2.multiselect(
        f"{asset_class} symbols for Daily NTD dips",
        current_universe,
        default=current_universe,
        key=f"daily_ntd_dip_universe_{asset_class}",
    )
    dips_top3_view = dips_col3.radio(
        "Top 3 timeframe view",
        ["Both", "Daily only", "Hourly only"],
        index=0,
        key=f"daily_ntd_dip_top3_timeframe_filter_{asset_class}",
        help="Choose whether Top 3 dip sections show Daily tables, Hourly tables, or both."
    )

    st.markdown(
        """
**How to use this tab**

- **Upward trend + NTD below -0.75 / -0.5**: potential long-term dip watchlist. Wait for NTD/S/R to turn up before entering.
- **Downward trend + NTD below -0.75 / -0.5**: higher-risk dip or early reversal watchlist. Use confirmation before buying.
- **Recent Dip = Yes** means the NTD line crossed downward through the threshold within the selected lookback window.
- **Move Since Dip** shows pips for FX and points for stocks/ETFs from the threshold-cross bar to the latest daily close.
"""
    )

    if not dips_universe:
        st.info("Select at least one symbol to scan.")
    else:
        with st.spinner("Scanning daily and hourly NTD long-term dips..."):
            rows = []
            hourly_rows = []
            progress = st.progress(0)
            total = max(1, len(dips_universe) * 4)
            done = 0
            for threshold in [-0.75, -0.50]:
                for sym in dips_universe:
                    row = daily_ntd_dip_scan_row(sym, threshold, cfg, lookback=dips_lookback)
                    if row is not None:
                        rows.append(row)
                    done += 1
                    progress.progress(min(1.0, done / total))

                    hrow = hourly_ntd_dip_scan_row(sym, threshold, cfg, lookback=max(10, int(dips_lookback)))
                    if hrow is not None:
                        hourly_rows.append(hrow)
                    done += 1
                    progress.progress(min(1.0, done / total))
            progress.empty()

        dip_df = pd.DataFrame(rows)
        hourly_dip_df = pd.DataFrame(hourly_rows)
        if dip_df.empty and hourly_dip_df.empty:
            st.info("No symbols currently below -0.75 or -0.5 on the NTD line.")
        else:
            threshold_order = ["-0.75", "-0.50"]

            show_daily_dip_top3 = dips_top3_view in ("Both", "Daily only")
            show_hourly_dip_top3 = dips_top3_view in ("Both", "Hourly only")

            for threshold_label, threshold_value in [("-0.75", -0.75), ("-0.5", -0.50)]:
                st.markdown("---")
                st.header(f"NTD {threshold_label} Dips — Top 3 Quick Picks")
                st.caption(
                    f"Showing **{dips_top3_view}** Top 3 dip tables for the {threshold_label} threshold."
                )

                if show_daily_dip_top3:
                    st.subheader(f"Daily NTD {threshold_label} Dips — Top 3")
                    threshold_df = dip_df[dip_df["Threshold"].astype(str).eq(f"{threshold_value:+.2f}")].copy() if not dip_df.empty else pd.DataFrame()
                    up_df = threshold_df[threshold_df["Price Trend Direction"].astype(str).eq("Upward")].copy() if not threshold_df.empty else pd.DataFrame()
                    down_df = threshold_df[threshold_df["Price Trend Direction"].astype(str).eq("Downward")].copy() if not threshold_df.empty else pd.DataFrame()

                    c1, c2 = st.columns(2)
                    with c1:
                        _render_dip_section(f"Daily {threshold_label} Dips — Price Trend Upward", up_df, top_n=3)
                    with c2:
                        _render_dip_section(f"Daily {threshold_label} Dips — Price Trend Downward", down_df, top_n=3)

                if show_hourly_dip_top3:
                    st.subheader(f"Hourly NTD {threshold_label} Dips — Top 3")
                    hourly_threshold_df = hourly_dip_df[hourly_dip_df["Threshold"].astype(str).eq(f"{threshold_value:+.2f}")].copy() if not hourly_dip_df.empty else pd.DataFrame()
                    hourly_up_df = hourly_threshold_df[hourly_threshold_df["Price Trend Direction"].astype(str).eq("Upward")].copy() if not hourly_threshold_df.empty else pd.DataFrame()
                    hourly_down_df = hourly_threshold_df[hourly_threshold_df["Price Trend Direction"].astype(str).eq("Downward")].copy() if not hourly_threshold_df.empty else pd.DataFrame()
                    hc1, hc2 = st.columns(2)
                    with hc1:
                        _render_dip_section(f"Hourly {threshold_label} Dips — Price Trend Upward", hourly_up_df, top_n=3)
                    with hc2:
                        _render_dip_section(f"Hourly {threshold_label} Dips — Price Trend Downward", hourly_down_df, top_n=3)

            with st.expander("Show all daily NTD dip rows", expanded=False):
                all_sorted = _sort_daily_ntd_dips(dip_df)
                st.dataframe(_format_daily_ntd_dip_table(all_sorted), use_container_width=True, hide_index=True)

            with st.expander("Show all hourly NTD dip rows", expanded=False):
                all_hourly_sorted = _sort_daily_ntd_dips(hourly_dip_df)
                st.dataframe(_format_daily_ntd_dip_table(all_hourly_sorted), use_container_width=True, hide_index=True)


with tab_ntd_cross:
    st.subheader(f"{asset_class} NTD Cross — Upward Through 0.00")
    st.caption(
        "Lists symbols whose NTD line recently moved from zero or below to above zero. "
        "Daily uses daily trading bars; Hourly uses actual 1-hour trading bars (without weekend filler). "
        "A crossover is a watchlist signal, not by itself a confirmed BUY."
    )
    nc_left, nc_mid, nc_right = st.columns([1, 1, 2])
    nc_timeframe = nc_left.selectbox(
        "NTD cross timeframe", ["Daily", "Hourly"],
        key=f"ntd_cross_timeframe_{asset_class}",
    )
    nc_recent = nc_mid.slider(
        "Recent cross window (bars)", 1, 120, 20,
        key=f"ntd_cross_recent_{asset_class}",
    )
    nc_symbols = nc_right.multiselect(
        "Symbols to scan", options=sorted(current_universe),
        default=sorted(current_universe),
        key=f"ntd_cross_symbols_{asset_class}",
    )
    nc_key = f"ntd_cross_results_{asset_class}"
    nc_signature = (nc_timeframe, nc_recent, tuple(sorted(nc_symbols)),
                    int(cfg["ntd_window"]), int(cfg["trend_lookback"]))
    if st.button(
        f"Scan {nc_timeframe} NTD 0.00 Upward Crosses",
        key=f"ntd_cross_scan_button_{asset_class}",
        use_container_width=True,
    ):
        nc_rows, nc_errors = [], []
        nc_progress = st.progress(0)
        for nc_i, nc_symbol in enumerate(nc_symbols):
            try:
                nc_result = _scan_ntd_zero_up(nc_symbol, nc_timeframe, cfg, nc_recent)
                if nc_result is not None:
                    nc_rows.append(nc_result)
            except Exception as nc_exc:
                nc_errors.append(f"{nc_symbol}: {nc_exc}")
            nc_progress.progress((nc_i + 1) / max(1, len(nc_symbols)))
        nc_progress.empty()
        st.session_state[nc_key] = {
            "signature": nc_signature,
            "rows": nc_rows,
            "errors": nc_errors,
            "scanned_at": datetime.now(PACIFIC).strftime("%Y-%m-%d %H:%M:%S %Z"),
        }
    nc_saved = st.session_state.get(nc_key)
    if not nc_saved or nc_saved.get("signature") != nc_signature:
        st.info("Select a timeframe and click Scan to load recent upward NTD zero-line crosses.")
    else:
        nc_df = pd.DataFrame(nc_saved.get("rows", []))
        st.caption(f"Last scan: {nc_saved.get('scanned_at', 'n/a')} • Matches: {len(nc_df)}")
        if nc_df.empty:
            st.info(f"No {nc_timeframe.lower()} upward NTD 0.00 crosses found in the last {nc_recent} bars.")
        else:
            nc_df = nc_df.sort_values(
                ["Bars Since Cross", "Symbol"], ascending=[True, True]
            ).reset_index(drop=True)
            st.dataframe(nc_df, hide_index=True, use_container_width=True)
            for nc_direction in ("Upward", "Downward"):
                st.markdown(f"#### Price Trend {nc_direction}")
                nc_group = nc_df.loc[nc_df["Price Trend Direction"].eq(nc_direction)]
                if nc_group.empty:
                    st.caption("No matching symbols.")
                else:
                    st.dataframe(nc_group, hide_index=True, use_container_width=True)
        if nc_saved.get("errors"):
            with st.expander(f"Scan errors ({len(nc_saved['errors'])})", expanded=False):
                st.write(nc_saved["errors"])




with tab_hma_cross:
    st.subheader(f"{asset_class} HMA Cross — Price Crossing Above HMA")
    st.caption(
        "Scans daily and hourly trading bars separately for a recent close-price cross upward "
        "through the Hull Moving Average (HMA). Trend groups are based on the current price "
        "regression trendline. A cross is a watchlist event, not a guaranteed BUY signal."
    )
    hc_col1, hc_col2, hc_col3 = st.columns([1, 1, 2])
    hc_period = hc_col1.number_input(
        "HMA period", min_value=5, max_value=120, value=55, step=1,
        key=f"hma_cross_period_{asset_class}",
    )
    hc_recent = hc_col2.slider(
        "Recent upward cross (bars)", 1, 120, 20,
        key=f"hma_cross_recent_{asset_class}",
    )
    hc_symbols = hc_col3.multiselect(
        "Symbols to scan", sorted(current_universe),
        default=sorted(current_universe),
        key=f"hma_cross_symbols_{asset_class}",
    )
    hc_signature = (
        int(hc_period), int(hc_recent), tuple(sorted(hc_symbols)),
        int(cfg["trend_lookback"]),
    )
    hc_store_key = f"hma_cross_result_{asset_class}"
    if st.button(
        "Scan Daily and Hourly HMA Crosses",
        key=f"hma_cross_scan_{asset_class}", use_container_width=True,
    ):
        hc_rows = {"Daily": [], "Hourly": []}
        hc_errors = []
        hc_bar = st.progress(0)
        total = max(1, len(hc_symbols) * 2)
        completed = 0
        for hc_timeframe in ("Daily", "Hourly"):
            for hc_symbol in hc_symbols:
                try:
                    hc_found = _scan_hma_price_cross_up(
                        hc_symbol, hc_timeframe, cfg, hc_recent, hc_period
                    )
                    if hc_found is not None:
                        hc_rows[hc_timeframe].append(hc_found)
                except Exception as hc_exc:
                    hc_errors.append(f"{hc_timeframe} {hc_symbol}: {hc_exc}")
                completed += 1
                hc_bar.progress(completed / total)
        hc_bar.empty()
        st.session_state[hc_store_key] = {
            "signature": hc_signature,
            "rows": hc_rows,
            "errors": hc_errors,
            "scanned_at": datetime.now(PACIFIC).strftime("%Y-%m-%d %H:%M:%S %Z"),
        }
    hc_saved = st.session_state.get(hc_store_key)
    if not hc_saved or hc_saved.get("signature") != hc_signature:
        st.info("Click Scan to populate all four Daily/Hourly × Upward/Downward trend tables.")
    else:
        st.caption(f"Last scan: {hc_saved.get('scanned_at', 'n/a')}")
        for hc_timeframe in ("Daily", "Hourly"):
            st.markdown(f"### {hc_timeframe} Chart")
            hc_df = pd.DataFrame(hc_saved.get("rows", {}).get(hc_timeframe, []))
            for hc_direction in ("Upward", "Downward"):
                st.markdown(f"#### Price Trend {hc_direction}")
                if hc_df.empty:
                    st.info("No matching upward HMA crosses found.")
                    continue
                hc_group = hc_df.loc[
                    hc_df["Price Trend Direction"].eq(hc_direction)
                ].copy()
                if hc_group.empty:
                    st.info("No matching upward HMA crosses found.")
                else:
                    hc_group = hc_group.sort_values(
                        ["Bars Since Cross", "Symbol"], ascending=[True, True]
                    ).reset_index(drop=True)
                    st.dataframe(hc_group, use_container_width=True, hide_index=True)
        if hc_saved.get("errors"):
            with st.expander(f"Scan errors ({len(hc_saved['errors'])})", expanded=False):
                st.write(hc_saved["errors"])


with tab_rules:
    st.subheader("How to use this chart")
    st.markdown(
        """
**BUY CONFIRMED** means the chart has an upward trendline, price recently reversed from support,
and price recently crossed above the 30 EMA. This is the cleanest long condition.

**BUY SETUP** means price is pulling back near support, 30 EMA, or HMA while the trendline is upward.
Wait for a bounce, a green marker, or a 30 EMA reclaim before entry.

**SELL CONFIRMED** means the chart has a downward trendline, price recently rejected resistance,
and price recently crossed below the 30 EMA. This is the cleanest short condition.

**SELL SETUP** means price is pulling back near resistance, 30 EMA, or HMA while the trendline is downward.
Wait for rejection or a 30 EMA loss before entry.

**WAIT** means the chart is not aligned enough. Do not force a trade.

**Probabilities** are rule-based estimates that rank whether current conditions favor a long or short. They are not guaranteed forecasts. Use them as a ranking and confirmation layer, not as a blind entry trigger.

**How to trade the probabilities:**
- **70%+ probability with 12%+ edge** = high-priority setup, but still wait for price confirmation.
- **60%–69% probability or small edge** = watchlist only; wait for a support/EMA hold or resistance/EMA rejection.
- **Probabilities close together** = WAIT; avoid forcing a trade.
- Prefer trades where the probability direction agrees with the chart state, trend direction, S/R Reversal, and 30 EMA/HMA behavior.

**Daily view** should be used for the bigger directional bias. **Hourly view** should be used for timing entries, pullbacks, and confirmations. Use the **Market** selector in the sidebar to switch between Forex and Stocks; the same logic applies to both, while price formatting and tolerance units adjust by symbol type.
"""
    )
    st.info(
        "Risk rule: use the support/resistance stop zone as invalidation. Do not take a signal if the reward to the next target is smaller than the stop distance."
    )
