from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from new_data_loader import DataLoader
from new_backtester import BacktestConfig, SimpleBacktester


def _norm_cdf(z: float) -> float:
    """Return the standard normal cumulative distribution function.

    This implementation uses the error function to avoid an additional
    dependency on SciPy.  It accepts scalars or numpy arrays.
    """
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _compute_vpin(trades: pd.DataFrame, target_volume: float) -> pd.DataFrame:
    """Compute VPIN (Volume‑synchronised Probability of Informed Trading).

    Parameters
    ----------
    trades : DataFrame
        Aggregated trades for one day sorted by ascending timestamp.  Must
        contain ``quantity``, ``is_buyer_maker`` and ``ts`` columns.
    target_volume : float
        The volume threshold for each bucket.  A new bucket begins once
        cumulative volume exceeds this threshold.

    Returns
    -------
    DataFrame with columns ``ts`` (bucket end time), ``vpin_raw`` and
    ``vpin_cdf`` where ``vpin_cdf`` represents the empirical percentile
    of the current bucket relative to the previous 100 buckets.
    """
    if trades.empty or target_volume <= 0:
        return pd.DataFrame(columns=["ts", "vpin_raw", "vpin_cdf"])

    # ensure sorted by timestamp
    trades = trades.sort_values("ts").reset_index(drop=True)
    # cumulative volume to assign bucket ids
    cumvol = trades["quantity"].cumsum()
    bucket_id = (cumvol / target_volume).astype(int)
    trades = trades.assign(bucket_id=bucket_id)

    # compute buy and sell volumes per bucket
    # is_buyer_maker == True implies taker buy; otherwise sell
    buy_vol = trades.groupby("bucket_id")["quantity"].apply(
        lambda q: q[trades.loc[q.index, "is_buyer_maker"]].sum()
    )
    sell_vol = trades.groupby("bucket_id")["quantity"].apply(
        lambda q: q[~trades.loc[q.index, "is_buyer_maker"]].sum()
    )
    # avoid division by zero; if both sides zero set denominator to a small eps
    denom = buy_vol + sell_vol
    denom = denom.replace(0.0, 1e-9)
    vpin_raw = (buy_vol - sell_vol).abs() / denom
    # assign bucket end time (max ts)
    bucket_ts = trades.groupby("bucket_id")["ts"].max()
    vpin_df = pd.DataFrame({
        "ts": bucket_ts,
        "vpin_raw": vpin_raw,
    }).reset_index(drop=True).sort_values("ts").reset_index(drop=True)

    # compute rolling empirical CDF over the last 100 buckets
    vals = vpin_df["vpin_raw"].to_numpy()
    cdf_vals = np.full_like(vals, np.nan, dtype=float)
    for i in range(len(vals)):
        start = max(0, i - 99)
        window = vals[start:i + 1]
        # relative rank: how many window elements <= current value
        cdf_vals[i] = np.sum(window <= vals[i]) / len(window)
    vpin_df["vpin_cdf"] = cdf_vals
    return vpin_df


def _compute_tradecount_spike(trades: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:

    if trades.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    # ✅ pandas 2.x 대응
    minute = trades["ts"].dt.floor("min")

    counts = trades.groupby(minute).size().astype(float)

    mean = counts.mean()
    std = counts.std(ddof=0)

    if std == 0:
        z_scores = pd.Series(0.0, index=counts.index)
    else:
        z_scores = (counts - mean) / std

    cdf = z_scores.apply(_norm_cdf)

    return z_scores, cdf


def _compute_orderflow_imbalance(quotes: pd.DataFrame, window_s: int = 120) -> pd.Series:
    """Compute order flow imbalance (OFI) and return a rolling z‑score.

    A simplified L1 OFI is derived from changes in the best bid/ask
    prices and quantities.  Positive OFI implies net buying pressure
    whereas negative values indicate net selling.  The cumulative OFI
    over a 2‑minute window is z‑scored to remove differences in scale
    between symbols.

    Parameters
    ----------
    quotes : DataFrame
        Aggregated quotes sorted by ascending timestamp.  Must contain
        ``best_bid_price``, ``best_ask_price``, ``best_bid_qty`` and
        ``best_ask_qty`` columns.
    window_s : int, optional
        The rolling window length in seconds used to accumulate OFI.

    Returns
    -------
    Series of OFI z‑scores aligned to the input ``quotes`` index.
    """
    if quotes.empty:
        return pd.Series(dtype=float)
    bid_price = quotes["best_bid_price"].to_numpy()
    ask_price = quotes["best_ask_price"].to_numpy()
    bid_qty = quotes["best_bid_qty"].to_numpy()
    ask_qty = quotes["best_ask_qty"].to_numpy()

    # first differences; prepend zeros to maintain length
    delta_bid_price = np.diff(bid_price, prepend=bid_price[0])
    delta_ask_price = np.diff(ask_price, prepend=ask_price[0])
    delta_bid_qty = np.diff(bid_qty, prepend=bid_qty[0])
    delta_ask_qty = np.diff(ask_qty, prepend=ask_qty[0])

    # Bid‑side impact
    impact_bid = (
        (delta_bid_price > 0) * bid_qty
        + (delta_bid_price < 0) * (-bid_qty)
        + (delta_bid_price == 0) * np.maximum(delta_bid_qty, 0.0)
    )
    # Ask‑side impact
    impact_ask = (
        (delta_ask_price < 0) * ask_qty
        + (delta_ask_price > 0) * (-ask_qty)
        + (delta_ask_price == 0) * np.maximum(delta_ask_qty, 0.0)
    )
    ofi = impact_bid - impact_ask
    # accumulate over the specified window (in seconds) assuming uniform
    # spacing equal to the resampling frequency.  Because quotes are
    # resampled, the sampling rate is inferred from consecutive timestamps.
    # Compute rolling sum using a simple convolution kernel of length
    # window_s / freq_seconds
    # Determine sampling frequency in seconds
    if len(quotes) > 1:
        freq_ns = (quotes["ts"].iloc[1] - quotes["ts"].iloc[0]).value
    else:
        freq_ns = 1_000_000_000  # default to 1s
    freq_s = max(freq_ns / 1e9, 1e-3)
    window_len = max(1, int(round(window_s / freq_s)))
    # rolling sum using convolution
    kern = np.ones(window_len)
    ofi_cum = np.convolve(ofi, kern, mode="same")
    # z‑score normalise
    mean = np.nanmean(ofi_cum)
    std = np.nanstd(ofi_cum)
    if std == 0:
        z_scores = pd.Series(0.0, index=quotes.index)
    else:
        z_scores = pd.Series((ofi_cum - mean) / std, index=quotes.index)
    return z_scores


def _prepare_features(
    quotes: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    vpin_threshold: float = 0.9,
    n_threshold: float = 0.9,
    qr_threshold: float = 0.1,
    ofi_threshold: float = 1.0,
) -> pd.DataFrame:
    """Compute feature columns required for the regime filter.

    The returned DataFrame contains the original quote data plus the
    following Boolean indicator columns:

    - ``shock``: spread exceeds its 95th percentile (TED proxy)
    - ``vpin_high``: VPIN empirical CDF exceeds ``vpin_threshold``
    - ``n_high``: trade count CDF exceeds ``n_threshold``
    - ``qr_signal``: sign of quantity ratio (positive for LONG, negative for SHORT);
      set to 0 when the absolute ratio is below ``qr_threshold``
    - ``ofi_signal``: sign of OFI z‑score; set to 0 when the absolute
      z‑score is below ``ofi_threshold``

    Additional columns ``n_cdf``, ``vpin_cdf`` and ``ofi_z`` are also
    included for diagnostic purposes.
    """
    quotes["ts"] = pd.to_datetime(quotes["ts"], utc=True).dt.tz_localize(None)

    if not trades.empty:
        trades["ts"] = pd.to_datetime(trades["ts"], utc=True).dt.tz_localize(None)

    if quotes.empty:
        return pd.DataFrame()

    quotes = quotes.sort_values("ts").reset_index(drop=True)
    # --- TED proxy: spread spike ---
    spread = quotes["best_ask_price"] - quotes["best_bid_price"]
    # compute 95th percentile threshold; replace NaN threshold with
    # smallest positive value to avoid false positives when spread is constant
    if spread.dropna().empty:
        spread_thr = 0.0
    else:
        spread_thr = np.nanquantile(spread, 0.95)
    quotes["shock"] = spread > spread_thr

    # --- VPIN ---
    # approximate daily average volume per 5‑minute bucket.  According to
    # the research note, daily buckets = 288 → 24h * 60min / 5min = 288.
    # Compute target volume as total volume / 288.
    if not trades.empty:

        total_vol = trades["quantity"].sum()
        target_vol = max(total_vol / 288.0, 1e-9)

        vpin_df = _compute_vpin(trades, target_vol)

        # ✅ 반드시 정렬
        vpin_df = vpin_df.sort_values("ts").reset_index(drop=True)

        vpin_merge = pd.merge_asof(
            quotes[["ts"]].sort_values("ts"),
            vpin_df[["ts", "vpin_cdf"]],
            on="ts",
            direction="backward",
        )

        quotes["vpin_cdf"] = vpin_merge["vpin_cdf"].values
    else:
        quotes["vpin_cdf"] = 0.0
    quotes["vpin_cdf"] = quotes["vpin_cdf"].fillna(0.0)
    quotes["vpin_high"] = quotes["vpin_cdf"] >= vpin_threshold

    # --- Trade count spike (N) ---
    z_tc, n_cdf = _compute_tradecount_spike(trades)

    if not n_cdf.empty:

        # ✅ pandas 2.x 대응
        quotes_minute = quotes["ts"].dt.floor("min")

        n_cdf_aligned = (
            n_cdf.reindex(quotes_minute)
            .ffill()
            .fillna(0.0)
        )

        quotes["n_cdf"] = n_cdf_aligned.values
    else:
        quotes["n_cdf"] = 0.0
    quotes["n_high"] = quotes["n_cdf"] >= n_threshold

    # --- Quantity Ratio (QR) ---
    bid_qty = quotes["best_bid_qty"].replace(0.0, np.nan)
    ask_qty = quotes["best_ask_qty"].replace(0.0, np.nan)
    # avoid division by zero by treating missing or zero quantities as small eps
    denom = bid_qty + ask_qty
    denom = denom.replace(0.0, np.nan)
    qr = (bid_qty - ask_qty) / denom
    qr = qr.fillna(0.0)
    # signal: only when abs(qr) > threshold
    qr_sig = qr.where(qr.abs() >= qr_threshold, 0.0)
    quotes["qr"] = qr
    quotes["qr_signal"] = qr_sig.apply(np.sign)

    # --- Order Flow Imbalance (OFI) ---
    ofi_z = _compute_orderflow_imbalance(quotes)
    # ofi_z may have NaN (at start); replace with 0
    quotes["ofi_z"] = ofi_z.fillna(0.0)
    ofi_sig = quotes["ofi_z"].where(quotes["ofi_z"].abs() >= ofi_threshold, 0.0)
    quotes["ofi_signal"] = ofi_sig.apply(np.sign)

    return quotes


def run_strategy(
    *,
    root: str,
    symbol: str,
    start_date: str,
    end_date: str,
    freq: str = "1s",
    cfg: Optional[BacktestConfig] = None,
    vpin_threshold: float = 0.9,
    n_threshold: float = 0.9,
    qr_threshold: float = 0.1,
    ofi_threshold: float = 1.0,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Run the high‑frequency regime‑filtered strategy over a date range.

    This function loads daily bookTicker and aggTrades data using
    :class:`DataLoader`, computes indicator features, runs the
    :class:`SimpleBacktester` for each day with carry‑over capital, and
    aggregates the trade logs and capital path across the entire
    period.

    Parameters
    ----------
    root : str
        Root folder of the data as described in `new_data_loader.DataLoader`.
    symbol : str
        Trading pair to backtest (e.g. ``"BTCUSDT"``).
    start_date, end_date : str
        Date range (inclusive) in ``YYYY-MM-DD`` format.
    freq : str, optional
        Resampling frequency for the quotes (default ``"1s"``).  Lower
        frequencies such as ``"1s"`` or ``"500ms"`` help reduce
        computational load.
    cfg : BacktestConfig, optional
        Configuration for the backtester.  If ``None`` a default
        configuration is used.
    vpin_threshold, n_threshold, qr_threshold, ofi_threshold : float
        Thresholds controlling the regime filter.  See
        :func:`_prepare_features` for definitions.

    Returns
    -------
    trades_all : DataFrame
        Concatenated trade logs across all days.  Each row records an
        ``ENTER`` or ``EXIT`` event with timestamps and capital.
    capital_series : Series
        End‑of‑day capital indexed by date.
    daily_returns : Series
        Carry‑over returns for each day (``capital_end / capital_start - 1``).
    """
    # Default config if none provided
    if cfg is None:
        cfg = BacktestConfig()

    loader = DataLoader(root, tz="UTC")
    dates = loader._date_range(start_date, end_date)

    capital = cfg.initial_capital
    trades_list: List[pd.DataFrame] = []
    daily_capital: List[float] = []
    daily_ret: List[float] = []

    for ymd in dates:
        # load one day of data
        quotes = loader.load_bookticker_one_day(symbol, ymd, freq=freq, drop_partial_last_bin=True)
        trades = loader.load_aggtrades(symbol, ymd, ymd)

        if quotes.empty:
            # no data; carry over capital unchanged
            daily_capital.append(capital)
            daily_ret.append(0.0)
            continue

        # compute features
        qf = _prepare_features(
            quotes.copy(),
            trades.copy(),
            vpin_threshold=vpin_threshold,
            n_threshold=n_threshold,
            qr_threshold=qr_threshold,
            ofi_threshold=ofi_threshold,
        )

        # Build a signal vector for the backtester; align by index
        # Conditions: shock & vpin_high & n_high & qr_signal != 0 & ofi_signal != 0
        conditions = (
            qf["shock"]
            & qf["vpin_high"]
            & qf["n_high"]
            & (qf["qr_signal"] != 0)
            & (qf["ofi_signal"] != 0)
        )
        # Combined direction: require that QR and OFI agree (both >0 or both <0)
        direction = qf["qr_signal"]
        dir_agree = qf["qr_signal"] == qf["ofi_signal"]
        # Determine target action: LONG if positive, SHORT if negative, None otherwise
        actions: List[Optional[str]] = [None] * len(qf)
        for idx in range(len(qf)):
            if conditions.iloc[idx] and dir_agree.iloc[idx]:
                actions[idx] = "LONG" if direction.iloc[idx] > 0 else "SHORT"
            else:
                actions[idx] = None

        # feed quotes to backtester; quotes must have columns ts, price, best_bid_qty, best_ask_qty
        backtester = SimpleBacktester(qf[["ts", "price", "best_bid_qty", "best_ask_qty"]], config=cfg)

        # Signal function closure capturing the precomputed actions list
        def signal_func(info: Dict, state: Dict) -> Optional[str]:
            i = info["i"]
            return actions[i]

        # run backtest for the day
        trades_day, cap_end, turnover = backtester.run(signal_func, start_capital=capital)

        # annotate trades with date
        if not trades_day.empty:
            trades_day = trades_day.copy()
            trades_day["ymd"] = ymd
            trades_list.append(trades_day)

        # compute daily return and update capital
        day_ret = cap_end / capital - 1.0
        daily_ret.append(day_ret)
        capital = cap_end
        daily_capital.append(capital)

    # assemble results
    trades_all = pd.concat(trades_list, ignore_index=True) if trades_list else pd.DataFrame()
    capital_series = pd.Series(daily_capital, index=pd.to_datetime(dates), name="capital")
    daily_returns = pd.Series(daily_ret, index=pd.to_datetime(dates), name="daily_return")
    return trades_all, capital_series, daily_returns
