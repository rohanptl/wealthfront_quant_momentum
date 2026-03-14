#!/usr/bin/env python3
"""
Wealthfront Quantitative Momentum Allocator

Implements an ETF-only portfolio allocation process using the core ideas from
"Quantitative Momentum" by Gray and Vogel, adapted for a liquid ETF universe.

Strategy stack implemented:
1) Universe constraint: only ETFs listed in WealthfrontETFs.txt are eligible.
2) Cross-sectional momentum: 12-month total return, skipping the most recent month.
3) Quality momentum: Frog-in-the-Pan (FIP) over the past 252 trading days.
4) Risk regime: if SPY 12-month return <= SGOV 12-month return, go 100% SGOV.
5) Portfolio construction:
   - Select top ETFs by momentum, then refine by FIP quality.
   - Equal-weight selected ETFs, capped at 20% each.
   - Residual goes to SGOV so target always sums to 100%.

Notes:
- This is designed for low-maintenance ETF allocation, not daily trading.
- The code downloads historical prices with yfinance at runtime.
- Current holding values are estimated using latest close * shares.
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "yfinance is required. Install with: pip install yfinance pandas numpy"
    ) from exc


TICKER_RE = re.compile(r"^[A-Z0-9.-]{1,10}$")
DEFAULT_LOOKBACK_DAYS = 420  # enough for 12-1 momentum and FIP


@dataclass
class SelectedETF:
    ticker: str
    name: str
    momentum_12_1: float
    fip: float
    latest_price: float
    target_weight: float
    rationale: str


def parse_universe_file(path: Path) -> Tuple[Dict[str, str], List[str]]:
    """Parse WealthfrontETFs.txt, which alternates fund names and tickers."""
    raw_lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    lines = [line for line in raw_lines if line]

    name_by_ticker: Dict[str, str] = {}
    tickers: List[str] = []
    pending_name: str | None = None

    for line in lines:
        if TICKER_RE.fullmatch(line) and line.upper() == line:
            ticker = line.strip()
            if ticker not in name_by_ticker:
                name_by_ticker[ticker] = pending_name or ticker
                tickers.append(ticker)
            pending_name = None
        else:
            pending_name = line

    if "SGOV" not in name_by_ticker:
        name_by_ticker["SGOV"] = "iShares 0-3 Month Treasury Bond ETF"
        tickers.append("SGOV")

    return name_by_ticker, sorted(set(tickers))


def read_holdings(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"ticker", "shares"}
    missing = required - set(df.columns.str.lower())
    if missing:
        raise ValueError("holdings.csv must contain columns: ticker,shares")

    # Normalize column names in case of case differences.
    cols = {c: c.lower() for c in df.columns}
    df = df.rename(columns=cols)
    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()
    df["shares"] = pd.to_numeric(df["shares"], errors="coerce").fillna(0.0)
    return df.groupby("ticker", as_index=False)["shares"].sum()


def download_prices(tickers: List[str], period: str = "2y") -> pd.DataFrame:
    data = yf.download(
        tickers=tickers,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=True,
        group_by="ticker",
    )
    if data.empty:
        raise RuntimeError("No price data downloaded. Check internet connection and tickers.")

    if isinstance(data.columns, pd.MultiIndex):
        closes = {}
        for ticker in tickers:
            if ticker in data.columns.get_level_values(0):
                try:
                    closes[ticker] = data[ticker]["Close"]
                except Exception:
                    continue
        price_df = pd.DataFrame(closes)
    else:
        # Single ticker case
        price_df = pd.DataFrame({tickers[0]: data["Close"]})

    price_df = price_df.sort_index().ffill().dropna(how="all")
    return price_df


def total_return_skip_recent_month(series: pd.Series, month_days: int = 21, year_days: int = 252) -> float:
    """12-month total return skipping the most recent month: t-252 to t-21."""
    s = series.dropna()
    if len(s) < year_days + 1:
        return np.nan
    end_idx = len(s) - 1 - month_days
    start_idx = len(s) - 1 - year_days
    if start_idx < 0 or end_idx <= start_idx:
        return np.nan
    start_price = s.iloc[start_idx]
    end_price = s.iloc[end_idx]
    if start_price <= 0 or end_price <= 0:
        return np.nan
    return end_price / start_price - 1.0


def fip_score(series: pd.Series, lookback_days: int = 252) -> float:
    """Frog-in-the-Pan score from the book. More negative is better."""
    s = series.dropna()
    if len(s) < lookback_days + 1:
        return np.nan
    window = s.iloc[-(lookback_days + 1):]
    rets = window.pct_change().dropna()
    if rets.empty:
        return np.nan
    past_return = window.iloc[-1] / window.iloc[0] - 1.0
    sign = 1.0 if past_return >= 0 else -1.0
    pct_negative = float((rets < 0).mean())
    pct_positive = float((rets > 0).mean())
    return sign * (pct_negative - pct_positive)


def regime_is_risk_on(price_df: pd.DataFrame, market_ticker: str = "SPY", cash_ticker: str = "SGOV") -> bool:
    if market_ticker not in price_df.columns:
        raise ValueError(f"{market_ticker} is required in the universe/prices for regime filter.")
    if cash_ticker not in price_df.columns:
        raise ValueError(f"{cash_ticker} is required in the universe/prices for cash sleeve.")

    market_ret = total_return_skip_recent_month(price_df[market_ticker], month_days=0, year_days=252)
    cash_ret = total_return_skip_recent_month(price_df[cash_ticker], month_days=0, year_days=252)
    if math.isnan(market_ret) or math.isnan(cash_ret):
        return False
    return market_ret > cash_ret


def compute_scores(price_df: pd.DataFrame, universe: List[str], cash_ticker: str = "SGOV") -> pd.DataFrame:
    rows = []
    for ticker in universe:
        if ticker == cash_ticker:
            continue
        series = price_df.get(ticker)
        if series is None or series.dropna().shape[0] < 300:
            continue
        mom = total_return_skip_recent_month(series, month_days=21, year_days=252)
        fip = fip_score(series, lookback_days=252)
        latest = float(series.dropna().iloc[-1])
        rows.append({
            "ticker": ticker,
            "momentum_12_1": mom,
            "fip": fip,
            "latest_price": latest,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No ETFs had enough data to compute scores.")

    df = df.dropna(subset=["momentum_12_1", "fip", "latest_price"])
    df = df[df["momentum_12_1"] > 0].copy()
    if df.empty:
        return df

    # Rank by momentum first, then by smoother path quality (more negative FIP is better).
    df["mom_rank"] = df["momentum_12_1"].rank(ascending=False, method="first")
    df["fip_rank"] = df["fip"].rank(ascending=True, method="first")
    df["composite_rank"] = df["mom_rank"] + 0.5 * df["fip_rank"]
    df = df.sort_values(["composite_rank", "momentum_12_1", "fip"], ascending=[True, False, True])
    return df.reset_index(drop=True)


def build_target_weights(
    scores: pd.DataFrame,
    name_by_ticker: Dict[str, str],
    max_per_etf: float = 0.20,
    desired_positions: int = 5,
    cash_ticker: str = "SGOV",
) -> List[SelectedETF]:
    """Select up to desired_positions and allocate equally with cap. Residual goes to SGOV later."""
    if scores.empty:
        return []

    count = min(desired_positions, len(scores), int(math.floor(1.0 / max_per_etf)))
    selected = scores.head(count).copy()

    # Equal-weight among selected positions, subject to cap.
    per_weight = min(max_per_etf, 1.0 / count)

    results: List[SelectedETF] = []
    for _, row in selected.iterrows():
        ticker = str(row["ticker"])
        momentum = float(row["momentum_12_1"])
        fip = float(row["fip"])
        latest_price = float(row["latest_price"])
        rationale = (
            f"Selected because it passed the positive 12-1 momentum screen "
            f"({momentum:.2%}) and ranked well on FIP quality ({fip:.3f}); "
            f"more negative FIP indicates a smoother, higher-quality trend."
        )
        results.append(
            SelectedETF(
                ticker=ticker,
                name=name_by_ticker.get(ticker, ticker),
                momentum_12_1=momentum,
                fip=fip,
                latest_price=latest_price,
                target_weight=per_weight,
                rationale=rationale,
            )
        )

    return results


def current_weights(holdings: pd.DataFrame, latest_prices: Dict[str, float]) -> pd.DataFrame:
    df = holdings.copy()
    df["latest_price"] = df["ticker"].map(latest_prices).fillna(0.0)
    df["market_value"] = df["shares"] * df["latest_price"]
    total = df["market_value"] .sum()
    df["current_weight"] = np.where(total > 0, df["market_value"] / total, 0.0)
    return df


def format_pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def print_report(
    holdings: pd.DataFrame,
    latest_prices: Dict[str, float],
    selections: List[SelectedETF],
    risk_on: bool,
    cash_ticker: str,
    name_by_ticker: Dict[str, str],
) -> None:
    current = current_weights(holdings, latest_prices)
    current_weight_map = dict(zip(current["ticker"], current["current_weight"]))

    target_map: Dict[str, float] = {}
    rationale_map: Dict[str, str] = {}

    if risk_on and selections:
        for sel in selections:
            target_map[sel.ticker] = sel.target_weight
            rationale_map[sel.ticker] = sel.rationale
        residual = 1.0 - sum(target_map.values())
        target_map[cash_ticker] = max(0.0, residual)
        rationale_map[cash_ticker] = (
            "Residual allocation held in SGOV as cash ballast so target weights sum to 100%."
        )
    else:
        target_map[cash_ticker] = 1.0
        rationale_map[cash_ticker] = (
            "Risk-off regime: SPY did not beat SGOV over the trailing 12 months, so the model parks capital in SGOV."
        )

    # Make sure weights sum to 100% exactly after rounding noise.
    total_target = sum(target_map.values())
    if total_target <= 0:
        target_map[cash_ticker] = 1.0
        total_target = 1.0
    for k in list(target_map.keys()):
        target_map[k] = target_map[k] / total_target

    all_tickers = sorted(set(current_weight_map) | set(target_map))
    rows = []
    for ticker in all_tickers:
        cw = current_weight_map.get(ticker, 0.0)
        tw = target_map.get(ticker, 0.0)
        rows.append({
            "ticker": ticker,
            "name": name_by_ticker.get(ticker, ticker),
            "current_weight": cw,
            "target_weight": tw,
            "allocation_change": tw - cw,
        })

    out = pd.DataFrame(rows).sort_values(["target_weight", "current_weight"], ascending=False)

    print("\n=== QUANTITATIVE MOMENTUM ETF ALLOCATION REPORT ===")
    print(f"Regime: {'RISK-ON' if risk_on else 'RISK-OFF'}")
    print("\nTarget Portfolio:")
    display = out.copy()
    for col in ["current_weight", "target_weight", "allocation_change"]:
        display[col] = display[col].map(format_pct)
    print(display.to_string(index=False))

    print("\nRationale for Selected Target ETFs:")
    for ticker, weight in sorted(target_map.items(), key=lambda x: x[1], reverse=True):
        print(f"- {ticker} ({format_pct(weight)}): {rationale_map[ticker]}")

    print("\nSummary:")
    print(f"- Current holdings file tickers: {', '.join(sorted(holdings['ticker'].tolist()))}")
    print(f"- Target allocation count (excluding SGOV if zero): {sum(1 for t, w in target_map.items() if w > 0 and t != cash_ticker)}")
    print(f"- Total target weight: {format_pct(sum(target_map.values()))}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Wealthfront Quantitative Momentum allocator")
    parser.add_argument("--universe", default="WealthfrontETFs.txt", help="Path to Wealthfront ETF universe file")
    parser.add_argument("--holdings", default="holdings.csv", help="Path to current holdings file")
    parser.add_argument("--top-k", type=int, default=5, help="Number of ETFs to hold in risk-on mode")
    parser.add_argument("--max-allocation", type=float, default=0.20, help="Max allocation per ETF except SGOV")
    parser.add_argument("--cash-ticker", default="SGOV", help="Ticker used as cash sleeve")
    parser.add_argument("--market-ticker", default="SPY", help="Ticker used for regime filter")
    args = parser.parse_args()

    universe_path = Path(args.universe)
    holdings_path = Path(args.holdings)

    if not universe_path.exists():
        raise SystemExit(f"Universe file not found: {universe_path}")
    if not holdings_path.exists():
        raise SystemExit(f"Holdings file not found: {holdings_path}")
    if args.max_allocation <= 0 or args.max_allocation > 1:
        raise SystemExit("--max-allocation must be between 0 and 1.")

    name_by_ticker, universe = parse_universe_file(universe_path)
    holdings = read_holdings(holdings_path)

    # Only keep current holdings that belong to the declared universe.
    holdings = holdings[holdings["ticker"].isin(universe)].copy()

    required = {args.cash_ticker, args.market_ticker}
    missing_required = required - set(universe)
    if missing_required:
        raise SystemExit(f"Required tickers missing from universe file: {sorted(missing_required)}")

    price_tickers = sorted(set(universe) | set(holdings["ticker"]) | required)
    prices = download_prices(price_tickers, period="2y")

    latest_prices = {
        ticker: float(prices[ticker].dropna().iloc[-1])
        for ticker in prices.columns
        if not prices[ticker].dropna().empty
    }

    risk_on = regime_is_risk_on(prices, market_ticker=args.market_ticker, cash_ticker=args.cash_ticker)
    scores = compute_scores(prices, universe, cash_ticker=args.cash_ticker)
    selections = build_target_weights(
        scores=scores,
        name_by_ticker=name_by_ticker,
        max_per_etf=args.max_allocation,
        desired_positions=args.top_k,
        cash_ticker=args.cash_ticker,
    )
    print_report(
        holdings=holdings,
        latest_prices=latest_prices,
        selections=selections,
        risk_on=risk_on,
        cash_ticker=args.cash_ticker,
        name_by_ticker=name_by_ticker,
    )


if __name__ == "__main__":
    main()
