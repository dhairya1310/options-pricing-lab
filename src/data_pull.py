"""
Step 1: pull option chains from Yahoo Finance and save each pull as a Parquet snapshot.

Run from the project root:
    python -m src.data_pull
    python -m src.data_pull --tickers SPY AAPL
    python -m src.data_pull --strict --skip-if-closed --skip-if-done   (what the daily GitHub job runs)

Every snapshot goes to data/raw/<TICKER>_<UTC timestamp>.parquet so we can
rebuild any past surface later. Nothing gets saved if a hard sanity check fails.
"""

import argparse
import logging
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

TICKERS = ["SPY", "AAPL", "NVDA", "TSLA", "JPM"]
RAW_DIR = Path("data/raw")
LOG_DIR = Path("logs")
NY = ZoneInfo("America/New_York")

log = logging.getLogger("data_pull")

# yfinance has not caught up with pandas 3 yet and floods the terminal with
# deprecation notices. They do not affect our data, so we hide them.
warnings.filterwarnings("ignore", module="yfinance")


def setup_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(LOG_DIR / f"data_pull_{stamp}.log"),
            logging.StreamHandler(),
        ],
    )


def get_spot(tk: yf.Ticker, use_close: bool = False) -> float:
    """
    Latest traded price. fast_info is our main source because after the close
    Yahoo sometimes returns today's history row with NaN prices.
    We cross-check it against the last valid close so a bad quote gets caught.

    use_close is for late runs. From 4 AM fast_info starts showing pre market
    trades, which have nothing to do with yesterday's closing option quotes,
    so a late run takes the official close instead.
    """
    closes = tk.history(period="5d")["Close"].dropna()
    if closes.empty:
        raise ValueError("no valid closing prices in the last 5 days")
    last_close = float(closes.iloc[-1])
    if use_close:
        return last_close

    try:
        spot = float(tk.fast_info.last_price)
    except Exception:
        spot = float("nan")

    if pd.isna(spot) or spot <= 0:
        log.warning("fast_info gave no usable price, falling back to last close %.2f", last_close)
        return last_close

    # A one day move above 15% is rare enough that we want a human to look at it
    move = abs(spot / last_close - 1)
    if move > 0.15:
        raise ValueError(f"spot {spot:.2f} is {move:.0%} away from last close {last_close:.2f}")
    return spot


def get_dividend_yield(tk: yf.Ticker, spot: float) -> float:
    """
    Trailing 12 month dividend yield, worked out from actual payments.
    Yahoo's own dividendYield field changed units in 2025 (percent vs decimal),
    so we compute it ourselves to avoid a silent 100x error.
    """
    divs = tk.dividends
    if divs.empty:
        return 0.0
    cutoff = pd.Timestamp.now(tz=divs.index.tz) - pd.Timedelta(days=365)
    return float(divs[divs.index >= cutoff].sum() / spot)


def pull_chain(ticker: str, session_close: pd.Timestamp | None = None) -> pd.DataFrame:
    """
    session_close is given on scheduled runs. Option quotes freeze at the
    close, so the snapshot is stamped with the close time, not the moment we
    happened to run. Otherwise a run GitHub delayed to 5 AM would shave 13
    hours off every expiry and the app would show the wrong "as of" time.
    """
    pulled_at = datetime.now(timezone.utc)
    late = session_close is not None and pulled_at > session_close + pd.Timedelta(hours=6)
    tk = yf.Ticker(ticker)
    spot = get_spot(tk, use_close=late)
    q = get_dividend_yield(tk, spot)
    expiries = tk.options
    if not expiries:
        raise ValueError("Yahoo returned no expiry dates")

    if late:
        # A late run: stamp it at the close (plus the 15 minutes SPY options
        # keep trading) so T and the "as of" label describe the real quotes.
        log.info("%s: late run, stamping the snapshot at the session close", ticker)
        pulled_at = (session_close + pd.Timedelta(minutes=15)).to_pydatetime()
    frames = []
    for exp in expiries:
        chain = tk.option_chain(exp)
        for side, df in (("call", chain.calls), ("put", chain.puts)):
            if df.empty:
                continue
            df = df.copy()
            df["option_type"] = side
            df["expiry"] = pd.Timestamp(exp)
            frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    out["ticker"] = ticker
    out["spot"] = spot
    out["div_yield"] = q
    out["pulled_at_utc"] = pulled_at
    log.info("%s: spot=%.2f, div_yield=%.4f, %d expiries, %d contracts",
             ticker, spot, q, len(expiries), len(out))
    return out


def sanity_check(df: pd.DataFrame, ticker: str) -> None:
    """
    Hard failures raise and block the save. Soft issues only warn,
    because real market data is messy and Step 2 cleans most of it.
    """
    # Hard checks: if any of these fail, the data is unusable
    assert not df.empty, f"{ticker}: chain is empty"
    assert (df["spot"] > 0).all(), f"{ticker}: spot price is not positive"
    assert (df["strike"] > 0).all(), f"{ticker}: found a non positive strike"
    assert set(df["option_type"]) == {"call", "put"}, f"{ticker}: missing calls or puts"
    assert not df["contractSymbol"].duplicated().any(), f"{ticker}: duplicate contracts"
    assert df["div_yield"].between(0, 0.15).all(), f"{ticker}: dividend yield looks wrong"
    # Compare with the session date, not today: a late run at 5 AM on Tuesday
    # can still list options that expired at Monday's close
    session_day = pd.Timestamp(df["pulled_at_utc"].iloc[0]).tz_convert(NY).tz_localize(None).normalize()
    assert (df["expiry"] >= session_day).all(), f"{ticker}: found an expiry in the past"

    # Soft checks: worth knowing, not worth stopping for
    both = (df["bid"] > 0) & (df["ask"] > 0)
    crossed = (df.loc[both, "bid"] > df.loc[both, "ask"]).sum()
    if crossed:
        log.warning("%s: %d contracts have bid above ask", ticker, crossed)

    zero_bid_share = (df["bid"] == 0).mean()
    if zero_bid_share > 0.5:
        log.warning("%s: %.0f%% of contracts show a zero bid. Yahoo often blanks "
                    "quotes outside market hours. Re-pull on a weekday afternoon.",
                    ticker, zero_bid_share * 100)

    spot = df["spot"].iloc[0]
    odd = ~df["strike"].between(0.05 * spot, 20 * spot)
    if odd.any():
        log.warning("%s: %d strikes sit far outside a normal range", ticker, odd.sum())

    log.info("%s: sanity checks passed (zero bid share %.0f%%)", ticker, zero_bid_share * 100)


def save_snapshot(df: pd.DataFrame, ticker: str) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stamp = df["pulled_at_utc"].iloc[0].strftime("%Y%m%d_%H%M%S")
    path = RAW_DIR / f"{ticker}_{stamp}.parquet"
    df.to_parquet(path, index=False)

    # Read it back and make sure nothing got lost on the way to disk
    check = pd.read_parquet(path)
    assert len(check) == len(df), f"{ticker}: row count changed after saving"
    return path



def last_session() -> tuple[pd.Timestamp, bool]:
    """
    Close time (UTC) of the latest US trading session, and whether that
    session closed early. We read it off SPY's bars, so weekends and
    holidays take care of themselves: they simply have no bar.

    Early closes (the day after Thanksgiving, Christmas Eve) end at 1 PM.
    We spot them from the 30 minute bars rather than a hard coded calendar.
    """
    spy = yf.Ticker("SPY")
    daily = spy.history(period="5d")
    # Before the open Yahoo can already show an empty row for today. Only a
    # bar with real volume means a session actually happened.
    if "Volume" in daily:
        daily = daily[daily["Volume"] > 0]
    if daily.empty:
        raise ValueError("no SPY history came back, cannot tell when the market last traded")
    day = daily.index[-1].tz_convert(NY).date()

    close = pd.Timestamp(datetime(day.year, day.month, day.day, 16, 0), tz=NY)
    try:
        bars = spy.history(period="5d", interval="30m")
        bars = bars[bars.index.tz_convert(NY).date == day]
        if not bars.empty:
            last_bar_end = bars.index[-1].tz_convert(NY) + pd.Timedelta(minutes=30)
            if last_bar_end <= close - pd.Timedelta(hours=1):
                close = last_bar_end
    except Exception as e:
        log.warning("could not read intraday bars (%s), assuming a normal 4 PM close", e)
    return close.tz_convert("UTC"), close.hour < 16


def session_already_saved(close_utc: pd.Timestamp) -> bool:
    """
    True if data/raw already holds a SPY snapshot taken after this session's
    close. File names carry the UTC time, for example SPY_20261027_013000.parquet.
    """
    for f in RAW_DIR.glob("SPY_*.parquet"):
        try:
            stamp = pd.Timestamp(datetime.strptime(f.stem[4:], "%Y%m%d_%H%M%S"), tz="UTC")
        except ValueError:
            continue  # not one of our snapshot files
        if stamp >= close_utc:
            return True
    return False


def plan_scheduled_pull(now: pd.Timestamp | None = None) -> tuple[str, pd.Timestamp]:
    """
    Decide what a scheduled run should do. Returns (action, session close).

    GitHub often starts our evening jobs hours late, sometimes after midnight.
    The old rule ("did the market trade today?") then looked at the new day,
    found no bar yet and skipped, and the whole session was lost. That is how
    November 23 and November 30 went missing.

    The fix: aim at the latest session that has closed, not at today's date.
    Until the next open, Yahoo still shows that session's closing option
    quotes, so a 5 AM run captures the same data a 6 PM run would have.
    """
    close_utc, early = last_session()
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    # Yahoo creates today's bar at the open. Until 15 minutes after the close
    # (SPY options trade until 4:15 PM) the market is still live: wait.
    if now < close_utc + pd.Timedelta(minutes=15):
        return "market_open", close_utc
    if session_already_saved(close_utc):
        return "done", close_utc
    if early:
        # Half days: stocks and options stop at 1 PM, but Yahoo's closing
        # quotes on those days are a patchwork taken at different moments.
        # On November 27, 2026 only 1,137 call/put pairs survived cleaning
        # (a normal day has 2,600 to 3,100) and 30 of them broke the no
        # arbitrage range, against 0 to 4 on the 15 full days before it. The app keeps the
        # previous full session instead of showing quotes we cannot trust.
        return "early_close", close_utc
    return "pull", close_utc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", nargs="+", default=TICKERS)
    parser.add_argument("--strict", action="store_true",
                        help="exit with an error if any ticker fails, so the scheduled job shows red")
    parser.add_argument("--skip-if-closed", action="store_true",
                        help="aim at the latest closed session, skip half days and wait while the market is open")
    parser.add_argument("--skip-if-done", action="store_true",
                        help="do nothing if that session is already saved")
    args = parser.parse_args()

    setup_logging()
    session_close = None
    if args.skip_if_closed or args.skip_if_done:
        action, session_close = plan_scheduled_pull()
        when = session_close.tz_convert(NY).strftime("%a %b %d %I:%M %p ET")
        messages = {
            "market_open": f"The market is still open (closes {when}). Nothing to pull yet.",
            "done": f"The session that closed {when} is already saved. Nothing to pull.",
            "early_close": f"The session that closed {when} was a half day. Keeping the previous full session.",
        }
        if action != "pull":
            log.info(messages[action])
            return
        log.info("Pulling the session that closed %s", when)

    summary = []
    for ticker in args.tickers:
        try:
            df = pull_chain(ticker, session_close)
            sanity_check(df, ticker)
            path = save_snapshot(df, ticker)
            summary.append({
                "ticker": ticker,
                "spot": round(df["spot"].iloc[0], 2),
                "div_yield": round(df["div_yield"].iloc[0], 4),
                "expiries": df["expiry"].nunique(),
                "contracts": len(df),
                "zero_bid_pct": round((df["bid"] == 0).mean() * 100, 1),
                "file": path.name,
            })
        except Exception as e:
            log.error("%s FAILED: %s", ticker, e)
            summary.append({"ticker": ticker, "file": f"FAILED: {e}"})

    print("\n=== Pull summary ===")
    print(pd.DataFrame(summary).to_string(index=False))

    failed = [s["ticker"] for s in summary if str(s["file"]).startswith("FAILED")]
    if failed and args.strict:
        log.error("Failed tickers: %s", ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
