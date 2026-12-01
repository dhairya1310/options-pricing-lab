"""
Tests for the scheduled pull decision in src/data_pull.py.

No network here: we swap Yahoo (last_session) and the clock for fixed values,
then check the job does the right thing in each case that has bitten us.
"""

import pandas as pd
import pytest

import src.data_pull as dp

# Monday Nov 30, 2026: a normal session, 4 PM ET close = 21:00 UTC
MON_CLOSE = pd.Timestamp("2026-11-30 21:00", tz="UTC")
# Friday Nov 27, 2026: half day, 1 PM ET close = 18:00 UTC
FRI_HALF_CLOSE = pd.Timestamp("2026-11-27 18:00", tz="UTC")


@pytest.fixture
def setup(monkeypatch, tmp_path):
    """Point RAW_DIR at an empty folder and let each test set the session and clock."""
    monkeypatch.setattr(dp, "RAW_DIR", tmp_path)

    def run(close, early, now, saved=()):
        for name in saved:
            (tmp_path / name).touch()
        monkeypatch.setattr(dp, "last_session", lambda: (close, early))
        return dp.plan_scheduled_pull(now)[0]

    return run


def test_normal_evening_run_pulls(setup):
    # 5:47 PM ET on Monday
    assert setup(MON_CLOSE, False, pd.Timestamp("2026-11-30 22:47", tz="UTC")) == "pull"


def test_late_run_after_midnight_still_pulls(setup):
    # GitHub started the job at 4:59 AM ET on Tuesday. This is exactly the run
    # that used to skip and lose Monday's session.
    assert setup(MON_CLOSE, False, pd.Timestamp("2026-12-01 09:59", tz="UTC")) == "pull"


def test_second_run_sees_the_saved_session(setup):
    saved = ["SPY_20261201_013000.parquet"]  # 8:30 PM ET Monday
    assert setup(MON_CLOSE, False, pd.Timestamp("2026-12-01 03:00", tz="UTC"), saved) == "done"


def test_late_stamped_file_counts_as_saved(setup):
    # A late run stamps its file at the close plus 15 minutes
    saved = ["SPY_20261130_211500.parquet"]
    assert setup(MON_CLOSE, False, pd.Timestamp("2026-12-01 11:00", tz="UTC"), saved) == "done"


def test_previous_session_file_does_not_count(setup):
    # Friday's file must not stop Monday's pull
    saved = ["SPY_20261128_032316.parquet"]
    assert setup(MON_CLOSE, False, pd.Timestamp("2026-11-30 22:47", tz="UTC"), saved) == "pull"


def test_waits_while_market_is_open(setup):
    # 3:50 PM ET, before the close
    assert setup(MON_CLOSE, False, pd.Timestamp("2026-11-30 20:50", tz="UTC")) == "market_open"


def test_waits_for_spy_options_to_stop(setup):
    # 4:10 PM ET: stocks closed, SPY options still trade until 4:15
    assert setup(MON_CLOSE, False, pd.Timestamp("2026-11-30 21:10", tz="UTC")) == "market_open"


def test_half_day_is_skipped(setup):
    assert setup(FRI_HALF_CLOSE, True, pd.Timestamp("2026-11-28 03:00", tz="UTC")) == "early_close"


def test_weekend_run_does_not_duplicate_friday(setup):
    # Saturday noon, Friday already saved on Friday evening
    fri_close = pd.Timestamp("2026-11-20 21:00", tz="UTC")
    saved = ["SPY_20261121_023609.parquet"]
    assert setup(fri_close, False, pd.Timestamp("2026-11-21 17:00", tz="UTC"), saved) == "done"


class FakeSPY:
    """Stands in for yf.Ticker("SPY") with daily and 30 minute bars for one day."""

    def __init__(self, day, last_bar_start):
        self.day, self.last_bar_start = day, last_bar_start

    def history(self, period, interval="1d"):
        if interval == "1d":
            # A real bar for the session, plus the empty pre market row for the
            # next day that Yahoo sometimes shows. It must be ignored.
            idx = pd.DatetimeIndex([pd.Timestamp(self.day, tz="America/New_York"),
                                    pd.Timestamp(self.day, tz="America/New_York") + pd.Timedelta(days=1)])
            return pd.DataFrame({"Close": 1.0, "Volume": [5e7, 0]}, index=idx)
        else:
            idx = pd.date_range(f"{self.day} 09:30", f"{self.day} {self.last_bar_start}",
                                freq="30min", tz="America/New_York")
        return pd.DataFrame({"Close": 1.0, "Volume": 1e6}, index=idx)


@pytest.mark.parametrize("last_bar, expected_close_utc, early", [
    ("15:30", "2026-11-30 21:00", False),   # normal day, last bar 3:30 to 4:00 PM
    ("12:30", "2026-11-30 18:00", True),    # half day, last bar 12:30 to 1:00 PM
])
def test_last_session_reads_the_close(monkeypatch, last_bar, expected_close_utc, early):
    monkeypatch.setattr(dp.yf, "Ticker", lambda symbol: FakeSPY("2026-11-30", last_bar))
    close, is_early = dp.last_session()
    assert close == pd.Timestamp(expected_close_utc, tz="UTC")
    assert is_early is early
