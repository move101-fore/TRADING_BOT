import numpy as np
import pandas as pd
import pytest

from backend.engine.market_analysis import (
    analyze_market, analyze_timeframe, check_freshness, market_closed,
)

NOW = pd.Timestamp("2026-11-25 12:30", tz="UTC")     # a Wednesday, market open


def make_df(closes, timeframe="H1", end=None):
    step = pd.Timedelta(hours=1 if timeframe == "H1" else 4)
    n = len(closes)
    end = end if end is not None else NOW.floor(step) - step
    times = pd.date_range(end=end, periods=n, freq=step)
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame({"time": times, "open": closes, "high": closes + 0.2,
                         "low": closes - 0.2, "close": closes})


def wave(n, slope, amp=1.0, period=20):
    i = np.arange(n)
    return 100 + slope * i + amp * np.sin(2 * np.pi * i / period)


def test_uptrend_is_bullish_and_explained():
    r = analyze_timeframe(make_df(wave(400, 0.15)), "H1", NOW)
    assert r["ready"] and r["direction"] == "bullish"
    assert r["score"] >= 4
    assert len(r["votes"]) == 6 and all(v["reason"] for v in r["votes"])
    ind = r["indicators"]
    assert ind["ema_20"] > ind["ema_50"] > ind["ema_200"]
    assert r["levels"]["swing_high"] and r["levels"]["swing_low"]


def test_downtrend_is_bearish():
    r = analyze_timeframe(make_df(wave(400, -0.15)), "H1", NOW)
    assert r["direction"] == "bearish" and r["score"] <= -4


def test_flat_market_is_mixed():
    r = analyze_timeframe(make_df(wave(402, 0.0)), "H1", NOW)
    assert r["direction"] == "mixed"


def test_swings_are_confirmed_after_three_bars():
    r = analyze_timeframe(make_df(wave(400, 0.15)), "H1", NOW)
    sh = r["levels"]["swing_high"]
    gap = pd.Timestamp(sh["confirmed_time"]) - pd.Timestamp(sh["swing_time"])
    assert gap == pd.Timedelta(hours=3)


def test_too_little_data_is_not_ready():
    r = analyze_timeframe(make_df(wave(100, 0.1)), "H1", NOW)
    assert not r["ready"] and r["direction"] == "unavailable"


def test_missing_data_is_not_ready():
    assert analyze_timeframe(None, "H4", NOW)["ready"] is False


def test_stale_data_is_not_ready():
    old_end = NOW - pd.Timedelta(hours=10)
    r = analyze_timeframe(wave(400, 0.15), "H1", NOW) if False else analyze_timeframe(
        make_df(wave(400, 0.15), end=old_end), "H1", NOW
    )
    assert r["freshness"]["status"] == "stale" and not r["ready"]
    assert "WARNING" in r["explanation"]


def test_freshness_fresh_and_weekend():
    fresh = check_freshness(NOW.floor("1h") - pd.Timedelta(hours=1), "H1", NOW)
    assert fresh["status"] == "fresh" and fresh["ready"] and fresh["lag_bars"] == 0
    sat = pd.Timestamp("2026-11-28 10:00", tz="UTC")
    assert market_closed(sat)
    friday_last = pd.Timestamp("2026-11-27 21:00", tz="UTC")
    closed = check_freshness(friday_last, "H1", sat)
    assert closed["status"] == "market_closed" and closed["ready"]


def test_combined_agreement_and_conflict():
    up, down = wave(400, 0.15), wave(400, -0.15)
    both = analyze_market("EURUSD", make_df(up), make_df(up, "H4"), NOW)
    assert both["direction"] == "bullish" and both["ready"]
    conflict = analyze_market("EURUSD", make_df(down), make_df(up, "H4"), NOW)
    assert conflict["direction"] == "mixed" and "conflict" in conflict["explanation"]
    missing = analyze_market("EURUSD", make_df(up), None, NOW)
    assert missing["direction"] == "unavailable" and not missing["ready"]


def test_api_endpoint(monkeypatch):
    from fastapi.testclient import TestClient
    from backend.api import market
    from backend.main import app

    up = wave(400, 0.15)
    monkeypatch.setattr(market, "_load", lambda s, tf: make_df(up, tf))
    client = TestClient(app)
    assert client.get("/market/NOPE/analysis").status_code == 404
    body = client.get("/market/eurusd/analysis").json()
    assert body["symbol"] == "EURUSD" and set(body["timeframes"]) == {"H1", "H4"}
