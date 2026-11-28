import math

from backend.market_data.indicators import add_indicators


MIN_CANDLES = 220


def _number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def analyse_timeframe(candles, timeframe):
    """
    Describe completed-candle market context.
    This is NOT a trade signal or a probability model.
    """
    required = {"open", "high", "low", "close"}
    if candles is None or not required.issubset(candles.columns):
        return {
            "timeframe": timeframe,
            "status": "INVALID_DATA",
            "reason": "Required OHLC candle fields are missing.",
        }

    if len(candles) < MIN_CANDLES:
        return {
            "timeframe": timeframe,
            "status": "INSUFFICIENT_DATA",
            "candles_available": len(candles),
            "candles_required": MIN_CANDLES,
            "reason": "More completed candles are required for EMA 200.",
        }

    data = add_indicators(candles.copy())
    current = data.iloc[-1]
    previous = data.iloc[-2]

    values = {
        name: _number(current[name])
        for name in (
            "close", "ema_20", "ema_50", "ema_200",
            "rsi_14", "atr_14", "adx",
        )
    }

    if any(value is None for value in values.values()):
        return {
            "timeframe": timeframe,
            "status": "INDICATORS_UNAVAILABLE",
            "reason": "One or more indicators could not be calculated.",
        }

    close = values["close"]
    ema20 = values["ema_20"]
    ema50 = values["ema_50"]
    ema200 = values["ema_200"]

    if close > ema20 > ema50 > ema200:
        bias = "BULLISH"
        reason = "Price is above EMA 20, 50 and 200, with bullish EMA alignment."
    elif close < ema20 < ema50 < ema200:
        bias = "BEARISH"
        reason = "Price is below EMA 20, 50 and 200, with bearish EMA alignment."
    else:
        bias = "MIXED"
        reason = "Price and EMA alignment do not show a clear directional structure."

    # Only use swings confirmed before the current decision candle.
    prior = data.iloc[:-1]
    confirmed_highs = prior["swing_high"].dropna()
    confirmed_lows = prior["swing_low"].dropna()

    last_swing_high = (
        _number(confirmed_highs.iloc[-1])
        if not confirmed_highs.empty else None
    )
    last_swing_low = (
        _number(confirmed_lows.iloc[-1])
        if not confirmed_lows.empty else None
    )

    candle_time = None
    if "time" in current.index:
        raw_time = current["time"]
        candle_time = (
            raw_time.isoformat()
            if hasattr(raw_time, "isoformat")
            else str(raw_time)
        )

    return {
        "timeframe": timeframe,
        "status": "READY",
        "candle_time": candle_time,
        "close": close,
        "bias": bias,
        "bias_reason": reason,
        "indicators": {
            "ema_20": ema20,
            "ema_50": ema50,
            "ema_200": ema200,
            "rsi_14": values["rsi_14"],
            "atr_14": values["atr_14"],
            "adx": values["adx"],
        },
        "confirmed_levels": {
            "last_swing_high": last_swing_high,
            "last_swing_low": last_swing_low,
        },
        "trade_signal": "NONE",
        "probability": None,
    }
