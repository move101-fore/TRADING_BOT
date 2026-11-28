from threading import RLock

from fastapi import APIRouter, HTTPException, Query

from backend import config
from backend.market_data import mt5_connector as mt5c
from backend.market_data.live_context import analyse_timeframe


router = APIRouter(tags=["Market Data"])

# MT5's Python API is shared and synchronous. Serialize access.
mt5_lock = RLock()

SUPPORTED_TIMEFRAMES = ("M15", "H1", "H4", "D1")


@router.get("/status")
def market_status():
    """Check the verified MT5 connection and account information."""
    with mt5_lock:
        try:
            account = mt5c.ensure_connected()
        except mt5c.MT5Error as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "status": "disconnected",
                    "error": str(exc),
                },
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                },
            ) from exc

    return {
        "status": "connected",
        "mode": config.EXECUTION_MODE,
        "server": getattr(account, "server", None),
        "currency": getattr(account, "currency", None),
        "balance": float(account.balance),
        "equity": float(account.equity),
    }


@router.get("/symbols")
def market_symbols():
    """Return the symbols configured for this broker."""
    symbols = sorted(config.SYMBOLS.keys())

    return {
        "count": len(symbols),
        "symbols": symbols,
    }


@router.get("/candles/{symbol}")
def market_candles(
    symbol: str,
    timeframe: str = Query(default="H1"),
    count: int = Query(default=300, ge=50, le=2000),
):
    """Return validated, completed MT5 candles for a configured symbol."""

    symbol = symbol.strip().upper()
    timeframe = timeframe.strip().upper()

    if symbol not in config.SYMBOLS:
        raise HTTPException(
            status_code=404,
            detail=f"Unsupported symbol: {symbol}",
        )

    if timeframe not in SUPPORTED_TIMEFRAMES:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "Unsupported timeframe",
                "supported": list(SUPPORTED_TIMEFRAMES),
            },
        )

    with mt5_lock:
        try:
            df = mt5c.get_candles(
                symbol=symbol,
                timeframe=timeframe,
                count=count,
            )
        except mt5c.MT5Error as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "error": "Market data unavailable",
                    "message": str(exc),
                },
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail={
                    "error": "Unexpected market-data error",
                    "message": f"{type(exc).__name__}: {exc}",
                },
            ) from exc

    candles = []

    for row in df.to_dict(orient="records"):
        candle = {
            "time": row["time"].isoformat(),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
        }

        if "tick_volume" in row:
            candle["tick_volume"] = int(row["tick_volume"])

        if "spread" in row:
            candle["spread"] = int(row["spread"])

        candles.append(candle)

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "count": len(candles),
        "candle_status": "completed",
        "timestamp_timezone": "UTC",
        "last_candle_time": candles[-1]["time"] if candles else None,
        "candles": candles,
    }


@router.get("/analysis/{symbol}")
def market_analysis(symbol: str):
    """Return completed-candle H1 and H4 market context. No trade execution."""
    symbol = symbol.strip().upper()

    if symbol not in config.SYMBOLS:
        raise HTTPException(
            status_code=404,
            detail=f"Unsupported symbol: {symbol}",
        )

    with mt5_lock:
        try:
            h1 = mt5c.get_candles(
                symbol=symbol,
                timeframe="H1",
                count=300,
            )
            h4 = mt5c.get_candles(
                symbol=symbol,
                timeframe="H4",
                count=300,
            )
        except mt5c.MT5Error as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "error": "Market data unavailable",
                    "message": str(exc),
                },
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail={
                    "error": "Unexpected analysis error",
                    "message": f"{type(exc).__name__}: {exc}",
                },
            ) from exc

    return {
        "symbol": symbol,
        "source": "Exness MT5",
        "execution_mode": config.EXECUTION_MODE,
        "trading_enabled": False,
        "trade_signal": "NONE",
        "probability": None,
        "timeframes": {
            "H1": analyse_timeframe(h1, "H1"),
            "H4": analyse_timeframe(h4, "H4"),
        },
    }