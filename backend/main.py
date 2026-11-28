from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from backend import config
from backend.api.market import router as market_router, mt5_lock
from backend.market_data import mt5_connector as mt5c

FRONTEND_FILE = Path(__file__).resolve().parent.parent / "frontend" / "index.html"

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    with mt5_lock:
        mt5c.disconnect()

app = FastAPI(
    title="Forex Trading Workstation",
    description="Live market data and manual-approval trading platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(market_router, prefix="/api/market")

@app.get("/health")
def health():
    return {
        "status": "ok",
        "mode": config.EXECUTION_MODE,
        "primary_timeframe": config.PRIMARY_TIMEFRAME,
        "trading_enabled": False,
    }

@app.get("/")
def workstation():
    return FileResponse(FRONTEND_FILE)
