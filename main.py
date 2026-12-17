import asyncio
from datetime import datetime
from typing import Optional
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pocketoptionapi_async import AsyncPocketOptionClient, OrderDirection

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

bot_state = {
    "status": "Stopped",
    "running": False,
    "history": [],
    "error": None,
}

bot_task: Optional[asyncio.Task] = None


class StartRequest(BaseModel):
    ssid: str
    amount: float = 1.0
    duration: int = 60
    asset: str = "EURUSD_otc"
    use_ema: bool = True
    use_rsi: bool = True


def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=period).mean()
    loss = (-delta.clip(upper=0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, 1e-9)
    return 100 - (100 / (1 + rs))


async def run_bot_loop(config: StartRequest):
    client = AsyncPocketOptionClient(config.ssid, is_demo=True)
    try:
        bot_state["status"] = "Analyzing..."
        bot_state["error"] = None
        await client.connect()

        while bot_state["running"]:
            bot_state["status"] = "Analyzing..."
            candles = await client.get_candles(config.asset, 60, 50)
            df = pd.DataFrame(candles)

            if len(df) < 25 or "close" not in df.columns:
                await asyncio.sleep(5)
                continue

            close = df["close"].astype(float)
            ema_fast = close.ewm(span=9, adjust=False).mean()
            ema_slow = close.ewm(span=21, adjust=False).mean()
            rsi = calculate_rsi(close, 14)

            latest_rsi = rsi.iloc[-1]
            ema_bull = ema_fast.iloc[-1] > ema_slow.iloc[-1]
            ema_bear = ema_fast.iloc[-1] < ema_slow.iloc[-1]

            signal = None
            if (not config.use_ema or ema_bull) and (not config.use_rsi or latest_rsi < 70):
                signal = "BUY"
            elif (not config.use_ema or ema_bear) and (not config.use_rsi or latest_rsi > 30):
                signal = "SELL"

            if signal:
                direction = OrderDirection.CALL if signal == "BUY" else OrderDirection.PUT
                bot_state["status"] = "BUY (CALL)" if signal == "BUY" else "SELL (PUT)"

                order = await client.place_order(
                    asset=config.asset,
                    amount=config.amount,
                    direction=direction,
                    duration=config.duration,
                )

                bot_state["history"].insert(0, {
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "direction": signal,
                    "amount": config.amount,
                    "status": f"Placed ({getattr(order, 'order_id', 'OK')})",
                })
                bot_state["history"] = bot_state["history"][:20]
                await asyncio.sleep(config.duration)
            else:
                await asyncio.sleep(5)

    except asyncio.CancelledError:
        pass
    except Exception as e:
        bot_state["error"] = str(e)
    finally:
        bot_state["running"] = False
        bot_state["status"] = "Stopped"
        try:
            await client.disconnect()
        except Exception:
            pass


@app.post("/start")
async def start_bot(req: StartRequest):
    global bot_task
    if bot_state["running"]:
        return {"message": "Bot is already running", "status": bot_state["status"]}

    bot_state["running"] = True
    bot_state["status"] = "Analyzing..."
    bot_task = asyncio.create_task(run_bot_loop(req))
    return {"message": "Bot started", "status": bot_state["status"]}


@app.post("/stop")
async def stop_bot():
    global bot_task
    bot_state["running"] = False
    if bot_task and not bot_task.done():
        bot_task.cancel()
    bot_state["status"] = "Stopped"
    return {"message": "Bot stopped", "status": bot_state["status"]}


@app.get("/status")
async def get_status():
    return bot_state
