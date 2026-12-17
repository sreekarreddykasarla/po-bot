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
    "balance": None,
    "asset": "EURUSD_otc",
    "last_price": None,
    "last_ema_fast": None,
    "last_ema_slow": None,
    "last_rsi": None,
    "logs": [],
    "history": [],
    "error": None,
}

bot_task: Optional[asyncio.Task] = None


def add_log(message: str):
    timestamp = datetime.now().strftime("%H:%M:%S")
    bot_state["logs"].insert(0, f"[{timestamp}] {message}")
    bot_state["logs"] = bot_state["logs"][:30]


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
    bot_state["asset"] = config.asset
    bot_state["error"] = None
    bot_state["logs"] = []

    try:
        bot_state["status"] = "Analyzing..."
        add_log(f"Connecting to Pocket Option Demo for {config.asset}...")
        await client.connect()
        add_log("Connected! Fetching demo balance...")

        try:
            bal = await client.get_balance()
            if hasattr(bal, "balance"):
                bot_state["balance"] = round(float(bal.balance), 2)
            elif isinstance(bal, dict):
                bot_state["balance"] = round(float(bal.get("balance", 0)), 2)
            else:
                bot_state["balance"] = round(float(bal), 2)
            add_log(f"Demo Balance: ${bot_state['balance']}")
        except Exception as e:
            add_log(f"Balance fetch warning: {e}")

        while bot_state["running"]:
            bot_state["status"] = "Analyzing..."
            candles = await client.get_candles(config.asset, 60, 50)
            df = pd.DataFrame(candles)

            if len(df) < 25 or "close" not in df.columns:
                add_log(f"Waiting for candle data ({len(df)} received)...")
                await asyncio.sleep(5)
                continue

            close = df["close"].astype(float)
            ema_fast = close.ewm(span=9, adjust=False).mean()
            ema_slow = close.ewm(span=21, adjust=False).mean()
            rsi = calculate_rsi(close, 14)

            latest_price = round(float(close.iloc[-1]), 5)
            latest_fast = round(float(ema_fast.iloc[-1]), 5)
            latest_slow = round(float(ema_slow.iloc[-1]), 5)
            latest_rsi = round(float(rsi.iloc[-1]), 2)

            bot_state["last_price"] = latest_price
            bot_state["last_ema_fast"] = latest_fast
            bot_state["last_ema_slow"] = latest_slow
            bot_state["last_rsi"] = latest_rsi

            ema_bull = latest_fast > latest_slow
            ema_bear = latest_fast < latest_slow

            signal = None
            if (not config.use_ema or ema_bull) and (not config.use_rsi or latest_rsi < 70):
                signal = "BUY"
            elif (not config.use_ema or ema_bear) and (not config.use_rsi or latest_rsi > 30):
                signal = "SELL"

            add_log(
                f"{config.asset} | Price: {latest_price} | EMA9: {latest_fast} EMA21: {latest_slow} | RSI: {latest_rsi} -> {signal or 'WAIT'}"
            )

            if signal:
                direction = OrderDirection.CALL if signal == "BUY" else OrderDirection.PUT
                bot_state["status"] = "BUY (CALL)" if signal == "BUY" else "SELL (PUT)"

                order = await client.place_order(
                    asset=config.asset,
                    amount=config.amount,
                    direction=direction,
                    duration=config.duration,
                )

                order_id = getattr(order, "order_id", "OK")
                add_log(f"PLACED {signal} ${config.amount} on {config.asset} (ID: {order_id})")

                bot_state["history"].insert(0, {
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "asset": config.asset,
                    "direction": signal,
                    "amount": config.amount,
                    "status": f"Placed ({order_id})",
                })
                bot_state["history"] = bot_state["history"][:20]

                try:
                    bal = await client.get_balance()
                    bot_state["balance"] = round(
                        float(getattr(bal, "balance", bal if not isinstance(bal, dict) else bal.get("balance", 0))), 2
                    )
                except Exception:
                    pass

                await asyncio.sleep(config.duration)
            else:
                await asyncio.sleep(5)

    except asyncio.CancelledError:
        add_log("Bot stopped by user.")
    except Exception as e:
        bot_state["error"] = str(e)
        add_log(f"ERROR: {e}")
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
