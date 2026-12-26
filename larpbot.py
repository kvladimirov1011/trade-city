# larpbot.py
# Day trading bot that uses FAKE money on REAL stock prices.
# It only ever talks to Alpaca's PAPER address, so it can't use real money.
#
# Setup:  pip install yfinance pandas numpy
# Run:    python larpbot.py test    check the strategy on the last ~60 days
#         python larpbot.py live    paper trade today (leave it open until 4pm ET)
#         python larpbot.py alpaca  trade today on your Alpaca paper account
#         python larpbot.py auto    start by itself every weekday (Mac only)
#         python larpbot.py auto off    stop doing that
#         python larpbot.py cloud   used by GitHub, waits for the open by itself
#         python larpbot.py demo    run on made up random prices
# Keep trade_city.html in the same folder, it opens by itself and shows the trades.
#
# The pattern (5 minute opening range):
#   1. look at the first candle of the day, 9:30 to 9:35
#   2. green candle = go LONG at 9:35, red candle = go SHORT at 9:35
#   3. stop loss at the other end of that candle, take profit at 3x the risk
#   4. once a trade is up 1x the risk, the stop moves to break even
#      and then follows the price
#   5. sell or cover everything by the close, nothing is held overnight
# Every morning it picks the 5 stocks with the most unusual volume.

import csv
import json
import os
import plistlib
import shutil
import subprocess
import sys
import time
import webbrowser
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

START_CASH = 10000.0
RISK = 0.01          # lose about 1% of the account per trade at most
SLIPPAGE = 0.0003    # 0.03% worse price on every buy and every sell
REWARD = 3           # take profit distance, in multiples of the risk
TRAIL = True         # move the stop up behind a winning trade
MAX_PICKS = 5        # stocks traded per day
VOLUME_DAYS = 14     # days used to work out normal opening volume
LOG_FILE = "larp_trades.csv"
ALPACA_LOG = "alpaca_trades.csv"
PAPER = "https://paper-api.alpaca.markets"     # paper only, never change this
PRICES = "https://data.alpaca.markets"
FOLDER = os.path.dirname(os.path.abspath(__file__))
KEY_FILE = os.path.join(FOLDER, "alpaca_keys.json")
NY = ZoneInfo("America/New_York")

STOCKS = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMD", "TSLA", "META",
          "AMZN", "GOOGL", "NFLX", "AVGO", "PLTR", "COIN", "JPM", "XOM"]

# downloads 5 minute candles and splits them up by day
def get_data(stocks, period="60d"):
    import yfinance as yf
    data = {}
    for stock in stocks:
        try:
            df = yf.Ticker(stock).history(period=period, interval="5m")
        except Exception as error:
            print("skipping", stock, "-", error)
            continue
        if df.empty:
            print("skipping", stock, "- no data")
            continue
        df = df.tz_convert(NY).between_time("09:30", "15:55")
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        data[stock] = {day: d for day, d in df.groupby(df.index.date)}
    return data


# random prices with no pattern, so no strategy should beat them
def fake_data(num_days=60, seed=1):
    rng = np.random.default_rng(seed)
    data = {}
    days = pd.bdate_range("2026-01-05", periods=num_days)
    for stock in STOCKS:
        price = 100.0
        data[stock] = {}
        for day in days:
            moves = rng.normal(0, 0.0004, (78, 5))
            path = price * np.exp(np.cumsum(moves).reshape(78, 5))
            opens = np.concatenate([[price], path[:-1, -1]])
            times = pd.date_range(day + pd.Timedelta(hours=9, minutes=30),
                                  periods=78, freq="5min", tz=NY)
            data[stock][day.date()] = pd.DataFrame({
                "Open": opens,
                "High": np.maximum(opens, path.max(axis=1)),
                "Low": np.minimum(opens, path.min(axis=1)),
                "Close": path[:, -1],
                "Volume": rng.integers(1000, 5000, 78)}, index=times)
            price = path[-1, -1]
    return data


# trades one stock for one day, returns the trade or None
# finished is False while the market is still open
def trade_day(d, finished=True, trail=TRAIL):
    if len(d) < 2 or d.index[0].strftime("%H:%M") != "09:30":
        return None

    o, h, l, c = (d[x].to_numpy() for x in ["Open", "High", "Low", "Close"])
    if c[0] == o[0]:
        return None      # flat candle, no direction

    # side is 1 for long and -1 for short
    side = 1 if c[0] > o[0] else -1
    stop = l[0] if side == 1 else h[0]
    entry = o[1] * (1 + side * SLIPPAGE)
    risk = (entry - stop) * side
    if risk <= 0:
        return None      # price already jumped past the stop
    target = entry + side * REWARD * risk

    price, reason = c[-1], "end of day" if finished else "still open"
    when = d.index[-1]
    now_stop = stop      # this one moves, stop stays where it started
    top = entry          # best price so far
    for i in range(1, len(d)):
        worst, best = (l[i], h[i]) if side == 1 else (h[i], l[i])
        # if a candle touches both, assume the stop got hit first
        if (worst - now_stop) * side <= 0:
            # if it gapped past the stop, we get the worse price
            price = min(o[i], now_stop) if side == 1 else max(o[i], now_stop)
            reason = "stop loss" if now_stop == stop else "trailing stop"
            when = d.index[i]
            break
        if (best - target) * side >= 0:
            price, reason, when = target, "take profit", d.index[i]
            break
        # the new stop only counts from the next candle on
        if trail:
            top = max(top, best) if side == 1 else min(top, best)
            if (top - entry) * side >= risk:
                now_stop = top - side * risk

    return {"side": side, "opened": d.index[1], "closed": when, "entry": entry,
            "exit": price * (1 - side * SLIPPAGE), "stop": stop,
            "target": target, "reason": reason}


# dollars made or lost on a trade
def profit(trade, cash, num_picks):
    by_risk = cash * RISK / abs(trade["entry"] - trade["stop"])
    by_cash = cash / num_picks / trade["entry"]     # never borrows money
    shares = min(by_risk, by_cash)
    return shares, shares * (trade["exit"] - trade["entry"]) * trade["side"]


# picks the stocks with the most unusual volume in the first candle
# this is known at 9:35, right before the trades go in
def choose(data, day):
    scores = []
    for stock in data:
        d = data[stock].get(day)
        before = sorted(x for x in data[stock] if x < day)[-VOLUME_DAYS:]
        if d is None or len(before) < VOLUME_DAYS:
            continue
        if d.index[0].strftime("%H:%M") != "09:30" or \
                d["Close"].iloc[0] == d["Open"].iloc[0]:
            continue
        normal = np.mean([data[stock][x]["Volume"].iloc[0] for x in before])
        if normal > 0:
            scores.append((d["Volume"].iloc[0] / normal, stock))
    scores.sort(reverse=True)
    return [stock for _, stock in scores[:MAX_PICKS]]


# one trade in the format the city page reads
def city_trade(day, stock, trade, money):
    return {"date": str(day), "stock": stock,
            "side": "long" if trade["side"] == 1 else "short",
            "money": round(float(money), 2), "reason": trade["reason"],
            "open": trade["reason"] == "still open"}


# saves the trades where trade_city.html can find them
def save_city(mode, days, trades, start=START_CASH):
    state = {"mode": mode, "updated": time.time(), "start": start,
             "stocks": STOCKS, "days": [str(day) for day in days],
             "trades": trades}
    path = os.path.join(FOLDER, "trade_state.js")
    with open(path + ".tmp", "w") as f:
        f.write("window.TRADES = " + json.dumps(state) + ";")
    os.replace(path + ".tmp", path)


# opens the city in the browser
def open_city():
    if os.environ.get("GITHUB_ACTIONS"):
        return      # no screen on GitHub
    page = os.path.join(FOLDER, "trade_city.html")
    if os.path.exists(page):
        webbrowser.open("file:///" + page.replace(os.sep, "/").lstrip("/"))
    else:
        print("put trade_city.html in the same folder to see the city")


# runs the bot over a list of days, returns ending cash, trades, daily cash
def run(data, days, trail=TRAIL):
    cash = START_CASH
    trades = []
    curve = [cash]
    for day in days:
        picks = choose(data, day)
        today = 0
        for stock in picks:
            trade = trade_day(data[stock][day], True, trail)
            if trade:
                shares, money = profit(trade, cash, len(picks))
                today += money
                trades.append(city_trade(day, stock, trade, money))
        cash += today
        curve.append(cash)
    return cash, trades, curve


def all_days(data):
    return sorted({day for stock in data for day in data[stock]})


def percent(cash):
    return (cash / START_CASH - 1) * 100


def report(name, trades):
    money = [t["money"] for t in trades]
    wins = sum(1 for m in money if m > 0)
    rate = wins / len(money) * 100 if money else 0
    print(f"{name:<8} trades {len(money):<5} win rate {rate:3.0f}%"
          f"   ${sum(money):+,.2f}")


# grades the pattern on every finished day we have
# nothing gets tuned to the prices, so all of the days count
def test(data, mode):
    today = datetime.now(NY).date()
    days = [day for day in all_days(data) if day < today][VOLUME_DAYS:]
    if len(days) < 10:
        print("not enough data to test")
        return
    cash, trades, curve = run(data, days)
    report("longs", [t for t in trades if t["side"] == "long"])
    report("shorts", [t for t in trades if t["side"] == "short"])
    report("total", trades)

    curve = np.array(curve)
    drop = (curve / np.maximum.accumulate(curve) - 1).min() * 100
    print(f"\nbot over {len(days)} days   {percent(cash):+.2f}%"
          f"   worst drop {drop:.2f}%")
    other = run(data, days, not TRAIL)[0]
    print(f"{'without' if TRAIL else 'with'} trailing stop   {percent(other):+.2f}%")
    if "SPY" in data and days[0] in data["SPY"] and days[-1] in data["SPY"]:
        first = data["SPY"][days[0]]["Open"].iloc[0]
        last = data["SPY"][days[-1]]["Close"].iloc[-1]
        print(f"just holding SPY   {(last / first - 1) * 100:+.2f}%")
    print("result:", "MADE MONEY" if cash > START_CASH else "LOST MONEY",
          "(small sample, luck is a big part of this)")
    save_city(mode, days, trades)
    open_city()


# reads the balance and the last saved day from the log
def load_log(log=LOG_FILE):
    if not os.path.exists(log):
        return START_CASH, None
    with open(log, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return START_CASH, None
    return float(rows[-1]["balance"]), rows[-1]["date"]


# past paper trades from the log, for the city
def old_trades(log=LOG_FILE):
    if not os.path.exists(log):
        return [], []
    with open(log, newline="") as f:
        rows = list(csv.DictReader(f))
    days = sorted({row["date"] for row in rows})
    trades = [{"date": row["date"], "stock": row["stock"], "side": row["side"],
               "money": float(row["profit"]), "reason": row["reason"],
               "open": False} for row in rows if row["stock"] != "none"]
    return days, trades


def save_log(day, trades, cash, log=LOG_FILE):
    new_file = not os.path.exists(log)
    with open(log, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["date", "stock", "side", "shares", "entry", "exit",
                             "reason", "profit", "balance"])
        for stock, shares, t, money in trades:
            cash += money
            writer.writerow([day, stock,
                             "long" if t["side"] == 1 else "short",
                             round(shares, 4),
                             round(t["entry"], 2), round(t["exit"], 2),
                             t["reason"], round(money, 2), round(cash, 2)])
        if not trades:
            writer.writerow([day, "none", "", 0, 0, 0, "no trades", 0,
                             round(cash, 2)])
    return cash


# adds today's candles, returns True once most stocks have posted
def add_today(history, stocks, now, closed=False, source=None):
    today = now.date()
    fresh = source(stocks) if source else get_data(stocks, "1d")
    for stock in fresh:
        if stock in history and today in fresh[stock]:
            d = fresh[stock][today]
            # drop the candle that is still being made
            if not closed:
                d = d[d.index + pd.Timedelta(minutes=5) <= now]
            if len(d):
                history[stock][today] = d
    ready = sum(1 for stock in history if today in history[stock])
    return ready > 0 and ready >= len(history) * 0.8


# paper trades today's market
def live():
    today = datetime.now(NY).date()
    cash, last_day = load_log()
    if last_day == str(today):
        print("today is already saved in", LOG_FILE)
        return

    history = get_data(STOCKS)
    print(f"fake balance ${cash:,.2f}, waiting for the first candle")
    picks = []
    past_days, past = old_trades()
    save_city("live", past_days, past)
    open_city()

    while True:
        now = datetime.now(NY)
        closed = now.hour >= 16
        # wait a few minutes after the close so the last candle is in
        finished = now.hour > 16 or (now.hour == 16 and now.minute >= 5)
        # the first candle is done at 9:35, give yahoo a minute to post it
        if (now.hour, now.minute) < (9, 36):
            time.sleep(20)
            continue

        ready = add_today(history, picks or STOCKS, now, closed)
        # wait until most stocks have posted, then lock the picks in
        if not picks and ready:
            picks = choose(history, today)
            print("today's picks:", ", ".join(picks))

        trades = []
        for stock in picks:
            t = trade_day(history[stock][today], finished)
            if t:
                shares, money = profit(t, cash, len(picks))
                trades.append((stock, shares, t, money))

        if picks:
            save_city("live", past_days + [today], past +
                      [city_trade(today, stock, t, money)
                       for stock, _, t, money in trades])

        print("\n" + now.strftime("%I:%M %p ET"))
        for stock, shares, t, money in trades:
            side = "LONG" if t["side"] == 1 else "SHORT"
            print(f"  {stock:<6}{side:<6} in {t['entry']:.2f}  now/out {t['exit']:.2f}"
                  f"  {t['reason']:<14} ${money:+.2f}")
        if not trades:
            print("  no trades yet")

        if finished:
            if picks:
                cash = save_log(today, trades, cash)
                print(f"done, fake balance ${cash:,.2f}, saved to {LOG_FILE}")
            else:
                print("no prices for today, market was probably closed")
            return
        time.sleep(60)


# ---------- Alpaca paper account ----------

# asks for the paper keys the first time and keeps them on this computer
def load_keys():
    if os.environ.get("TRADECITY_KEY"):     # GitHub keeps them as secrets
        return {"APCA-API-KEY-ID": os.environ["TRADECITY_KEY"].strip(),
                "APCA-API-SECRET-KEY":
                    os.environ.get("TRADECITY_SECRET", "").strip()}
    if not os.path.exists(KEY_FILE):
        if not sys.stdin or not sys.stdin.isatty():
            print("no keys saved, run this in Terminal once to add them")
            sys.exit(0)
        print("Paste the keys from your Alpaca PAPER account.")
        print("They get saved in alpaca_keys.json, don't share that file.")
        keys = {"APCA-API-KEY-ID": input("API key: ").strip(),
                "APCA-API-SECRET-KEY": input("Secret key: ").strip()}
        with open(KEY_FILE, "w") as f:
            json.dump(keys, f)
        os.chmod(KEY_FILE, 0o600)
    with open(KEY_FILE) as f:
        return json.load(f)


# sends one request to Alpaca
def ask(keys, method, path, body=None, base=PAPER):
    import requests
    # the wifi can take a bit after the Mac wakes up, so lookups get retried
    tries = 12 if method == "GET" else 1
    for i in range(tries):
        try:
            r = requests.request(method, base + path, headers=keys, json=body,
                                 timeout=15)
            break
        except requests.exceptions.RequestException:
            if i == tries - 1:
                raise
            time.sleep(5)
    if r.status_code >= 400:
        raise RuntimeError(f"Alpaca said {r.status_code}: {r.text[:200]}")
    return r.json() if r.text else None


# same candles as get_data, but from Alpaca in case Yahoo is blocked
def alpaca_data(keys, stocks, num_days=60):
    start = (datetime.now(NY) - timedelta(days=num_days)).date()
    rows = {stock: [] for stock in stocks}
    page = ""
    while page is not None:
        got = ask(keys, "GET", "/v2/stocks/bars?timeframe=5Min&feed=iex"
                               f"&limit=10000&start={start}"
                               f"&symbols={','.join(stocks)}{page}",
                  base=PRICES)
        for stock, bars in (got.get("bars") or {}).items():
            rows[stock] += bars
        token = got.get("next_page_token")
        page = "&page_token=" + token if token else None
    data = {}
    for stock in stocks:
        if not rows[stock]:
            continue
        df = pd.DataFrame(rows[stock])
        df.index = pd.to_datetime(df["t"], utc=True).dt.tz_convert(NY)
        df = df.rename(columns={"o": "Open", "h": "High", "l": "Low",
                                "c": "Close", "v": "Volume"})
        df = df[["Open", "High", "Low", "Close", "Volume"]]
        df = df.between_time("09:30", "15:55")
        data[stock] = {day: d for day, d in df.groupby(df.index.date)}
    return data


# True if an order is still working
def working(order):
    return order["status"] not in ("filled", "canceled", "expired", "replaced",
                                   "rejected", "done_for_day")


# buys or shorts one stock with the stop and take profit attached
def send_order(keys, stock, candle, cash, num_picks, day):
    side = 1 if candle["Close"] > candle["Open"] else -1
    stop = round(float(candle["Low"] if side == 1 else candle["High"]), 2)
    last = ask(keys, "GET", f"/v2/stocks/{stock}/trades/latest?feed=iex",
               base=PRICES)
    price = float(last["trade"]["p"])
    risk = (price - stop) * side
    if risk < 0.02:
        print(f"  {stock}: price already passed the stop, skipping")
        return
    # Alpaca needs whole shares for this kind of order
    shares = int(min(cash * RISK / risk, cash / num_picks / price))
    if shares < 1:
        print(f"  {stock}: one share costs too much for this account, skipping")
        return
    ask(keys, "POST", "/v2/orders", {
        "symbol": stock, "qty": str(shares), "type": "market",
        "side": "buy" if side == 1 else "sell", "time_in_force": "day",
        "order_class": "bracket",
        "stop_loss": {"stop_price": f"{stop:.2f}"},
        "take_profit": {"limit_price":
                        f"{price + side * REWARD * risk:.2f}"},
        # the name lets the bot find its own trades again if it restarts
        "client_order_id": f"larp-{day}-{stock}-{stop:.2f}"})
    print(f"  {stock}: {'LONG' if side == 1 else 'SHORT'} {shares} shares,"
          f" stop {stop:.2f}")


# everything the bot did today, straight from Alpaca
def get_trades(keys, day):
    orders = ask(keys, "GET", f"/v2/orders?status=all&limit=500"
                              f"&after={day}T00:00:00Z")
    held = {p["symbol"]: p for p in ask(keys, "GET", "/v2/positions")}
    trades = []
    for o in orders:
        name = o.get("client_order_id") or ""
        if not name.startswith(f"larp-{day}-"):
            continue
        side = 1 if o["side"] == "buy" else -1
        exits = [x for x in orders if x["symbol"] == o["symbol"]
                 and x["side"] != o["side"]]
        shares = float(o["filled_qty"] or 0)
        t = {"stock": o["symbol"], "side": side, "order": o, "exits": exits,
             "shares": shares, "stop": float(name.split("-")[-1]),
             "position": held.get(o["symbol"]), "reason": "still open"}
        trades.append(t)
        if shares == 0:
            continue
        t["entry"] = t["exit"] = float(o["filled_avg_price"])
        t["money"] = 0
        sold = 0
        for x in exits:
            qty = float(x["filled_qty"] or 0)
            if qty == 0:
                continue
            t["exit"] = float(x["filled_avg_price"])
            t["money"] += qty * (t["exit"] - t["entry"]) * side
            sold += qty
            if sold >= shares:
                when = datetime.fromisoformat(
                    x["filled_at"].replace("Z", "+00:00")[:19] + "+00:00")
                t["filled"] = when.astimezone(NY)
                t["reason"] = "closed early"
                if x["type"] == "limit":
                    t["reason"] = "take profit"
                elif x["type"] == "stop":
                    moved = abs(float(x["stop_price"]) - t["stop"]) > 0.005
                    t["reason"] = "trailing stop" if moved else "stop loss"
        if t["position"]:
            t["reason"] = "still open"
            t["exit"] = float(t["position"]["current_price"])
            t["money"] += float(t["position"]["unrealized_pl"])
    return trades


# cancels the stop and target, then sells or covers at market
def close_trade(keys, t):
    if any(x["type"] == "market" and working(x) for x in t["exits"]):
        return      # already on its way out
    for x in [t["order"]] + t["exits"]:
        if working(x):
            try:
                ask(keys, "DELETE", "/v2/orders/" + x["id"])
            except RuntimeError:
                pass    # one cancel can take the other one with it
    if t["position"]:
        time.sleep(1)
        ask(keys, "DELETE", "/v2/positions/" + t["stock"])


# moves the target and the stop, returns False if it should sell right now
def manage(keys, t, best, new_candle):
    side, entry = t["side"], t["entry"]
    risk = (entry - t["stop"]) * side
    if risk <= 0:
        return True
    target = round(entry + side * REWARD * risk, 2)
    for x in t["exits"]:
        # line the target up with the price we really got
        if x["type"] == "limit" and working(x) and \
                abs(float(x["limit_price"]) - target) > 0.015:
            ask(keys, "PATCH", "/v2/orders/" + x["id"],
                {"limit_price": f"{target:.2f}"})
        # the stop only moves once per candle, same as the test
        if new_candle and TRAIL and x["type"] == "stop" and working(x) and \
                (best - entry) * side >= risk:
            stop = round(best - side * risk, 2)
            if (stop - float(x["stop_price"])) * side < 0.01:
                continue
            if (float(t["position"]["current_price"]) - stop) * side <= 0.01:
                return False
            ask(keys, "PATCH", "/v2/orders/" + x["id"],
                {"stop_price": f"{stop:.2f}"})
            print(f"  {t['stock']}: stop moved to {stop:.2f}")
    return True


# makes sure only one copy of the bot is trading at a time
def only_one():
    try:
        import fcntl
    except ImportError:
        return True     # not on Windows
    global lock
    lock = open(os.path.join(os.path.expanduser("~"), ".tradecity.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


# trades today on the Alpaca paper account
def alpaca():
    if not only_one():
        print("the bot is already running")
        return
    today = datetime.now(NY).date()
    if load_log(ALPACA_LOG)[1] == str(today):
        print("today is already saved in", ALPACA_LOG)
        return
    keys = load_keys()
    try:
        account = ask(keys, "GET", "/v2/account")
    except RuntimeError as error:
        print(error)
        print("if the keys are wrong, delete alpaca_keys.json and try again")
        return
    clock = ask(keys, "GET", "/v2/clock")
    close = datetime.fromisoformat(clock["next_close"]).astimezone(NY)
    if close.date() != today:
        print("the market is closed, next open is", clock["next_open"][:16])
        return

    # it can pick up its own trades, but it won't touch anyone else's
    mine = {t["stock"] for t in get_trades(keys, today)}
    other = [p["symbol"] for p in ask(keys, "GET", "/v2/positions")
             if p["symbol"] not in mine]
    if other:
        print("this account already holds", ", ".join(other))
        print("close those in Alpaca or use a new paper account for the bot")
        return

    past_days, past = old_trades(ALPACA_LOG)
    equity = float(account["equity"])
    # where the account was before the bot's first trade
    start = equity
    if past_days:
        with open(ALPACA_LOG, newline="") as f:
            first = next(csv.DictReader(f))
        start = float(first["balance"]) - float(first["profit"])
    save_city("alpaca", past_days, past, start)
    open_city()
    print(f"connected to Alpaca paper account, balance ${equity:,.2f}")
    print("keep this window open until the close or the trades won't be managed")

    if not mine:
        history = get_data(STOCKS)
        source = None
        print("waiting for the first candle")
        while True:
            now = datetime.now(NY)
            if (now.hour, now.minute) >= (9, 45):
                print("too late for the 9:35 entry, try again tomorrow")
                return
            # if Yahoo isn't working, get every price from Alpaca instead
            if source is None and (len(history) < len(STOCKS) * 0.8 or
                                   (now.hour, now.minute) >= (9, 39)):
                print("Yahoo isn't working, using Alpaca prices")
                history = alpaca_data(keys, STOCKS)
                source = lambda stocks: alpaca_data(keys, stocks, 1)
            if (now.hour, now.minute, now.second) >= (9, 35, 10) and \
                    add_today(history, STOCKS, now, source=source):
                break
            time.sleep(5)
        picks = choose(history, today)
        print("today's picks:", ", ".join(picks))
        for stock in picks:
            try:
                send_order(keys, stock, history[stock][today].iloc[0],
                           equity, len(picks), today)
            except Exception as error:
                print(f"  {stock}: order not placed, {error}")

    best = {}           # best price seen for each trade
    leaving = set()     # trades it is getting out of
    last_candle = last_print = None
    while True:
        time.sleep(10)
        now = datetime.now(NY)
        try:
            trades = get_trades(keys, today)
            candle = now.minute // 5
            ending = now >= close - timedelta(minutes=5)
            for t in trades:
                stock = t["stock"]
                if ending:
                    leaving.add(stock)
                if stock in leaving:
                    if t["position"] or working(t["order"]):
                        close_trade(keys, t)
                elif t["position"] and not working(t["order"]):
                    price = float(t["position"]["current_price"])
                    pick = max if t["side"] == 1 else min
                    best[stock] = pick(best.get(stock, t["entry"]), price)
                    try:
                        if not manage(keys, t, best[stock],
                                      candle != last_candle):
                            leaving.add(stock)
                            close_trade(keys, t)
                    except RuntimeError as error:
                        print(f"  {stock}: {error}")
            last_candle = candle

            filled = [t for t in trades if t["shares"] > 0]
            if now.minute != last_print:
                last_print = now.minute
                print("\n" + now.strftime("%I:%M %p ET"))
                for t in filled:
                    side = "LONG" if t["side"] == 1 else "SHORT"
                    print(f"  {t['stock']:<6}{side:<6} in {t['entry']:.2f}"
                          f"  now/out {t['exit']:.2f}  {t['reason']:<14}"
                          f" ${t['money']:+.2f}")
                save_city("alpaca", past_days + [today], past +
                          [city_trade(today, t["stock"], t, t["money"])
                           for t in filled], start)

            busy = any(t["position"] or working(t["order"]) or
                       (t["shares"] > 0 and t["reason"] == "still open")
                       for t in trades)
        except Exception as error:
            print("problem, trying again:", error)
            busy = True
        if not busy:
            break
        if now > close + timedelta(minutes=5):
            print("WARNING: something is still open, close it in Alpaca")
            return

    for t in filled:
        if t["reason"] == "closed early":
            late = t["filled"] >= close - timedelta(minutes=5)
            t["reason"] = "end of day" if late else "trailing stop"
    total = sum(t["money"] for t in filled)
    after = float(ask(keys, "GET", "/v2/account")["equity"])
    save_log(today, [(t["stock"], t["shares"], t, t["money"]) for t in filled],
             after - total, ALPACA_LOG)
    save_city("alpaca", past_days + [today], past +
              [city_trade(today, t["stock"], t, t["money"]) for t in filled],
              start)
    print(f"done, made ${total:+,.2f} today, balance ${after:,.2f}")


# makes sure everything it needs works, doesn't place any orders
def check():
    keys = load_keys()
    account = ask(keys, "GET", "/v2/account")
    print(f"account: ${float(account['equity']):,.2f}, {account['status']},"
          f" shorting {'on' if account['shorting_enabled'] else 'OFF'}")
    print("open positions:", len(ask(keys, "GET", "/v2/positions")))
    print("bot trades today:", len(get_trades(keys, datetime.now(NY).date())))
    last = ask(keys, "GET", "/v2/stocks/SPY/trades/latest?feed=iex",
               base=PRICES)
    print("last SPY price:", last["trade"]["p"])
    other = alpaca_data(keys, STOCKS, 60)
    print("\nAlpaca prices:", len(other), "stocks,",
          len(all_days(other)), "days")
    test(other, "test")
    yahoo = get_data(STOCKS)
    print("\nYahoo prices:", len(yahoo), "stocks,",
          len(all_days(yahoo)), "days")
    test(yahoo, "test")


# waits for the next open, then trades, GitHub runs this one
def cloud():
    keys = load_keys()
    clock = ask(keys, "GET", "/v2/clock")
    if not clock["is_open"]:
        start = datetime.fromisoformat(clock["next_open"]).astimezone(NY)
        wait = (start - datetime.now(NY)).total_seconds()
        # GitHub starts things hours late, so it's told to come early and wait
        if wait > 12 * 3600:
            print("nothing to do, next open is", clock["next_open"][:16])
            return
        print("waiting for the open at", clock["next_open"][:16])
        while datetime.now(NY) < start - timedelta(minutes=10):
            time.sleep(30)
    alpaca()


# ---------- starting by itself on a Mac ----------

JOB = "com.tradecity.bot"


# tells the Mac to run the bot every weekday, or to stop doing it
def auto(turn_on):
    if sys.platform != "darwin":
        print("auto only works on a Mac")
        return
    home = os.path.expanduser("~")
    plist = os.path.join(home, "Library", "LaunchAgents", JOB + ".plist")
    user = f"gui/{os.getuid()}"

    if not turn_on:
        subprocess.run(["launchctl", "bootout", f"{user}/{JOB}"],
                       capture_output=True)
        if os.path.exists(plist):
            os.remove(plist)
        print("auto is off, the bot won't start by itself anymore")
        return

    if not only_one():
        print("the bot is running right now, do this after it finishes")
        return
    lock.close()        # let go so the automatic one can start
    load_keys()

    # Macs block automatic programs from Desktop, Documents and Downloads,
    # so the automatic one gets its own folder
    folder = os.path.join(home, "TradeCityBot")
    os.makedirs(folder, exist_ok=True)
    if os.path.realpath(folder) != os.path.realpath(FOLDER):
        for name in ["larpbot.py", "trade_city.html", "alpaca_keys.json"]:
            if os.path.exists(os.path.join(FOLDER, name)):
                shutil.copy2(os.path.join(FOLDER, name), folder)
        # keep the trade history that is already there
        if os.path.exists(ALPACA_LOG) and \
                not os.path.exists(os.path.join(folder, ALPACA_LOG)):
            shutil.copy2(ALPACA_LOG, folder)

    # 15 minutes before the open, in this Mac's own time
    start = datetime.now(NY).replace(hour=9, minute=15).astimezone()
    output = os.path.join(folder, "bot_log.txt")
    job = {"Label": JOB,
           "ProgramArguments": ["/usr/bin/caffeinate", "-is", sys.executable,
                                "-u", os.path.join(folder, "larpbot.py"),
                                "alpaca"],
           "WorkingDirectory": folder,
           "StartCalendarInterval": [{"Weekday": day, "Hour": start.hour,
                                      "Minute": start.minute}
                                     for day in range(1, 6)],
           # also start at login and after a crash, so trades get picked up
           "RunAtLoad": True,
           "KeepAlive": {"SuccessfulExit": False},
           "ThrottleInterval": 30,
           "StandardOutPath": output, "StandardErrorPath": output}
    os.makedirs(os.path.dirname(plist), exist_ok=True)
    with open(plist, "wb") as f:
        plistlib.dump(job, f)

    before = os.path.getsize(output) if os.path.exists(output) else 0
    subprocess.run(["launchctl", "bootout", f"{user}/{JOB}"],
                   capture_output=True)
    time.sleep(2)
    done = subprocess.run(["launchctl", "bootstrap", user, plist],
                          capture_output=True, text=True)
    if done.returncode != 0:
        print("the Mac didn't accept it:", done.stderr.strip())
        return

    # it runs once right away, so show what it said
    print("auto is on, checking that it runs...")
    said = ""
    for i in range(30):
        time.sleep(2)
        if os.path.exists(output):
            with open(output) as f:
                f.seek(before)
                said = f.read().strip()
        if said:
            break
    print("the automatic bot said:", said or "nothing yet, look in " + output)
    print(f"it will start at {start.strftime('%I:%M %p')} every weekday")
    print("its files are in", folder)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    if mode == "live":
        live()
    elif mode == "alpaca":
        alpaca()
    elif mode == "check":
        check()
    elif mode == "cloud":
        cloud()
    elif mode == "auto":
        auto(sys.argv[2:] != ["off"])
    elif mode == "demo":
        print("FAKE RANDOM PRICES, this only checks that the code runs")
        test(fake_data(), "demo")
    elif mode == "test":
        test(get_data(STOCKS), "test")
    else:
        print("use: python larpbot.py test | live | alpaca | auto | demo")
