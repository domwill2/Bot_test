import os
import csv
import time
from math import floor
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import pandas as pd
import numpy as np

from xgboost import XGBClassifier, XGBRegressor

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockSnapshotRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetAssetsRequest
from alpaca.trading.enums import AssetClass, AssetStatus


# ======================================================
# CONFIG
# ======================================================

API_KEY = os.getenv("ALPACA_API_KEY")
SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")

PAPER_TRADING = True
TEST_MODE = True

# Notification-only mode
NOTIFY_ONLY = True
ENABLE_PAPER_TRACKING = False
ENABLE_REAL_TRADING = False

SIGNAL_COOLDOWN_SECONDS = 3600  # 1 hour per symbol
MAX_ALERTS_PER_SCAN = 3
MAX_ALERTS_PER_DAY = 20

ALERTS_CSV = "alerts_log.csv"

DISCORD_WEBHOOK = os.getenv("DISCORD_WEBHOOK")

# Universe
MAX_UNIVERSE_SIZE = 5000
MAX_CANDIDATES = 500
TRAINING_STOCKS = 150
MAX_LIVE_SHORTLIST = 150

# Filters
MIN_PRICE = 8
MIN_AVG_VOLUME = 50_000
MIN_SNAPSHOT_MINUTE_VOLUME = 5_000
MIN_DAY_MOVE_PCT = 2.0

# Batch / timing
BATCH_SIZE = 100
UNIVERSE_FILTER_WORKERS = 8
SCAN_INTERVAL_SECONDS = 60  # 1m

# Pre-market prediction mode
ENABLE_PREMARKET_SCAN = True
PREMARKET_START_HOUR = 4
PREMARKET_START_MINUTE = 0
MARKET_OPEN_HOUR = 9
MARKET_OPEN_MINUTE = 30

PREMARKET_MIN_VOLUME = 100_000
PREMARKET_MIN_MOVE_PCT = 1.5
PREMARKET_MIN_GAP_PCT = 1.0
PREMARKET_MAX_ALERTS = 5

# Historical lookbacks
TRAIN_LOOKBACK_DAYS = 180
LIVE_LOOKBACK_DAYS = 10
MIN_LIVE_BARS = 80

# Feed / cache
DATA_FEED = "iex"
USE_CACHED_STOCKS = True
USE_BAR_CACHE = True

# ML / label
LOOKAHEAD_BARS = 390
TARGET_RETURN = 0.10
BUY_PROBA_THRESHOLD = 0.55
SELL_PROBA_THRESHOLD = 0.35
MIN_TRAINING_ROWS = 20000

# AI target model controls
REGRESSION_TARGET_CLIP_LOW = -0.05
REGRESSION_TARGET_CLIP_HIGH = 0.20
MIN_AI_TARGET_PCT = 0.10       # minimum displayed/used target, 10%
MAX_AI_TARGET_PCT = 1.00       # maximum displayed/used target, 100%
TARGET_SAFETY_HAIRCUT = 1.0  
MIN_EXPECTED_UPSIDE_FOR_ENTRY = 0.10  # 10%

# Risk management
STARTING_CAPITAL = 100_000.0
RISK_PER_TRADE = 0.005
MAX_OPEN_POSITIONS = 10

STOP_ATR_MULTIPLIER = 3.0
TRAIL_STOP_ATR_MULTIPLIER = 3.5

MIN_STOP_PCT = 0.012  # 1.2%
MAX_SHARES_PER_TRADE = 1000

POST_EXIT_COOLDOWN_SECONDS = 3600

TRAIL_ACTIVATION_PCT = 0.01  # only trail after +1%
MIN_HOLD_SECONDS = 6 * 60 * 60

# Logging
SIGNALS_CSV = "signals_log.csv"
TRADES_CSV = "trades_log.csv"
MODEL_REPORT_CSV = "model_report.csv"

# Time handling
MARKET_TZ = "America/New_York"

# Trading 212 symbol filter (whitelist only — data still from Alpaca)
USE_TRADING212_FILTER = True
TRADING212_SYMBOLS_FILE = "trading212_symbols.txt"

def load_trading212_symbols():
    if not USE_TRADING212_FILTER:
        return None

    if not os.path.exists(TRADING212_SYMBOLS_FILE):
        raise ValueError(
            f"{TRADING212_SYMBOLS_FILE} not found.\n"
            f"Create it with one ticker per line (e.g. AAPL, TSLA, NVDA)"
        )

    with open(TRADING212_SYMBOLS_FILE, "r") as f:
        symbols = {
            line.strip().upper()
            for line in f
            if line.strip()
        }

    print(f"✅ Loaded {len(symbols)} Trading 212 symbols")
    return symbols

FEATURE_COLUMNS = [
    "RSI", "MA5", "MA10", "MA50", "volatility", "volume_ma_ratio",
    "atr14", "dist_ma10", "dist_ma50", "range_pos", "day_of_week",
    "minute_of_day_norm"
]


# ======================================================
# CLIENTS
# ======================================================

data_client = StockHistoricalDataClient(API_KEY, SECRET_KEY)
trading_client = TradingClient(API_KEY, SECRET_KEY, paper=PAPER_TRADING)


# ======================================================
# STATE
# ======================================================

portfolio = {}
last_alert = {}
cooldowns = {}
bar_cache = {}
equity = STARTING_CAPITAL

closed_trades_this_cycle = []
realized_pnl_this_cycle = 0.0

clf_model = None
reg_model = None
clf_best_iteration = None
reg_best_iteration = None

alerts_today = {}


# ======================================================
# UTIL
# ======================================================

def market_now():
    return datetime.now(ZoneInfo(MARKET_TZ))


def is_premarket():
    now_market = market_now()

    if now_market.weekday() >= 5:
        return False

    premarket_start = now_market.replace(
        hour=PREMARKET_START_HOUR,
        minute=PREMARKET_START_MINUTE,
        second=0,
        microsecond=0
    )

    market_open = now_market.replace(
        hour=MARKET_OPEN_HOUR,
        minute=MARKET_OPEN_MINUTE,
        second=0,
        microsecond=0
    )

    return premarket_start <= now_market < market_open


def get_today_premarket_window_utc():
    now_market = market_now()

    premarket_start = now_market.replace(
        hour=PREMARKET_START_HOUR,
        minute=PREMARKET_START_MINUTE,
        second=0,
        microsecond=0
    )

    now_market = min(
        now_market,
        now_market.replace(
            hour=MARKET_OPEN_HOUR,
            minute=MARKET_OPEN_MINUTE,
            second=0,
            microsecond=0
        )
    )

    return (
        premarket_start.astimezone(timezone.utc),
        now_market.astimezone(timezone.utc)
    )

def now_utc():
    return datetime.now(timezone.utc)


def send_discord(message: str):
    try:
        if DISCORD_WEBHOOK:
            requests.post(DISCORD_WEBHOOK, json={"content": message}, timeout=10)
    except Exception as e:
        print("Discord error:", e)


def ensure_csv(path, headers):
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(headers)


def append_csv(path, row):
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def chunked(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def ensure_utc_timestamp(ts):
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def dedupe_and_sort(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df[~df.index.duplicated(keep="last")]
    return df.sort_index()


def normalize_bar_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    wanted = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
    return df[wanted].copy() if wanted else pd.DataFrame()


def logistic_logloss(y_true, y_prob, eps=1e-9):
    y_prob = np.clip(np.asarray(y_prob), eps, 1 - eps)
    y_true = np.asarray(y_true)
    return float(-(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob)).mean())


def accuracy_from_probs(y_true, y_prob, threshold=0.5):
    preds = (np.asarray(y_prob) >= threshold).astype(int)
    return float((preds == np.asarray(y_true)).mean())


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)
    return float(np.mean(np.abs(y_pred - y_true)))


def current_positions_count():
    return sum(1 for p in portfolio.values() if p.get("status") == "LONG")
    
def market_date_key():
    return datetime.now(ZoneInfo(MARKET_TZ)).date().isoformat()


def recently_alerted(symbol):
    last = last_alert.get(symbol)
    if last is None:
        return False
    return time.time() - last < SIGNAL_COOLDOWN_SECONDS


def can_alert_today():
    today = market_date_key()
    return alerts_today.get(today, 0) < MAX_ALERTS_PER_DAY


def record_alert_today():
    today = market_date_key()
    alerts_today[today] = alerts_today.get(today, 0) + 1


def can_send_new_alert(symbol):
    if recently_alerted(symbol):
        return False

    if not can_alert_today():
        return False

    return True


def signal_strength(prob, expected_upside, volume_ratio):
    if prob >= 0.70 and expected_upside >= 0.15 and volume_ratio >= 2.0:
        return "A+"
    if prob >= 0.62 and expected_upside >= 0.12:
        return "A"
    if prob >= 0.55 and expected_upside >= 0.10:
        return "B"
    return "C"


def is_market_open_for_alerts():
    try:
        clock = trading_client.get_clock()
        return bool(clock.is_open)
    except Exception as e:
        print(f"Market clock check failed, falling back to local time check: {e}")

        now_market = datetime.now(ZoneInfo(MARKET_TZ))

        if now_market.weekday() >= 5:
            return False

        market_open = now_market.replace(hour=9, minute=30, second=0, microsecond=0)
        market_close = now_market.replace(hour=16, minute=0, second=0, microsecond=0)

        return market_open <= now_market <= market_close


def choose_ai_target_pct(expected_upside: float) -> float:
    raw = max(float(expected_upside), 0.0)

    if raw < MIN_EXPECTED_UPSIDE_FOR_ENTRY:
        return 0.0

    target_pct = raw * TARGET_SAFETY_HAIRCUT
    target_pct = max(target_pct, MIN_AI_TARGET_PCT)
    target_pct = min(target_pct, MAX_AI_TARGET_PCT)

    return target_pct


ensure_csv(SIGNALS_CSV, [
    "timestamp", "symbol", "action", "price", "probability", "expected_upside_pct",
    "chosen_target_pct", "rsi", "ma_signal", "trend_filter", "stop", "target"
])

ensure_csv(TRADES_CSV, [
    "entry_time", "exit_time", "symbol", "qty", "entry_price", "exit_price",
    "gross_pnl", "gross_return_pct", "entry_prob", "expected_upside_pct",
    "chosen_target_pct", "exit_reason"
])

ensure_csv(MODEL_REPORT_CSV, [
    "timestamp", "rows", "train_rows", "val_rows", "test_rows",
    "clf_val_logloss", "clf_test_logloss", "clf_test_accuracy", "clf_test_positive_rate",
    "reg_val_rmse", "reg_test_rmse", "reg_test_mae", "reg_test_pred_mean_pct",
    "chosen_buy_threshold", "chosen_sell_threshold"
])

ensure_csv(ALERTS_CSV, [
    "timestamp", "symbol", "price", "probability", "expected_upside_pct",
    "chosen_target_pct", "stop_price", "target_price", "rsi",
    "volume_ma_ratio", "atr14", "score", "strength"
])


# ======================================================
# INDICATORS
# ======================================================

def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def forward_rolling_max(series: pd.Series, bars: int) -> pd.Series:
    # For each current row, this returns the maximum of the next `bars` future values.
    return series.shift(-1).iloc[::-1].rolling(bars, min_periods=bars).max().iloc[::-1]


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["RSI"] = rsi_wilder(df["close"])
    df["MA5"] = df["close"].rolling(5).mean()
    df["MA10"] = df["close"].rolling(10).mean()
    df["MA50"] = df["close"].rolling(50).mean()

    df["return"] = df["close"].pct_change()
    df["volatility"] = df["return"].rolling(10).std()
    df["volume_ma"] = df["volume"].rolling(10).mean()
    df["volume_ma_ratio"] = df["volume"] / df["volume_ma"].replace(0, np.nan)

    df["atr14"] = atr(df["high"], df["low"], df["close"], 14)
    df["dist_ma10"] = (df["close"] / df["MA10"]) - 1
    df["dist_ma50"] = (df["close"] / df["MA50"]) - 1

    intrabar_range = (df["high"] - df["low"]).replace(0, np.nan)
    df["range_pos"] = (df["close"] - df["low"]) / intrabar_range

    if isinstance(df.index, pd.DatetimeIndex):
        idx = df.index
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        else:
            idx = idx.tz_convert("UTC")

        market_idx = idx.tz_convert(MARKET_TZ)
        df["day_of_week"] = market_idx.dayofweek
        minute_of_day = market_idx.hour * 60 + market_idx.minute
        df["minute_of_day_norm"] = minute_of_day / (24 * 60)
    else:
        df["day_of_week"] = 0
        df["minute_of_day_norm"] = 0.0

    return df


def prepare_features_train(df: pd.DataFrame) -> pd.DataFrame:
    df = add_indicators(df)

    # Binary classifier target: does it beat a small minimum return by the end of the lookahead?
    df["future_return"] = df["close"].shift(-LOOKAHEAD_BARS) / df["close"] - 1
    df["target"] = (df["future_return"] > TARGET_RETURN).astype(int)

    # Regression target: best upside available during the next N bars.
    future_max_high = forward_rolling_max(df["high"], LOOKAHEAD_BARS)
    df["future_max_return"] = future_max_high / df["close"] - 1
    df["future_max_return"] = df["future_max_return"].clip(
        lower=REGRESSION_TARGET_CLIP_LOW,
        upper=REGRESSION_TARGET_CLIP_HIGH,
    )

    return df.dropna()


def prepare_features_live(df: pd.DataFrame) -> pd.DataFrame:
    df = add_indicators(df)
    return df.dropna(subset=FEATURE_COLUMNS + ["atr14"])


# ======================================================
# DATA
# ======================================================

def get_premarket_bars(symbols):
    start_dt, end_dt = get_today_premarket_window_utc()
    return get_data_batch(
        symbols,
        start_dt,
        end_dt,
        timeframe=TimeFrame.Minute
    )

def get_data_batch(symbols, start_dt, end_dt, timeframe=TimeFrame.Minute, retries=3):
    symbols = list(dict.fromkeys(symbols))
    if not symbols:
        return {}

    for attempt in range(retries):
        try:
            collected = {symbol: [] for symbol in symbols}
            page_token = None

            while True:
                request = StockBarsRequest(
                    symbol_or_symbols=symbols,
                    timeframe=timeframe,
                    start=start_dt,
                    end=end_dt,
                    feed=DATA_FEED,
                    page_token=page_token,
                )

                bars = data_client.get_stock_bars(request)
                df = bars.df

                if df is not None and not df.empty:
                    if isinstance(df.index, pd.MultiIndex):
                        for symbol in symbols:
                            try:
                                sdf = df.xs(symbol)
                                if not sdf.empty:
                                    collected[symbol].append(sdf)
                            except KeyError:
                                pass
                    else:
                        if len(symbols) == 1:
                            collected[symbols[0]].append(df)

                page_token = getattr(bars, "next_page_token", None)
                if not page_token:
                    break

            results = {}
            for symbol in symbols:
                chunks = collected.get(symbol, [])
                if not chunks:
                    results[symbol] = pd.DataFrame()
                    continue

                merged = pd.concat(chunks, axis=0)
                merged = dedupe_and_sort(merged)
                merged = normalize_bar_df(merged)
                results[symbol] = merged

            return results

        except Exception as e:
            msg = str(e).lower()
            if "too many requests" in msg:
                wait_time = 2 * (attempt + 1)
                print(f"Rate limited on batch {symbols[:3]}..., retrying in {wait_time}s...")
                time.sleep(wait_time)
                continue

            print(f"Batch data error for {symbols[:3]}...: {e}")
            return {symbol: pd.DataFrame() for symbol in symbols}

    return {symbol: pd.DataFrame() for symbol in symbols}


def get_snapshots_batch(symbols, retries=3):
    symbols = list(dict.fromkeys(symbols))
    if not symbols:
        return {}

    for attempt in range(retries):
        try:
            request = StockSnapshotRequest(
                symbol_or_symbols=symbols,
                feed=DATA_FEED
            )
            snapshots = data_client.get_stock_snapshot(request)
            return snapshots or {}
        except Exception as e:
            msg = str(e).lower()
            if "too many requests" in msg:
                wait_time = 2 * (attempt + 1)
                print(f"Snapshot rate limit, retrying in {wait_time}s...")
                time.sleep(wait_time)
                continue
            print(f"Snapshot error for {symbols[:3]}...: {e}")
            return {}

    return {}


def get_recent_bars_for_scan(symbols):
    now = now_utc()
    results = {}

    uncached = []
    update_needed = []

    if not USE_BAR_CACHE:
        uncached = list(symbols)
    else:
        for symbol in symbols:
            cached = bar_cache.get(symbol)
            if cached is None or cached.empty:
                uncached.append(symbol)
            else:
                update_needed.append(symbol)

    if uncached:
        start_dt = now - timedelta(days=LIVE_LOOKBACK_DAYS)
        fetched = get_data_batch(uncached, start_dt, now, timeframe=TimeFrame.Minute)

        for symbol, df in fetched.items():
            if USE_BAR_CACHE and not df.empty:
                bar_cache[symbol] = df
            results[symbol] = df

    if update_needed:
        min_last_ts = None
        for symbol in update_needed:
            cached = bar_cache[symbol]
            last_ts = ensure_utc_timestamp(cached.index.max())
            if min_last_ts is None or last_ts < min_last_ts:
                min_last_ts = last_ts

        start_dt = min_last_ts - timedelta(minutes=2)
        fetched = get_data_batch(update_needed, start_dt, now, timeframe=TimeFrame.Minute)

        for symbol in update_needed:
            cached = bar_cache.get(symbol, pd.DataFrame())
            new_df = fetched.get(symbol, pd.DataFrame())

            if not new_df.empty:
                combined = pd.concat([cached, new_df], axis=0)
                combined = dedupe_and_sort(combined)
                cutoff = now - timedelta(days=LIVE_LOOKBACK_DAYS)
                combined = combined[combined.index >= cutoff]
                bar_cache[symbol] = combined
                results[symbol] = combined
            else:
                results[symbol] = cached

    for symbol in symbols:
        results.setdefault(symbol, pd.DataFrame())

    return results


def get_training_data_for_symbols(symbols):
    now = now_utc()
    start_dt = now - timedelta(days=TRAIN_LOOKBACK_DAYS)
    return get_data_batch(symbols, start_dt, now, timeframe=TimeFrame.Minute)


def is_leveraged_or_inverse_symbol(symbol: str) -> bool:
    leveraged_inverse = {
        "SQQQ", "TQQQ", "SOXL", "SOXS", "SPXS", "SPXL", "SPXU",
        "TZA", "TNA", "TSLL", "TSLQ", "TSLG", "NVDL", "NVDX",
        "AMDD", "AMDL", "FNGU", "UVIX", "DRIP", "UCO", "ETHU",
        "MSTU", "MSTZ", "TSDD", "NVD", "AAPD"
    }
    return symbol in leveraged_inverse


# ======================================================
# UNIVERSE
# ======================================================

def get_stock_universe():
    print("🔎 Fetching active tradable stocks...")

    request = GetAssetsRequest(
        asset_class=AssetClass.US_EQUITY,
        status=AssetStatus.ACTIVE
    )
    assets = trading_client.get_all_assets(request)

    symbols = []
    bad_suffixes = [
        ".WS", ".U", ".RT", ".W", ".PRA", ".PRB", ".PRC", ".PRD",
        ".PRE", ".PRF", ".PRG", ".PRH", ".PRI", ".PRJ", ".WR"
    ]

    for asset in assets:
        symbol = asset.symbol

        if is_leveraged_or_inverse_symbol(symbol):
            continue
        if not asset.tradable:
            continue
        if any(suffix in symbol for suffix in bad_suffixes):
            continue
        if "." in symbol:
            continue
        if len(symbol) > 5:
            continue

        symbols.append(symbol)

    symbols = list(dict.fromkeys(symbols))
    print(f"✅ Found {len(symbols)} filtered tradable stocks")
    return symbols


def filter_stocks(symbols, max_symbols=MAX_UNIVERSE_SIZE):
    print("🧹 Filtering stock universe (parallel daily fetch)...")
    candidates = symbols[:max_symbols]
    ranked = []

    def process_batch(batch_symbols):
        now = now_utc()
        start_dt = now - timedelta(days=40)
        batch_data = get_data_batch(batch_symbols, start_dt, now, timeframe=TimeFrame.Day)
        local_hits = []

        for symbol in batch_symbols:
            try:
                if is_leveraged_or_inverse_symbol(symbol):
                    continue

                df = batch_data.get(symbol, pd.DataFrame())

                if df.empty or len(df) < 20:
                    continue

                price = float(df["close"].iloc[-1])
                avg_volume = float(df["volume"].tail(20).mean())
                dollar_volume = price * avg_volume

                if price >= MIN_PRICE and avg_volume >= MIN_AVG_VOLUME:
                    local_hits.append({
                        "symbol": symbol,
                        "price": price,
                        "avg_volume": avg_volume,
                        "dollar_volume": dollar_volume,
                    })

            except Exception as e:
                print(f"filter error {symbol}: {e}")
                continue

        return local_hits

    batches = list(chunked(candidates, BATCH_SIZE))

    with ThreadPoolExecutor(max_workers=UNIVERSE_FILTER_WORKERS) as executor:
        futures = {executor.submit(process_batch, batch): batch for batch in batches}
        for future in as_completed(futures):
            ranked.extend(future.result())

    deduped = {row["symbol"]: row for row in ranked}
    ranked = list(deduped.values())
    ranked.sort(key=lambda x: x["dollar_volume"], reverse=True)

    print(f"✅ Filtered universe size: {len(ranked)}")
    return ranked


def load_or_build_candidate_stocks():
    trading212_symbols = load_trading212_symbols()

    # Try cached first
    if USE_CACHED_STOCKS:
        try:
            symbols = (
                pd.read_csv("stocks.csv")
                .iloc[:, 0]
                .dropna()
                .astype(str)
                .str.upper()
                .tolist()
            )

            if trading212_symbols is not None:
                before = len(symbols)
                symbols = [s for s in symbols if s in trading212_symbols]
                print(f"✅ Filtered cached stocks: {before} -> {len(symbols)}")

            symbols = symbols[:MAX_CANDIDATES]

            if symbols:
                print(f"✅ Loaded {len(symbols)} cached stocks")
                return symbols

        except Exception:
            print("⚠️ Failed to load cached stocks, rebuilding...")

    # Build from Alpaca universe
    ranked = filter_stocks(get_stock_universe())

    # 🔥 KEY LINE — FILTER BY TRADING212
    if trading212_symbols is not None:
        before = len(ranked)
        ranked = [
            row for row in ranked
            if row["symbol"].upper() in trading212_symbols
        ]
        print(f"✅ Filtered Alpaca universe by Trading212: {before} -> {len(ranked)}")

    ranked = ranked[:MAX_CANDIDATES]
    symbols = [row["symbol"] for row in ranked]

    if not symbols:
        raise ValueError("No stocks left after Trading 212 filter.")

    pd.Series(symbols).to_csv("stocks.csv", index=False)

    print(f"✅ Saved {len(symbols)} filtered stocks to stocks.csv")

    return symbols


# ======================================================
# SHORTLIST
# ======================================================

def build_live_shortlist(symbols, max_live=MAX_LIVE_SHORTLIST):
    ranked = []
    print("⚡ Building live shortlist from snapshots...")

    for batch in chunked(symbols, BATCH_SIZE):
        snapshots = get_snapshots_batch(batch)

        for symbol in batch:
            try:
                snap = snapshots.get(symbol)
                if snap is None:
                    continue

                latest_minute_bar = getattr(snap, "minute_bar", None)
                daily_bar = getattr(snap, "daily_bar", None)
                prev_daily_bar = getattr(snap, "previous_daily_bar", None)

                if latest_minute_bar is None or daily_bar is None or prev_daily_bar is None:
                    continue

                price = float(daily_bar.close)
                minute_volume = float(getattr(latest_minute_bar, "volume", 0) or 0)
                prev_close = float(prev_daily_bar.close)
                if prev_close <= 0:
                    continue

                day_move_pct = ((price / prev_close) - 1) * 100

                if price < MIN_PRICE:
                    continue
                if minute_volume < MIN_SNAPSHOT_MINUTE_VOLUME:
                    continue
                if abs(day_move_pct) < MIN_DAY_MOVE_PCT:
                    continue

                activity_score = minute_volume * 0.7 + abs(day_move_pct) * 1000

                ranked.append({
                    "symbol": symbol,
                    "activity_score": activity_score
                })

            except Exception:
                continue

    deduped = {}
    for row in ranked:
        symbol = row["symbol"]
        if symbol not in deduped or row["activity_score"] > deduped[symbol]["activity_score"]:
            deduped[symbol] = row

    ranked = list(deduped.values())
    ranked.sort(key=lambda x: x["activity_score"], reverse=True)
    shortlist = [row["symbol"] for row in ranked[:max_live]]
    print(f"✅ Snapshot shortlist size: {len(shortlist)}")
    return shortlist


# ======================================================
# MODELS
# ======================================================

def build_classifier():
    return XGBClassifier(
        n_estimators=1200,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        reg_lambda=1.0,
        min_child_weight=5,
        random_state=42,
    )


def build_regressor():
    return XGBRegressor(
        n_estimators=1200,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        n_jobs=-1,
        reg_lambda=1.0,
        min_child_weight=5,
        random_state=42,
    )


def train_model():
    global clf_model, reg_model, clf_best_iteration, reg_best_iteration

    print("🧠 Training dual AI models...")

    training_symbols = stocks[:TRAINING_STOCKS]
    all_data = []

    for batch in chunked(training_symbols, BATCH_SIZE):
        print(f"📦 Training fetch batch: {batch}")
        batch_data = get_training_data_for_symbols(batch)

        for stock in batch:
            df = batch_data.get(stock, pd.DataFrame())
            if df.empty:
                continue

            df = prepare_features_train(df)
            if df.empty:
                continue

            df["symbol"] = stock
            all_data.append(df)

    if not all_data:
        raise ValueError("No training data available.")

    full_df = pd.concat(all_data, axis=0).sort_index()
    n = len(full_df)

    if n < MIN_TRAINING_ROWS:
        raise ValueError(f"Not enough training rows: {n}")

    X = full_df[FEATURE_COLUMNS].astype(np.float32)
    y_class = full_df["target"].astype(np.int32)
    y_reg = full_df["future_max_return"].astype(np.float32)

    split_1 = int(n * 0.70)
    split_2 = int(n * 0.85)

    X_train, X_val, X_test = X.iloc[:split_1], X.iloc[split_1:split_2], X.iloc[split_2:]
    y_class_train, y_class_val, y_class_test = y_class.iloc[:split_1], y_class.iloc[split_1:split_2], y_class.iloc[split_2:]
    y_reg_train, y_reg_val, y_reg_test = y_reg.iloc[:split_1], y_reg.iloc[split_1:split_2], y_reg.iloc[split_2:]

    if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
        raise ValueError(
            f"Invalid train/val/test split sizes: "
            f"{len(X_train)}, {len(X_val)}, {len(X_test)}"
        )

    clf_model = build_classifier()
    clf_model.fit(
        X_train,
        y_class_train,
        eval_set=[(X_val, y_class_val)],
        verbose=False,
    )

    reg_model = build_regressor()
    reg_model.fit(
        X_train,
        y_reg_train,
        eval_set=[(X_val, y_reg_val)],
        verbose=False,
    )

    clf_best_iteration = getattr(clf_model, "best_iteration", None)
    reg_best_iteration = getattr(reg_model, "best_iteration", None)

    val_prob = clf_model.predict_proba(X_val)[:, 1]
    test_prob = clf_model.predict_proba(X_test)[:, 1]

    clf_val_logloss = logistic_logloss(y_class_val, val_prob)
    clf_test_logloss = logistic_logloss(y_class_test, test_prob)
    clf_test_acc = accuracy_from_probs(y_class_test, test_prob, 0.5)
    clf_test_pos_rate = float(np.mean(test_prob >= BUY_PROBA_THRESHOLD))

    reg_val_pred = reg_model.predict(X_val)
    reg_test_pred = reg_model.predict(X_test)

    reg_val_rmse = rmse(y_reg_val, reg_val_pred)
    reg_test_rmse = rmse(y_reg_test, reg_test_pred)
    reg_test_mae = mae(y_reg_test, reg_test_pred)
    reg_test_pred_mean_pct = float(np.mean(reg_test_pred) * 100)

    append_csv(MODEL_REPORT_CSV, [
        now_utc().isoformat(), n, len(X_train), len(X_val), len(X_test),
        round(clf_val_logloss, 6), round(clf_test_logloss, 6), round(clf_test_acc, 6),
        round(clf_test_pos_rate, 6),
        round(reg_val_rmse, 6), round(reg_test_rmse, 6), round(reg_test_mae, 6),
        round(reg_test_pred_mean_pct, 4),
        BUY_PROBA_THRESHOLD, SELL_PROBA_THRESHOLD
    ])

    print(
        f"✅ Classifier trained on {n} rows | "
        f"val_logloss={clf_val_logloss:.4f} | test_logloss={clf_test_logloss:.4f} | "
        f"test_acc={clf_test_acc:.4f} | best_iteration={clf_best_iteration}"
    )
    print(
        f"✅ Regressor trained | "
        f"val_rmse={reg_val_rmse:.4f} | test_rmse={reg_test_rmse:.4f} | "
        f"test_mae={reg_test_mae:.4f} | avg_pred_upside={reg_test_pred_mean_pct:.2f}% | "
        f"best_iteration={reg_best_iteration}"
    )


def predict_trade_signal(latest_row: pd.Series):
    if clf_model is None or reg_model is None:
        raise ValueError("Models have not been trained.")

    X_live = latest_row[FEATURE_COLUMNS].to_numpy(dtype=np.float32).reshape(1, -1)

    entry_prob = float(clf_model.predict_proba(X_live)[0][1])
    expected_upside = float(reg_model.predict(X_live)[0])
    expected_upside = float(np.clip(expected_upside, REGRESSION_TARGET_CLIP_LOW, REGRESSION_TARGET_CLIP_HIGH))

    chosen_target_pct = choose_ai_target_pct(expected_upside)

    return entry_prob, expected_upside, chosen_target_pct


# ======================================================
# RISK / TRADING LOGIC
# ======================================================

def can_open_new_position(symbol):
    if current_positions_count() >= MAX_OPEN_POSITIONS:
        return False
    cooldown_until = cooldowns.get(symbol)
    if cooldown_until and time.time() < cooldown_until:
        return False
    return True


def calculate_position_size(price: float, atr_value: float) -> int:
    global equity

    if price <= 0 or atr_value <= 0:
        return 0

    stop_distance = max(STOP_ATR_MULTIPLIER * atr_value, price * MIN_STOP_PCT)
    risk_dollars = equity * RISK_PER_TRADE

    qty = floor(risk_dollars / stop_distance)

    max_capital_qty = floor((equity * 0.20) / price)
    qty = min(qty, max_capital_qty)
    qty = min(qty, MAX_SHARES_PER_TRADE)

    return max(qty, 0)

def send_signal_alert(symbol, price, prob, expected_upside, chosen_target_pct, latest, score):
    atr_value = float(latest["atr14"])
    volume_ratio = float(latest["volume_ma_ratio"])
    rsi = float(latest["RSI"])

    stop_distance = max(STOP_ATR_MULTIPLIER * atr_value, price * MIN_STOP_PCT)
    stop_price = price - stop_distance
    target_price = price * (1 + chosen_target_pct)

    strength = signal_strength(prob, expected_upside, volume_ratio)

    append_csv(ALERTS_CSV, [
        now_utc().isoformat(),
        symbol,
        round(price, 4),
        round(prob, 4),
        round(expected_upside * 100, 4),
        round(chosen_target_pct * 100, 4),
        round(stop_price, 4),
        round(target_price, 4),
        round(rsi, 2),
        round(volume_ratio, 2),
        round(atr_value, 4),
        round(score, 6),
        strength
    ])

    msg = (
        f"🟢 AI WATCHLIST SIGNAL: {symbol}\n"
        f"Strength: {strength}\n"
        f"Price: ${price:.2f}\n"
        f"Probability: {prob:.3f}\n"
        f"Expected upside: {expected_upside * 100:.2f}%\n"
        f"Suggested target: ${target_price:.2f} ({chosen_target_pct * 100:.2f}%)\n"
        f"Suggested stop: ${stop_price:.2f}\n"
        f"RSI: {rsi:.2f}\n"
        f"Volume ratio: {volume_ratio:.2f}\n"
        f"ATR14: {atr_value:.4f}\n"
        f"Score: {score:.4f}\n"
        f"Mode: NOTIFY ONLY — no trade placed"
    )

    print(msg)
    send_discord(msg)

    last_alert[symbol] = time.time()
    record_alert_today()

    return True

def open_position(symbol, price, prob, expected_upside, chosen_target_pct, latest):
    atr_value = float(latest["atr14"])
    qty = calculate_position_size(price, atr_value)

    if qty <= 0:
        print(f"{symbol} skipped - calculated qty <= 0")
        return False

    stop_distance = max(STOP_ATR_MULTIPLIER * atr_value, price * MIN_STOP_PCT)
    target_distance = price * chosen_target_pct

    stop_price = price - stop_distance
    target_price = price + target_distance

    # Trailing stop is disabled at entry.
    # It activates only after TRAIL_ACTIVATION_PCT profit.
    trailing_stop = None

    stop_pct = ((price - stop_price) / price) * 100
    target_pct = ((target_price - price) / price) * 100

    portfolio[symbol] = {
        "status": "LONG",
        "entry_time": now_utc().isoformat(),
        "entry_timestamp": time.time(),
        "entry_price": price,
        "qty": qty,
        "entry_prob": prob,
        "expected_upside": expected_upside,
        "chosen_target_pct": chosen_target_pct,
        "stop_price": stop_price,
        "target_price": target_price,
        "trailing_stop": trailing_stop,
        "highest_price": price,
        "trail_active": False,
    }

    append_csv(SIGNALS_CSV, [
        now_utc().isoformat(),
        symbol,
        "BUY",
        round(price, 4),
        round(prob, 4),
        round(expected_upside * 100, 4),
        round(chosen_target_pct * 100, 4),
        round(float(latest["RSI"]), 2),
        bool(latest["MA5"] > latest["MA10"]),
        bool(latest["MA10"] > latest["MA50"]),
        round(stop_price, 4),
        round(target_price, 4)
    ])

    msg = (
        f"🟢 BUY {symbol}\n"
        f"Prob: {prob:.3f} | Price: {price:.2f} | Qty: {qty} | "
        f"RSI: {float(latest['RSI']):.2f} | "
        f"VolRatio: {float(latest['volume_ma_ratio']):.2f} | "
        f"AI Upside: {expected_upside * 100:.2f}% | "
        f"Target Used: {chosen_target_pct * 100:.2f}% | "
        f"Stop: {stop_price:.2f} ({stop_pct:.2f}%) | "
        f"Target: {target_price:.2f} ({target_pct:.2f}%) | "
        f"Trail activates after +{TRAIL_ACTIVATION_PCT * 100:.2f}%"
    )

    print(msg)
    send_discord(msg)

    return True


def close_position(symbol, price, reason):
    global equity, closed_trades_this_cycle, realized_pnl_this_cycle

    pos = portfolio.get(symbol)
    if not pos or pos.get("status") != "LONG":
        return False

    qty = pos["qty"]
    entry_price = pos["entry_price"]
    pnl = (price - entry_price) * qty
    ret_pct = (price / entry_price - 1) * 100

    equity += pnl
    realized_pnl_this_cycle += pnl

    trade_summary = {
        "symbol": symbol,
        "entry_price": entry_price,
        "exit_price": price,
        "qty": qty,
        "pnl": pnl,
        "ret_pct": ret_pct,
        "reason": reason,
    }
    closed_trades_this_cycle.append(trade_summary)

    append_csv(TRADES_CSV, [
        pos["entry_time"], now_utc().isoformat(), symbol, qty,
        round(entry_price, 4), round(price, 4),
        round(pnl, 2), round(ret_pct, 3),
        round(pos["entry_prob"], 4),
        round(pos.get("expected_upside", 0.0) * 100, 4),
        round(pos.get("chosen_target_pct", 0.0) * 100, 4),
        reason
    ])

    msg = (
        f"🔴 SELL {symbol}\n"
        f"Reason: {reason} | Exit: {price:.2f} | "
        f"PnL: {pnl:.2f} | Return: {ret_pct:.2f}% | Equity: {equity:.2f}"
    )
    print(msg)
    send_discord(msg)

    portfolio.pop(symbol, None)
    cooldowns[symbol] = time.time() + POST_EXIT_COOLDOWN_SECONDS
    return True


def estimate_unrealized_pnl():
    total_unrealized = 0.0
    open_count = 0

    for symbol, pos in portfolio.items():
        if pos.get("status") != "LONG":
            continue

        cached = bar_cache.get(symbol)
        if cached is None or cached.empty:
            continue

        try:
            last_price = float(cached["close"].iloc[-1])
            pnl = (last_price - pos["entry_price"]) * pos["qty"]

            total_unrealized += pnl
            open_count += 1
        except Exception:
            continue

    return total_unrealized, open_count


def update_open_position(symbol, latest, prob):
    pos = portfolio.get(symbol)

    if not pos or pos.get("status") != "LONG":
        return

    price = float(latest["close"])
    atr_value = float(latest["atr14"])

    entry_price = float(pos["entry_price"])
    profit_pct = (price / entry_price) - 1
    held_seconds = time.time() - float(pos.get("entry_timestamp", time.time()))

    if price > pos["highest_price"]:
        pos["highest_price"] = price

    # Hard stop always active.
    if price <= pos["stop_price"]:
        close_position(symbol, price, "hard_stop")
        return

    # Take profit always active.
    if price >= pos["target_price"]:
        close_position(symbol, price, "ai_take_profit")
        return

    # Do not trail immediately.
    # Activate trailing stop only once trade has moved in your favour.
    if profit_pct >= TRAIL_ACTIVATION_PCT:
        trailing_distance = max(
            TRAIL_STOP_ATR_MULTIPLIER * atr_value,
            price * MIN_STOP_PCT
        )

        new_trailing_stop = pos["highest_price"] - trailing_distance

        if not pos.get("trail_active"):
            pos["trailing_stop"] = new_trailing_stop
            pos["trail_active"] = True
            print(f"{symbol} trailing stop activated at {new_trailing_stop:.2f}")
        else:
            pos["trailing_stop"] = max(pos["trailing_stop"], new_trailing_stop)

    if pos.get("trail_active") and pos.get("trailing_stop") is not None:
        if price <= pos["trailing_stop"]:
            close_position(symbol, price, "trailing_stop")
            return

    # Avoid model-exit panic selling too early.
    if held_seconds >= MIN_HOLD_SECONDS and prob <= SELL_PROBA_THRESHOLD:
        close_position(symbol, price, "model_exit")
        return


# ======================================================
# REPORTING
# ======================================================

def init_scan_stats():
    return {
        "total": 0,
        "prob_pass": 0,
        "upside_pass": 0,
        "ma_pass": 0,
        "trend_pass": 0,
        "vol_pass": 0,
        "atr_pass": 0,
        "rsi_pass": 0,
        "candidate_pass": 0,
        "entry_pass": 0,
        "max_prob": 0.0,
        "max_expected_upside": 0.0,
    }


def print_cycle_summary(scan_stats):
    unrealized_pnl, open_count = estimate_unrealized_pnl()

    print("\n📊 Scan summary")
    print(f"Total scanned: {scan_stats['total']}")
    print(f"Prob pass: {scan_stats['prob_pass']}")
    print(f"Upside pass: {scan_stats['upside_pass']}")
    print(f"MA pass: {scan_stats['ma_pass']}")
    print(f"Trend pass: {scan_stats['trend_pass']}")
    print(f"Volume pass: {scan_stats['vol_pass']}")
    print(f"ATR pass: {scan_stats['atr_pass']}")
    print(f"RSI pass: {scan_stats['rsi_pass']}")
    print(f"Candidate pass: {scan_stats['candidate_pass']}")
    print(f"Entries triggered: {scan_stats['entry_pass']}")
    print(f"Max probability seen: {scan_stats['max_prob']:.3f}")
    print(f"Max AI expected upside: {scan_stats['max_expected_upside'] * 100:.2f}%")

    print("\n📉 Exit summary")
    print(f"Closed trades this cycle: {len(closed_trades_this_cycle)}")
    print(f"Realized PnL this cycle: {realized_pnl_this_cycle:.2f}")
    print(f"Unrealized PnL estimate: {unrealized_pnl:.2f}")
    print(f"Open positions count: {open_count}")

    if closed_trades_this_cycle:
        print("\n🧾 Closed trades this cycle")
        for trade in closed_trades_this_cycle:
            print(
                f"{trade['symbol']} | "
                f"Entry {trade['entry_price']:.2f} -> Exit {trade['exit_price']:.2f} | "
                f"Qty {trade['qty']} | "
                f"PnL {trade['pnl']:.2f} | "
                f"Return {trade['ret_pct']:.2f}% | "
                f"Reason {trade['reason']}"
            )

    print("\n📌 Open positions")
    if portfolio:
        for symbol, pos in portfolio.items():
            if pos.get("status") == "LONG":
                print(
                    f"{symbol} | Entry {pos['entry_price']:.2f} | "
                    f"Qty {pos['qty']} | Stop {pos['stop_price']:.2f} | "
                    f"Target {pos['target_price']:.2f} | "
                    f"AI Upside {pos.get('expected_upside', 0.0) * 100:.2f}% | "
                    f"Target Used {pos.get('chosen_target_pct', 0.0) * 100:.2f}%"
                )
    else:
        print("None")

    print(f"\n💰 Equity estimate: {equity:.2f}")


# ======================================================
# STARTUP
# ======================================================

stocks = load_or_build_candidate_stocks()
train_model()

# ======================================================
# PRE-MARKET SCANNER
# ======================================================

def calculate_premarket_features(symbol, df, snapshot):
    if df.empty or len(df) < 5:
        return None

    daily_bar = getattr(snapshot, "daily_bar", None)
    prev_daily_bar = getattr(snapshot, "previous_daily_bar", None)

    if daily_bar is None or prev_daily_bar is None:
        return None

    prev_close = float(prev_daily_bar.close)

    if prev_close <= 0:
        return None

    premarket_open = float(df["open"].iloc[0])
    premarket_high = float(df["high"].max())
    premarket_low = float(df["low"].min())
    premarket_last = float(df["close"].iloc[-1])
    premarket_volume = float(df["volume"].sum())

    premarket_move_pct = ((premarket_last / premarket_open) - 1) * 100
    gap_pct = ((premarket_last / prev_close) - 1) * 100
    range_pct = ((premarket_high / premarket_low) - 1) * 100 if premarket_low > 0 else 0

    return {
        "symbol": symbol,
        "price": premarket_last,
        "prev_close": prev_close,
        "premarket_open": premarket_open,
        "premarket_high": premarket_high,
        "premarket_low": premarket_low,
        "premarket_volume": premarket_volume,
        "premarket_move_pct": premarket_move_pct,
        "gap_pct": gap_pct,
        "range_pct": range_pct,
    }


def premarket_score(row):
    volume_score = np.log1p(row["premarket_volume"])
    move_score = max(row["premarket_move_pct"], 0)
    gap_score = max(row["gap_pct"], 0)
    range_score = max(row["range_pct"], 0)

    return (
        move_score * 2.0 +
        gap_score * 1.5 +
        range_score * 0.5 +
        volume_score
    )


def send_premarket_alert(row):
    symbol = row["symbol"]
    price = row["price"]

    stop_price = price * 0.97
    target_price = price * 1.05

    append_csv(ALERTS_CSV, [
        now_utc().isoformat(),
        symbol,
        round(price, 4),
        "",
        "",
        5.0,
        round(stop_price, 4),
        round(target_price, 4),
        "",
        "",
        "",
        round(row["score"], 6),
        "PREMARKET"
    ])

    msg = (
        f"🌅 PRE-MARKET WATCHLIST: {symbol}\n"
        f"Price: ${price:.2f}\n"
        f"Gap from previous close: {row['gap_pct']:.2f}%\n"
        f"Pre-market move: {row['premarket_move_pct']:.2f}%\n"
        f"Pre-market volume: {row['premarket_volume']:,.0f}\n"
        f"Pre-market range: {row['range_pct']:.2f}%\n"
        f"Suggested limit area: near ${price:.2f}\n"
        f"Example stop: ${stop_price:.2f}\n"
        f"Example target: ${target_price:.2f}\n"
        f"Score: {row['score']:.2f}\n"
        f"Mode: PRE-MARKET WATCHLIST — no market order placed"
    )

    print(msg)
    send_discord(msg)

    last_alert[symbol] = time.time()
    record_alert_today()


def run_premarket_scan():
    print("🌅 Running pre-market prediction scan...")

    if not can_alert_today():
        print("Daily alert limit reached.")
        return

    shortlist = stocks[:MAX_LIVE_SHORTLIST]

    candidates = []

    for batch in chunked(shortlist, BATCH_SIZE):
        print(f"📦 Pre-market batch: {batch}")

        snapshots = get_snapshots_batch(batch)
        bars = get_premarket_bars(batch)

        for symbol in batch:
            try:
                if not can_send_new_alert(symbol):
                    continue

                df = bars.get(symbol, pd.DataFrame())
                snap = snapshots.get(symbol)

                if snap is None or df.empty:
                    continue

                row = calculate_premarket_features(symbol, df, snap)

                if row is None:
                    continue

                if row["price"] < MIN_PRICE:
                    continue

                if row["premarket_volume"] < PREMARKET_MIN_VOLUME:
                    continue

                if row["premarket_move_pct"] < PREMARKET_MIN_MOVE_PCT:
                    continue

                if row["gap_pct"] < PREMARKET_MIN_GAP_PCT:
                    continue

                row["score"] = premarket_score(row)
                candidates.append(row)

                print(
                    f"{symbol} PREMARKET CANDIDATE | "
                    f"Price {row['price']:.2f} | "
                    f"Gap {row['gap_pct']:.2f}% | "
                    f"Move {row['premarket_move_pct']:.2f}% | "
                    f"Vol {row['premarket_volume']:,.0f} | "
                    f"Score {row['score']:.2f}"
                )

            except Exception as e:
                print(f"{symbol} premarket error: {e}")

    candidates.sort(key=lambda x: x["score"], reverse=True)
    selected = candidates[:PREMARKET_MAX_ALERTS]

    print("\n🏁 Top pre-market candidates")
    for row in selected:
        print(
            f"{row['symbol']} | "
            f"Score {row['score']:.2f} | "
            f"Price {row['price']:.2f} | "
            f"Gap {row['gap_pct']:.2f}% | "
            f"Move {row['premarket_move_pct']:.2f}% | "
            f"Vol {row['premarket_volume']:,.0f}"
        )

    if not selected:
        print("🟡 No pre-market candidates found.")
        send_discord("🟡 NO PRE-MARKET WATCHLIST CANDIDATES")
        return

    for row in selected:
        send_premarket_alert(row)

# ======================================================
# MAIN LOOP
# ======================================================

while True:
    print("\n🔄 Running scan...\n")
    
    print(f"Market time: {market_now()}")
    print(f"is_premarket(): {is_premarket()}")
    print(f"ENABLE_PREMARKET_SCAN: {ENABLE_PREMARKET_SCAN}")

    if ENABLE_PREMARKET_SCAN and is_premarket():
        run_premarket_scan()
        print("\n⏳ Sleeping...\n")
        time.sleep(SCAN_INTERVAL_SECONDS)
        continue

    if not is_market_open_for_alerts():
        print("⏸️ Market is closed. No alerts will be sent.")
        send_discord("⏸️ Market closed — scanner paused")
        time.sleep(SCAN_INTERVAL_SECONDS)
        continue

    signals_found = False
    entry_candidates = []

    closed_trades_this_cycle = []
    realized_pnl_this_cycle = 0.0

    scan_stats = init_scan_stats()

    live_shortlist = build_live_shortlist(stocks, max_live=MAX_LIVE_SHORTLIST)

    if not live_shortlist:
        print("⚠️ No active snapshot shortlist found.")
        send_discord("🟡 NO ACTIVE SHORTLIST — HOLDING")
        print_cycle_summary(scan_stats)
        print("\n⏳ Sleeping...\n")
        time.sleep(SCAN_INTERVAL_SECONDS)
        continue

    for batch in chunked(live_shortlist, BATCH_SIZE):
        print(f"📦 Scan batch: {batch}")
        batch_data = get_recent_bars_for_scan(batch)

        for stock in batch:
            try:
                df = batch_data.get(stock, pd.DataFrame())

                if df.empty or len(df) < MIN_LIVE_BARS:
                    print(f"{stock} skipped - not enough data")
                    continue

                df = prepare_features_live(df)
                if df.empty:
                    print(f"{stock} skipped - feature prep returned empty")
                    continue

                latest = df.iloc[-1]
                price = float(latest["close"])
                prob, expected_upside, chosen_target_pct = predict_trade_signal(latest)

                rsi = float(latest["RSI"])
                ma_signal = bool(latest["MA5"] > latest["MA10"])
                trend_filter = bool(latest["MA10"] > latest["MA50"])
                volume_filter = float(latest["volume_ma_ratio"]) >= 1.2
                atr_filter = float(latest["atr14"]) > 0
                upside_filter = expected_upside >= MIN_EXPECTED_UPSIDE_FOR_ENTRY

                # Avoid buying the very top of an aggressive candle.
                not_extended_filter = float(latest["range_pos"]) < 0.85

                # Avoid weak trend/chop.
                strong_trend_filter = (
                bool(latest["MA5"] > latest["MA10"]) and
                bool(latest["MA10"] > latest["MA50"]) and
                float(latest["dist_ma10"]) > 0
)

                now_ts = time.time()

                scan_stats["total"] += 1
                scan_stats["max_prob"] = max(scan_stats["max_prob"], prob)
                scan_stats["max_expected_upside"] = max(scan_stats["max_expected_upside"], expected_upside)

                if ENABLE_PAPER_TRACKING and portfolio.get(stock, {}).get("status") == "LONG":
                    update_open_position(stock, latest, prob)
                    continue

                entry_allowed = can_send_new_alert(stock)

                # Funnel-style stats.
                if prob >= BUY_PROBA_THRESHOLD:
                    scan_stats["prob_pass"] += 1

                    if upside_filter:
                        scan_stats["upside_pass"] += 1

                        if ma_signal:
                            scan_stats["ma_pass"] += 1

                            if trend_filter and strong_trend_filter and not_extended_filter:
                                scan_stats["trend_pass"] += 1

                                if volume_filter:
                                    scan_stats["vol_pass"] += 1

                                    if atr_filter:
                                        scan_stats["atr_pass"] += 1

                                        if rsi < 72:
                                            scan_stats["rsi_pass"] += 1

                                            if entry_allowed:
                                                # Score combines chance of entry success, estimated upside, and current volume activity.
                                                capped_upside_for_score = min(max(expected_upside, 0.0), MAX_AI_TARGET_PCT)
                                                score = prob * capped_upside_for_score * float(latest["volume_ma_ratio"])

                                                entry_candidates.append({
                                                    "symbol": stock,
                                                    "price": price,
                                                    "prob": prob,
                                                    "expected_upside": expected_upside,
                                                    "chosen_target_pct": chosen_target_pct,
                                                    "latest": latest,
                                                    "score": score,
                                                    "time": now_ts,
                                                })
                                                scan_stats["candidate_pass"] += 1

                                                print(
                                                    f"{stock} CANDIDATE | "
                                                    f"Prob {prob:.3f} | "
                                                    f"AI Upside {expected_upside * 100:.2f}% | "
                                                    f"TargetUsed {chosen_target_pct * 100:.2f}% | "
                                                    f"Score {score:.4f} | "
                                                    f"Price {price:.2f} | "
                                                    f"RSI {rsi:.2f} | "
                                                    f"VolRatio {float(latest['volume_ma_ratio']):.2f}"
                                                )
                                                continue

                reasons = []
                if not entry_allowed:
                    reasons.append("position/cooldown limit")
                if prob < BUY_PROBA_THRESHOLD:
                    reasons.append(f"prob<{BUY_PROBA_THRESHOLD:.2f}")
                if not upside_filter:
                    reasons.append(f"AI_upside<{MIN_EXPECTED_UPSIDE_FOR_ENTRY * 100:.2f}%")
                if not ma_signal:
                    reasons.append("MA5<=MA10")
                if not trend_filter:
                    reasons.append("MA10<=MA50")
                if not strong_trend_filter:
                    reasons.append("weak trend")
                if not not_extended_filter:
                    reasons.append("extended candle")
                if not volume_filter:
                    reasons.append("vol_ratio<1.2")
                if not atr_filter:
                    reasons.append("ATR<=0")
                if rsi >= 72:
                    reasons.append("RSI>=72")

                reason_text = ", ".join(reasons) if reasons else "no entry"
                print(
                    f"{stock} HOLD | Prob {prob:.3f} | "
                    f"AI Upside {expected_upside * 100:.2f}% | "
                    f"TargetUsed {chosen_target_pct * 100:.2f}% | "
                    f"RSI {rsi:.2f} | {reason_text}"
                )

            except Exception as e:
                print(stock, "error:", e)
                send_discord(f"⚠️ ERROR on {stock}: {e}")

    entry_candidates.sort(key=lambda x: x["score"], reverse=True)
    selected_candidates = entry_candidates[:MAX_ALERTS_PER_SCAN]

    selected_candidates.sort(
        key=lambda x: (x["prob"], x["expected_upside"], x["score"]),
        reverse=True
    )

    print("\n🏁 Top entry candidates by AI score")
    for c in entry_candidates[:10]:
        print(
            f"{c['symbol']} | Score {c['score']:.4f} | "
            f"Prob {c['prob']:.3f} | "
            f"AI Upside {c['expected_upside'] * 100:.2f}% | "
            f"TargetUsed {c['chosen_target_pct'] * 100:.2f}% | "
            f"Price {c['price']:.2f} | "
            f"VolRatio {float(c['latest']['volume_ma_ratio']):.2f}"
        )

    print("\n📨 Selected alerts in probability order")
    for c in selected_candidates:
        print(
            f"{c['symbol']} | Prob {c['prob']:.3f} | "
            f"AI Upside {c['expected_upside'] * 100:.2f}% | "
            f"TargetUsed {c['chosen_target_pct'] * 100:.2f}% | "
            f"Score {c['score']:.4f}"
        )

    for candidate in selected_candidates:
        if send_signal_alert(
            candidate["symbol"],
            candidate["price"],
            candidate["prob"],
            candidate["expected_upside"],
            candidate["chosen_target_pct"],
            candidate["latest"],
            candidate["score"]
        ):
            signals_found = True
            scan_stats["entry_pass"] += 1

    if not signals_found:
        send_discord("🟡 NO NEW ENTRY SIGNALS")

    print_cycle_summary(scan_stats)

    print("\n⏳ Sleeping...\n")
    time.sleep(SCAN_INTERVAL_SECONDS)
