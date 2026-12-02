"""Unit I: event-sourced order book, file parsers and Pandas bar construction."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal
import argparse
import json
import pandas as pd

Side = Literal["BID", "ASK"]
Action = Literal["ADD", "CANCEL", "TRADE"]

class OutOfSequenceError(ValueError):
    """Raised when an exchange event arrives earlier than the last accepted event."""

@dataclass(frozen=True)
class BookEvent:
    timestamp: datetime
    symbol: str
    side: Side
    action: Action
    price: float
    size: int
    order_id: str

    @classmethod
    def from_mapping(cls, row: dict) -> "BookEvent":
        event = cls(
            timestamp=pd.Timestamp(row["timestamp"]).to_pydatetime(),
            symbol=str(row["symbol"]), side=str(row["side"]).upper(),
            action=str(row["action"]).upper(), price=float(row["price"]),
            size=int(row["size"]), order_id=str(row["order_id"])
        )
        if event.side not in ("BID", "ASK") or event.action not in ("ADD", "CANCEL", "TRADE"):
            raise ValueError(f"Invalid side/action in event: {row}")
        if event.price <= 0 or event.size <= 0:
            raise ValueError("Price and size must be positive")
        return event

class LimitOrderBook:
    """Price-level book with an append-only event history."""
    def __init__(self):
        self.bids: dict[float, int] = {}
        self.asks: dict[float, int] = {}
        self.last_timestamp: datetime | None = None
        self.history: list[BookEvent] = []

    def apply(self, event: BookEvent):
        if self.last_timestamp and event.timestamp < self.last_timestamp:
            raise OutOfSequenceError(
                f"Event {event.timestamp} precedes {self.last_timestamp}"
            )
        levels = self.bids if event.side == "BID" else self.asks
        current = levels.get(event.price, 0)
        if event.action == "ADD":
            levels[event.price] = current + event.size
        else:
            # A cancel/trade cannot remove more displayed size than exists.
            remaining = max(0, current - event.size)
            if remaining:
                levels[event.price] = remaining
            else:
                levels.pop(event.price, None)
        self.last_timestamp = event.timestamp
        self.history.append(event)

    def best_bid(self):
        return max(self.bids) if self.bids else None

    def best_ask(self):
        return min(self.asks) if self.asks else None

    def snapshot(self, depth: int = 5) -> dict:
        bid_prices = sorted(self.bids, reverse=True)[:depth]
        ask_prices = sorted(self.asks)[:depth]
        bid_qty = sum(self.bids[p] for p in bid_prices)
        ask_qty = sum(self.asks[p] for p in ask_prices)
        bb, ba = self.best_bid(), self.best_ask()
        mid = (bb + ba) / 2 if bb is not None and ba is not None else None
        spread = ba - bb if bb is not None and ba is not None else None
        imbalance = ((bid_qty - ask_qty) / (bid_qty + ask_qty)
                     if bid_qty + ask_qty else 0.0)
        return {"best_bid": bb, "best_ask": ba, "mid_price": mid,
                "spread": spread, "bid_depth": bid_qty, "ask_depth": ask_qty,
                "imbalance": imbalance,
                "bid_prices": bid_prices, "ask_prices": ask_prices,
                "bid_sizes": [self.bids[p] for p in bid_prices],
                "ask_sizes": [self.asks[p] for p in ask_prices]}

def read_events(path: str | Path) -> list[BookEvent]:
    path = Path(path)
    if path.suffix.lower() in (".jsonl", ".ndjson"):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        rows = pd.read_csv(path).to_dict("records")
    events = [BookEvent.from_mapping(row) for row in rows]
    return sorted(events, key=lambda e: e.timestamp)

def replay(events: list[BookEvent], depth: int = 5) -> pd.DataFrame:
    book = LimitOrderBook()
    rows = []
    for event in events:
        book.apply(event)
        snap = book.snapshot(depth)
        rows.append({"timestamp": event.timestamp, "symbol": event.symbol,
                     "event_action": event.action, "event_side": event.side,
                     "trade_size": event.size if event.action == "TRADE" else 0,
                     **snap})
    return pd.DataFrame(rows)

def make_bars(ticks: pd.DataFrame, rule: str = "1s"):
    valid = ticks.dropna(subset=["mid_price"]).copy().set_index("timestamp")
    ohlcv = valid["mid_price"].resample(rule).ohlc()
    volume = valid["trade_size"].resample(rule).sum().rename("volume")
    imb = valid["imbalance"].resample(rule).mean().rename("imbalance")
    spread = valid["spread"].resample(rule).mean().rename("spread")
    bars = pd.concat([ohlcv, volume, imb, spread], axis=1).dropna(subset=["close"])
    bars.index.name = "timestamp"
    return bars.reset_index()

def make_imbalance_bars(ticks: pd.DataFrame, threshold: float = 0.15):
    """Close a bar when cumulative signed displayed imbalance crosses threshold."""
    frame = ticks.dropna(subset=["mid_price"]).copy()
    frame["signed_flow"] = frame["imbalance"].fillna(0)
    frame["bucket"] = (frame["signed_flow"].cumsum() // threshold).astype(int)
    out = frame.groupby("bucket").agg(
        timestamp=("timestamp", "last"), open=("mid_price", "first"),
        high=("mid_price", "max"), low=("mid_price", "min"),
        close=("mid_price", "last"), volume=("trade_size", "sum"),
        imbalance=("imbalance", "mean"), spread=("spread", "mean")
    ).reset_index(drop=True)
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/events.csv")
    args = parser.parse_args()
    ticks = replay(read_events(args.input))
    from src.config import OUTPUT_DIR
    ticks.to_csv(OUTPUT_DIR / "event_snapshots.csv", index=False)
    make_bars(ticks).to_csv(OUTPUT_DIR / "ohlcv_1s.csv", index=False)
    make_imbalance_bars(ticks).to_csv(OUTPUT_DIR / "imbalance_bars.csv", index=False)
    print(f"Replayed {len(ticks)} events.")
if __name__ == "__main__":
    main()
