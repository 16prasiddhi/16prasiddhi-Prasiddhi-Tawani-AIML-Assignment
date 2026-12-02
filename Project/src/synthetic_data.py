"""Create reproducible synthetic bid/ask event messages for demonstration."""
import numpy as np
import pandas as pd
from src.config import RAW_DIR

def generate_events(n=5000, seed=7):
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2026-01-05 09:15:00")
    mid = 100.0
    rows = []
    bid_qty, ask_qty = 100, 100
    for i in range(n):
        mid += rng.normal(0, 0.006) + (bid_qty - ask_qty) * 0.000002
        mid = max(1, mid)
        spread = 0.02
        side = "BID" if rng.random() < 0.5 else "ASK"
        action = rng.choice(["ADD", "CANCEL", "TRADE"], p=[0.55, 0.2, 0.25])
        price = round(mid - spread/2, 2) if side == "BID" else round(mid + spread/2, 2)
        size = int(rng.integers(1, 25))
        if side == "BID":
            bid_qty = max(1, bid_qty + (size if action == "ADD" else -size))
        else:
            ask_qty = max(1, ask_qty + (size if action == "ADD" else -size))
        rows.append({
            "timestamp": (t0 + pd.Timedelta(milliseconds=100*i)).isoformat(),
            "symbol": "DEMO", "side": side, "action": action,
            "price": price, "size": size, "order_id": f"ORD{i:07d}"
        })
    df = pd.DataFrame(rows)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_DIR / "events.csv", index=False)
    return RAW_DIR / "events.csv"

if __name__ == "__main__":
    print(generate_events())
