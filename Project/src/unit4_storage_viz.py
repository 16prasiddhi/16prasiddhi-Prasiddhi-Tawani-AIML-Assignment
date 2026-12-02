"""Unit IV: HDF5 chunking, structured arrays, VWAP/Amihud and plots."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.unit1_orderbook import read_events, replay
from src.config import OUTPUT_DIR

TICK_DTYPE = np.dtype([
    ("timestamp_ns", "i8"), ("mid_price", "f8"),
    ("spread", "f8"), ("imbalance", "f8"),
    ("bid_depth", "i8"), ("ask_depth", "i8")
])

def to_structured(ticks):
    ts = pd.to_datetime(ticks["timestamp"]).astype("int64").to_numpy()
    arr = np.empty(len(ticks), dtype=TICK_DTYPE)
    for field, values in [
        ("timestamp_ns", ts), ("mid_price", ticks["mid_price"].fillna(0)),
        ("spread", ticks["spread"].fillna(0)), ("imbalance", ticks["imbalance"]),
        ("bid_depth", ticks["bid_depth"]), ("ask_depth", ticks["ask_depth"])
    ]:
        arr[field] = np.asarray(values)
    return arr

def write_hdf5(ticks, path, chunk_rows=1024):
    records = to_structured(ticks)
    with h5py.File(path, "w") as h5:
        h5.create_dataset("ticks", data=records, chunks=(min(chunk_rows, max(1, len(records))),),
                          compression="lzf")
        h5.attrs["description"] = "LOB event snapshots; structured dtype; LZF chunk compression"

def vwap(price, volume):
    price, volume = np.asarray(price, float), np.asarray(volume, float)
    total = volume.sum()
    return float(np.sum(price * volume) / total) if total else float("nan")

def amihud_illiquidity(returns, dollar_volume):
    r, dv = np.asarray(returns, float), np.asarray(dollar_volume, float)
    valid = dv > 0
    return float(np.mean(np.abs(r[valid]) / dv[valid])) if valid.any() else float("nan")

def plot_dashboard(ticks, output_path):
    df = ticks.dropna(subset=["mid_price"]).copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1, 1]})
    axes[0].plot(df["timestamp"], df["mid_price"], linewidth=0.8)
    axes[0].set_title("LOB mid-price")
    axes[1].plot(df["timestamp"], df["imbalance"], linewidth=0.7)
    axes[1].axhline(0, linewidth=0.6)
    axes[1].set_title("Order-book imbalance")
    heat = np.vstack([df["bid_depth"].to_numpy(), df["ask_depth"].to_numpy()])
    axes[2].imshow(heat, aspect="auto", interpolation="nearest")
    axes[2].set_yticks([0, 1], ["Bid depth", "Ask depth"])
    axes[2].set_title("Order-flow depth heatmap")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/raw/events.csv")
    args = p.parse_args()
    ticks = replay(read_events(args.input))
    write_hdf5(ticks, OUTPUT_DIR / "depth_snapshots.h5")
    plot_dashboard(ticks, OUTPUT_DIR / "lob_dashboard.png")
    print("Saved HDF5 snapshots and dashboard.")
if __name__ == "__main__":
    main()
