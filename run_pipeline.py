"""Run the end-to-end educational LOB alpha pipeline."""
import argparse, json
import pandas as pd
from src.config import OUTPUT_DIR
from src.synthetic_data import generate_events
from src.unit1_orderbook import read_events, replay, make_bars, make_imbalance_bars
from src.unit2_forecasting import build_features, fit_models, try_arimax
from src.unit3_tensor_ops import depth_tensor, compare_memory_layout
from src.unit4_storage_viz import write_hdf5, plot_dashboard

def main():
    parser = argparse.ArgumentParser(description="LOB Alpha pipeline")
    parser.add_argument("--events", type=int, default=5000)
    parser.add_argument("--input", default=None, help="Optional existing event CSV/JSONL")
    args = parser.parse_args()

    source = args.input or generate_events(args.events)
    events = read_events(source)
    ticks = replay(events)
    bars = make_bars(ticks)
    imbalance_bars = make_imbalance_bars(ticks)

    ticks.to_csv(OUTPUT_DIR / "event_snapshots.csv", index=False)
    bars.to_csv(OUTPUT_DIR / "ohlcv_1s.csv", index=False)
    imbalance_bars.to_csv(OUTPUT_DIR / "imbalance_bars.csv", index=False)

    features = build_features(bars)
    features.to_csv(OUTPUT_DIR / "features.csv", index=False)
    if len(features) >= 30:
        metrics, (y, X) = fit_models(features)
        metrics["ARIMAX"] = try_arimax(y, X)
    else:
        metrics = {"warning": "Insufficient bars for model evaluation; increase --events."}
    (OUTPUT_DIR / "model_metrics.json").write_text(json.dumps(metrics, indent=2))

    # Capture the depth arrays from the replayed snapshots.
    tensor = depth_tensor(ticks.to_dict("records"), levels=5)
    write_hdf5(ticks, OUTPUT_DIR / "depth_snapshots.h5")
    plot_dashboard(ticks, OUTPUT_DIR / "lob_dashboard.png")

    summary = {
        "source": str(source), "events": len(events), "snapshots": len(ticks),
        "ohlcv_bars": len(bars), "imbalance_bars": len(imbalance_bars),
        "depth_tensor_shape": list(tensor.shape),
        "memory_layout_benchmark": compare_memory_layout(),
        "outputs": str(OUTPUT_DIR)
    }
    (OUTPUT_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
    print("\nPipeline complete. See outputs/lob_dashboard.png and outputs/model_metrics.json")

if __name__ == "__main__":
    main()
