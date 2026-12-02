"""Unit V: optional PySpark flatMap -> Parquet and TensorFlow CRNN model."""
import argparse, json
from pathlib import Path
import pandas as pd
import numpy as np
from src.config import OUTPUT_DIR

def parse_message(line):
    """Parse one CSV-like exchange message into a normalized tuple."""
    import csv
    try:
        row = next(csv.DictReader([line], fieldnames=[
            "timestamp", "symbol", "side", "action", "price", "size", "order_id"
        ]))
        if row["side"] not in ("BID", "ASK") or row["action"] not in ("ADD", "CANCEL", "TRADE"):
            return []
        return [(row["timestamp"], row["symbol"], row["side"], row["action"],
                 float(row["price"]), int(row["size"]), row["order_id"])]
    except Exception:
        return []

def spark_flatmap_to_parquet(csv_path, output_path):
    """Distributed parsing using Spark RDD.flatMap; requires Java + PySpark."""
    from pyspark.sql import SparkSession
    spark = SparkSession.builder.appName("LOB-Microstructure-Audit").getOrCreate()
    sc = spark.sparkContext
    lines = sc.textFile(str(csv_path))
    header = lines.first()
    parsed = lines.filter(lambda line: line != header).flatMap(parse_message)
    columns = ["timestamp", "symbol", "side", "action", "price", "size", "order_id"]
    spark.createDataFrame(parsed, columns).write.mode("overwrite").parquet(str(output_path))
    spark.stop()

def make_windows(features, lookback=20):
    x = features[["imbalance", "spread", "mid_return"]].fillna(0).to_numpy(np.float32)
    y = (features["target_return"].fillna(0).to_numpy() > 0).astype(np.int32)
    X, Y = [], []
    for i in range(lookback, len(x)):
        X.append(x[i-lookback:i])
        Y.append(y[i])
    return np.asarray(X, np.float32), np.asarray(Y, np.int32)

def train_crnn(features_csv, model_path):
    """Optional Conv1D + recurrent classifier for next-bar direction."""
    import tensorflow as tf
    from src.unit2_forecasting import build_features
    bars = pd.read_csv(features_csv)
    features = bars if "target_return" in bars else build_features(bars)
    X, y = make_windows(features)
    if len(X) < 20:
        raise ValueError("Not enough rows to train CRNN; provide more tick data.")
    split = int(len(X) * .8)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=X.shape[1:]),
        tf.keras.layers.Conv1D(32, 3, padding="causal", activation="relu"),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.GRU(32),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(X[:split], y[:split], validation_data=(X[split:], y[split:]),
              epochs=8, batch_size=32, verbose=1)
    model.save(model_path)
    return {"test_accuracy": float(model.evaluate(X[split:], y[split:], verbose=0)[1])}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/raw/events.csv")
    p.add_argument("--spark", action="store_true")
    p.add_argument("--train-crnn", action="store_true")
    args = p.parse_args()
    if args.spark:
        spark_flatmap_to_parquet(args.input, OUTPUT_DIR / "parsed_events.parquet")
    if args.train_crnn:
        metrics = train_crnn(OUTPUT_DIR / "features.csv", OUTPUT_DIR / "lob_crnn.keras")
        (OUTPUT_DIR / "crnn_metrics.json").write_text(json.dumps(metrics, indent=2))
        print(metrics)
    if not args.spark and not args.train_crnn:
        print("Use --spark and/or --train-crnn to run the optional Unit V workflows.")
if __name__ == "__main__":
    main()
