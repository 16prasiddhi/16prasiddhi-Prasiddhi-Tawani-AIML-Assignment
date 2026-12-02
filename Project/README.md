# LOB Alpha — High-Frequency Limit Order Book Microstructure & Alpha Forecasting Engine

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![Status](https://img.shields.io/badge/Project-Educational-informational) ![License](https://img.shields.io/badge/License-MIT-green)

A modular, educational implementation of a five-unit algorithmic-trading assignment. The project replays exchange-style events into a limit order book, creates microstructure features, benchmarks forecasting models, stores depth snapshots, and offers optional Spark and deep-learning workflows.

> **Data note:** The default workflow generates synthetic exchange events. Synthetic results are for software demonstration only and do not establish live-market predictive power or profitability.

## Features by assignment unit

| Unit | Topics | Project implementation |
|---|---|---|
| I | OOP, file I/O, exceptions, Pandas | Event-sourced order book, frozen dataclass events, out-of-sequence validation, CSV/JSONL parsing, 1-second OHLCV and imbalance bars |
| II | Patsy, statsmodels, scikit-learn | Formula-based mid-price return features, lagged imbalance/spread interaction, optional ARIMAX and Ljung–Box diagnostics, Ridge vs ElasticNet |
| III | Advanced NumPy, strides, ufuncs, Numba | 3-D depth tensor utilities, C-vs-Fortran memory-layout benchmark, `numpy.subtract.outer`, batched linear-system solver with optional Numba |
| IV | Structured arrays, `njit`, memmap/HDF5, visualization | Structured tick dtype, chunked LZF-compressed HDF5 snapshots, VWAP and Amihud calculations, price/imbalance/depth plots |
| V | PySpark and deep learning | Optional Spark RDD `flatMap` parser to Parquet and optional TensorFlow Conv1D-GRU short-horizon direction model |

## Repository structure

```text
LOB_Alpha_Project/
├── .github/workflows/tests.yml
├── data/raw/                 # Generated event data (not committed)
├── outputs/                  # Generated reports and plots (not committed)
├── src/
│   ├── config.py
│   ├── synthetic_data.py
│   ├── unit1_orderbook.py
│   ├── unit2_forecasting.py
│   ├── unit3_tensor_ops.py
│   ├── unit4_storage_viz.py
│   └── unit5_bigdata_dl.py
├── tests/test_orderbook.py
├── run_pipeline.py
├── requirements.txt
├── requirements-advanced.txt
├── CONTRIBUTING.md
└── LICENSE
```

## Quick start

Python 3.10–3.12 is recommended.

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/LOB-Alpha.git
cd LOB-Alpha
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate
```

### 3. Install core dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the full pipeline

```bash
python run_pipeline.py --events 5000
```

To process your own event file instead:

```bash
python run_pipeline.py --input path/to/events.csv
```

### 5. View generated results

The `outputs/` directory will contain:

- `event_snapshots.csv` — book state after each event
- `ohlcv_1s.csv` — one-second OHLCV and microstructure features
- `imbalance_bars.csv` — imbalance-triggered bars
- `features.csv` — lagged forecasting features
- `model_metrics.json` — chronological test metrics for Ridge, ElasticNet and ARIMAX (when estimable)
- `depth_snapshots.h5` — chunked HDF5 structured snapshots
- `lob_dashboard.png` — mid-price, imbalance and depth heatmap
- `run_summary.json` — pipeline summary

## Run individual units

```bash
python -m src.unit1_orderbook --input data/raw/events.csv
python -m src.unit2_forecasting --input outputs/ohlcv_1s.csv
python -m src.unit3_tensor_ops
python -m src.unit4_storage_viz --input data/raw/events.csv
```

Unit V options are deliberately separate because they require larger optional dependencies:

```bash
pip install -r requirements-advanced.txt
python -m src.unit5_bigdata_dl --input data/raw/events.csv --spark
python -m src.unit5_bigdata_dl --train-crnn
```

PySpark needs a compatible Java runtime. TensorFlow installation depends on your operating system and Python version. Numba is optional; the batched solver includes a NumPy fallback.

## Event file format

CSV columns:

```csv
timestamp,symbol,side,action,price,size,order_id
2026-01-05T09:15:00,BANK,BID,ADD,100.00,12,ORD000001
```

Use `BID`/`ASK` for `side`, and `ADD`/`CANCEL`/`TRADE` for `action`. Timestamps should be ISO-8601. The parser also accepts JSON Lines (`.jsonl`/`.ndjson`).

## Tests

```bash
python -m unittest discover -s tests -v
```

GitHub Actions runs the test suite on Python 3.10, 3.11 and 3.12.

## Model and market-data limitations

This is a teaching/research prototype, not an exchange-certified matching engine or a trading recommendation. The simplified book aggregates quantity by price level and does not model full FIFO queue priority, hidden liquidity, order amendments, exchange-specific sequencing rules, fees, network latency, or realistic execution. Use verified market data and rigorous out-of-sample validation before drawing any financial conclusions.

## License

MIT — see [LICENSE](LICENSE).
