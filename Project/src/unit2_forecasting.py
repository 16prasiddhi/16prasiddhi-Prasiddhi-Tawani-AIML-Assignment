"""Unit II: Patsy formula design, ARIMAX diagnostics and ML benchmarks."""
import argparse, json, warnings
import numpy as np
import pandas as pd
from patsy import dmatrices
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.metrics import accuracy_score, mean_absolute_error
from src.config import OUTPUT_DIR

def build_features(bars: pd.DataFrame) -> pd.DataFrame:
    df = bars.copy()
    df["mid_return"] = df["close"].pct_change()
    df["target_return"] = df["mid_return"].shift(-1)
    df["imbalance_lag1"] = df["imbalance"].shift(1)
    df["spread_lag1"] = df["spread"].shift(1)
    df["return_lag1"] = df["mid_return"].shift(1)
    return df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

def patsy_design(df):
    # Explicit formula: return explained by lagged imbalance and spread interaction.
    y, X = dmatrices(
        "target_return ~ imbalance_lag1 + spread_lag1 + "
        "imbalance_lag1:spread_lag1 + return_lag1",
        data=df, return_type="dataframe"
    )
    return y.iloc[:, 0], X

def fit_models(df):
    y, X = patsy_design(df)
    split = max(10, int(len(df) * 0.8))
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    results = {}
    for name, model in [("Ridge", Ridge(alpha=1.0)),
                        ("ElasticNet", ElasticNet(alpha=0.0001, l1_ratio=0.5, max_iter=20000))]:
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results[name] = {
            "mae": float(mean_absolute_error(y_test, pred)),
            "directional_accuracy": float(accuracy_score(y_test >= 0, pred >= 0)),
            "coefficients": [float(v) for v in model.coef_]
        }
    return results, (y, X)

def try_arimax(y, X):
    """Optional ARIMAX fit and Ljung-Box residual test."""
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        from statsmodels.stats.diagnostic import acorr_ljungbox
        split = max(30, int(len(y) * 0.8))
        model = SARIMAX(y.iloc[:split], exog=X.iloc[:split, 1:],
                        order=(1, 0, 1), trend="c",
                        enforce_stationarity=False, enforce_invertibility=False)
        fitted = model.fit(disp=False, maxiter=100)
        forecast = fitted.get_forecast(steps=len(y)-split, exog=X.iloc[split:, 1:])
        pred = np.asarray(forecast.predicted_mean)
        residual_test = acorr_ljungbox(fitted.resid, lags=[min(10, max(1, len(fitted.resid)//5))],
                                       return_df=True)
        return {"aic": float(fitted.aic),
                "forecast_mae": float(mean_absolute_error(y.iloc[split:], pred)),
                "ljung_box_pvalue": float(residual_test["lb_pvalue"].iloc[0])}
    except Exception as exc:
        return {"skipped_reason": str(exc)}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="outputs/ohlcv_1s.csv")
    args = p.parse_args()
    df = pd.read_csv(args.input)
    features = build_features(df)
    features.to_csv(OUTPUT_DIR / "features.csv", index=False)
    metrics, (y, X) = fit_models(features)
    metrics["ARIMAX"] = try_arimax(y, X)
    (OUTPUT_DIR / "model_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
if __name__ == "__main__":
    main()
