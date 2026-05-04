"""FRED-MD multi-step forecasting experiment."""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Optional: statsmodels for ETS.
try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing as _HoltWinters
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    print("[warn] statsmodels not installed; ETS will be skipped.")

# Optional: PyTorch for LSTM.
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[warn] PyTorch not installed; LSTM will be skipped.")


# Configuration

SELECTED_SERIES = [
    "INDPRO",    # Industrial Production Index      — real activity
    "UNRATE",    # Unemployment Rate                — labor market
    "CPIAUCSL",  # CPI All Urban Consumers          — inflation
    "FEDFUNDS",  # Federal Funds Rate               — monetary policy
    "GS10",      # 10-Year Treasury Yield           — long-run rate
    "PAYEMS",    # Total Nonfarm Payrolls            — employment
    "HOUST",     # Housing Starts                   — housing sector
    "S&P 500",   # S&P 500 Index                    — equity market
    "M2SL",      # M2 Money Supply                  — monetary aggregate
    "VIXCLSx",   # CBOE Volatility Index            — financial uncertainty
]

HORIZONS    = [1, 3, 6, 12]
N_LAGS      = 12
TEST_RATIO  = 0.2
RANDOM_SEED = 42

LSTM_HIDDEN  = 32
LSTM_EPOCHS  = 30
LSTM_BATCH   = 32
LSTM_LR      = 1e-3

# Model/strategy combinations skipped by the runner.
SKIP_COMBOS = {
    "ETS": {
        "Direct":
            "ETS is fit as a one-step state-space model, so Direct is not used.",
        "MIMO":
            "ETS does not support multi-output predictions in this pipeline.",
        "DirRec":
            "DirRec needs a supervised lag-feature interface.",
        "DIRMO-s2":
            "DIRMO needs multi-output block predictions.",
        "DIRMO-s3":
            "DIRMO needs multi-output block predictions.",
        "Rolling-Recursive":
            "Rolling ETS refits are skipped to keep the comparison small.",
        "Rolling-Direct":
            "ETS does not support Direct.",
        "Rolling-MIMO":
            "ETS does not support MIMO.",
        "Rec+Dir Ensemble":
            "The ensemble needs a Direct forecast.",
    },
    "LSTM": {
        "DirRec":
            "DirRec changes the feature size by step; this LSTM wrapper uses "
            "fixed-length sequences.",
        "Rolling-Recursive":
            "Rolling LSTM refits are too slow for this run.",
        "Rolling-Direct":
            "Same reason as Rolling-Recursive for LSTM.",
        "Rolling-MIMO":
            "Same reason as Rolling-Recursive for LSTM.",
    },
    "RandomForest": {
        "Rolling-Recursive":
            "Rolling RandomForest refits are too slow for this run.",
        "Rolling-Direct":
            "Same reason as Rolling-Recursive for RandomForest.",
        "Rolling-MIMO":
            "Same reason as Rolling-Recursive for RandomForest.",
    },
}


# Data loading and transformation

def apply_transform(series: pd.Series, code: int) -> pd.Series:
    """Apply the FRED-MD transformation code for one series."""
    s = series.copy().astype(float)
    if   code == 1: return s
    elif code == 2: return s.diff()
    elif code == 3: return s.diff().diff()
    elif code == 4: return np.log(s)
    elif code == 5: return np.log(s).diff()
    elif code == 6: return np.log(s).diff().diff()
    elif code == 7: return (s / s.shift(1) - 1).diff()
    else:
        print(f"[warn] Unknown transform code {code}; returning level.")
        return s


def load_fred_md(filepath: str, selected_series: list) -> pd.DataFrame:
    """Load selected FRED-MD series and apply their transformation codes."""
    raw = pd.read_csv(filepath, header=0)

    transform_row = raw.iloc[0]
    data          = raw.iloc[1:].copy()

    data["sasdate"] = pd.to_datetime(data["sasdate"])
    data = data.set_index("sasdate").sort_index()

    available = [c for c in selected_series if c in data.columns]
    missing   = set(selected_series) - set(available)
    if missing:
        print(f"[warn] Series absent from file, skipped: {sorted(missing)}")
    if not available:
        raise ValueError("None of the requested series were found in the CSV.")

    data = data[available]

    transformed = {}
    for col in available:
        code = int(float(transform_row[col]))
        transformed[col] = apply_transform(data[col], code)

    df = pd.DataFrame(transformed, index=data.index)
    df = df.dropna(how="all").ffill().dropna()
    return df


# Supervised dataset construction

def make_supervised(series: np.ndarray, n_lags: int, horizon: int):
    """Build lagged features for a single forecast horizon."""
    X, y = [], []
    for i in range(n_lags, len(series) - horizon + 1):
        X.append(series[i - n_lags: i])
        y.append(series[i + horizon - 1])
    return np.array(X), np.array(y)


def make_supervised_mimo(series: np.ndarray, n_lags: int, max_horizon: int):
    """Build lagged features with a multi-step target vector."""
    X, y = [], []
    for i in range(n_lags, len(series) - max_horizon + 1):
        X.append(series[i - n_lags: i])
        y.append(series[i: i + max_horizon])
    return np.array(X), np.array(y)


def make_supervised_dirmo_block(series: np.ndarray, n_lags: int,
                                 offset: int, block_size: int):
    """Build training data for one DIRMO block."""
    X, y = [], []
    upper = len(series) - offset - block_size + 1
    for i in range(n_lags, upper):
        X.append(series[i - n_lags: i])
        y.append(series[i + offset: i + offset + block_size])
    return np.array(X), np.array(y)


# Model definitions

# ETS

class ETSForecaster:
    """Small wrapper around statsmodels Holt-Winters."""
    def __init__(self, trend: str = "add"):
        self.trend   = trend
        self._fitted = None

    def fit(self, series: np.ndarray):
        if not STATSMODELS_AVAILABLE:
            raise RuntimeError("statsmodels required for ETS.")
        model        = _HoltWinters(series, trend=self.trend, seasonal=None,
                                    initialization_method="estimated")
        self._fitted = model.fit(optimized=True)
        return self

    def forecast_horizon(self, h: int, n_test: int) -> np.ndarray:
        """Return h-step forecasts for each test origin."""
        n_origins = n_test - h + 1
        fc = np.asarray(self._fitted.forecast(n_test + h))
        return np.array([float(fc[i + h - 1]) for i in range(n_origins)])


# LSTM

if TORCH_AVAILABLE:
    class _LSTMNet(nn.Module):
        """Single-layer LSTM with a linear output head."""
        def __init__(self, hidden_size: int, output_size: int):
            super().__init__()
            self.lstm   = nn.LSTM(input_size=1, hidden_size=hidden_size,
                                  batch_first=True)
            self.linear = nn.Linear(hidden_size, output_size)

        def forward(self, x):
            _, (h_n, _) = self.lstm(x)
            return self.linear(h_n[-1])   # (batch, output_size)

    class LSTMForecaster:
        """Minimal fit/predict wrapper for the LSTM model."""
        def __init__(self, output_size: int = 1, hidden_size: int = LSTM_HIDDEN,
                     epochs: int = LSTM_EPOCHS, batch_size: int = LSTM_BATCH,
                     lr: float = LSTM_LR):
            self.output_size = output_size
            self.hidden_size = hidden_size
            self.epochs      = epochs
            self.batch_size  = batch_size
            self.lr          = lr
            self._model      = None
            self._mean       = None
            self._std        = None

        def fit(self, X: np.ndarray, y: np.ndarray):
            torch.manual_seed(RANDOM_SEED)
            np.random.seed(RANDOM_SEED)

            self._mean = float(X.mean())
            self._std  = float(X.std()) + 1e-8
            X_norm = (X - self._mean) / self._std
            y_norm = (y - self._mean) / self._std

            self._model = _LSTMNet(self.hidden_size, self.output_size)
            optimizer   = torch.optim.Adam(self._model.parameters(), lr=self.lr)
            criterion   = nn.MSELoss()

            X_t = torch.FloatTensor(X_norm).unsqueeze(-1)   # (N, seq_len, 1)
            y_t = torch.FloatTensor(y_norm)
            if y_t.ndim == 1:
                y_t = y_t.unsqueeze(-1)                      # (N, 1)

            n = len(X_t)
            self._model.train()
            for _ in range(self.epochs):
                perm = torch.randperm(n)
                for start in range(0, n, self.batch_size):
                    idx = perm[start: start + self.batch_size]
                    xb, yb = X_t[idx], y_t[idx]
                    optimizer.zero_grad()
                    criterion(self._model(xb), yb).backward()
                    optimizer.step()
            return self

        def predict(self, X: np.ndarray) -> np.ndarray:
            self._model.eval()
            X_norm = (X - self._mean) / self._std
            with torch.no_grad():
                X_t = torch.FloatTensor(X_norm).unsqueeze(-1)
                out = self._model(X_t).numpy()               # (N, output_size)
            out_denorm = out * self._std + self._mean
            return out_denorm.squeeze(-1) if self.output_size == 1 else out_denorm


# Forecasting strategies

# Recursive

def forecast_recursive(train_series, test_series, n_lags, horizon,
                       model_name, model_spec) -> np.ndarray:
    """Fit a one-step model and iterate it forward."""
    n_origins = len(test_series) - horizon + 1

    if model_name == "ETS":
        ets = model_spec()
        ets.fit(train_series)
        return ets.forecast_horizon(horizon, len(test_series))

    X_tr, y_tr = make_supervised(train_series, n_lags, horizon=1)
    model = model_spec()
    model.fit(X_tr, y_tr)

    full  = np.concatenate([train_series, test_series])
    preds = []
    for i in range(n_origins):
        origin = len(train_series) + i
        window = list(full[origin - n_lags: origin])
        for _ in range(horizon):
            x   = np.array(window[-n_lags:]).reshape(1, -1)
            out = model.predict(x)
            val = float(out[0]) if out.ndim == 1 else float(out[0, 0])
            window.append(val)
        preds.append(window[-1])
    return np.array(preds)


# Direct

def forecast_direct(train_series, test_series, n_lags, horizon,
                    model_name, model_spec) -> np.ndarray:
    """Fit one model directly for the requested horizon."""
    if model_name == "ETS":
        raise NotImplementedError("ETS does not support Direct strategy.")

    X_tr, y_tr = make_supervised(train_series, n_lags, horizon=horizon)
    model = model_spec()
    model.fit(X_tr, y_tr)

    full      = np.concatenate([train_series, test_series])
    n_origins = len(test_series) - horizon + 1
    preds     = []
    for i in range(n_origins):
        origin = len(train_series) + i
        x      = full[origin - n_lags: origin].reshape(1, -1)
        out    = model.predict(x)
        val    = float(out[0]) if out.ndim == 1 else float(out[0, 0])
        preds.append(val)
    return np.array(preds)


# MIMO

def forecast_mimo(train_series, test_series, n_lags, horizon,
                  model_name, model_spec) -> np.ndarray:
    """Fit one model that predicts the whole forecast path."""
    if model_name == "ETS":
        raise NotImplementedError("ETS does not support MIMO strategy.")

    X_tr, y_tr = make_supervised_mimo(train_series, n_lags, max_horizon=horizon)

    if model_name == "LSTM":
        model = model_spec(output_size=horizon)
    else:
        model = model_spec()

    model.fit(X_tr, y_tr)

    full      = np.concatenate([train_series, test_series])
    n_origins = len(test_series) - horizon + 1
    preds     = []
    for i in range(n_origins):
        origin   = len(train_series) + i
        x        = full[origin - n_lags: origin].reshape(1, -1)
        pred_vec = np.atleast_1d(np.asarray(model.predict(x)).ravel())
        preds.append(float(pred_vec[-1]))
    return np.array(preds)


# DirRec

def forecast_dirrec(train_series, test_series, n_lags, horizon,
                    model_name, model_spec) -> np.ndarray:
    """Fit one model per step, adding earlier predictions as features."""
    if model_name in ("ETS", "LSTM"):
        raise NotImplementedError(f"DirRec not supported for {model_name}.")

    n_train = len(train_series)
    full    = np.concatenate([train_series, test_series])

    all_X_lags = np.array([
        train_series[j: j + n_lags]
        for j in range(n_train - n_lags)
    ])

    models   = []
    aug_cols = []

    for k in range(1, horizon + 1):
        N_k = n_train - n_lags - k + 1
        if N_k < 2:
            raise ValueError(
                f"DirRec: training set too small for step k={k} "
                f"(only {N_k} valid samples)."
            )

        X_k = all_X_lags[:N_k]
        for prev in aug_cols:
            X_k = np.column_stack([X_k, prev[:N_k]])

        y_k = train_series[n_lags + k - 1: n_lags + k - 1 + N_k]

        model_k = model_spec()
        model_k.fit(X_k, y_k)
        models.append(model_k)

        if k < horizon:
            N_next    = N_k - 1
            X_for_aug = all_X_lags[:N_next]
            for prev in aug_cols:
                X_for_aug = np.column_stack([X_for_aug, prev[:N_next]])
            insample = model_k.predict(X_for_aug)
            if insample.ndim > 1:
                insample = insample.ravel()
            aug_cols.append(insample)

    n_origins = len(test_series) - horizon + 1
    preds     = []

    for i in range(n_origins):
        origin     = n_train + i
        lag_window = full[origin - n_lags: origin]
        step_preds = []

        for k in range(horizon):
            extra = np.array(step_preds)
            x_k   = np.concatenate([lag_window, extra]).reshape(1, -1)
            out   = models[k].predict(x_k)
            step_preds.append(float(out.ravel()[0]))

        preds.append(step_preds[-1])

    return np.array(preds)


# DIRMO

def forecast_dirmo(train_series, test_series, n_lags, horizon,
                   model_name, model_spec, block_size: int) -> np.ndarray:
    """Fit a multi-output model for the block containing the horizon."""
    if model_name == "ETS":
        raise NotImplementedError("DIRMO not supported for ETS.")

    block_start     = ((horizon - 1) // block_size) * block_size + 1
    this_block_size = block_size
    target_pos      = horizon - block_start

    offset = block_start - 1

    X_tr, y_tr = make_supervised_dirmo_block(
        train_series, n_lags, offset=offset, block_size=this_block_size
    )

    if len(X_tr) < 2:
        raise ValueError(
            f"DIRMO: not enough training samples for block starting at "
            f"step {block_start} with size {this_block_size}."
        )

    if this_block_size == 1:
        y_tr = y_tr.ravel()

    if model_name == "LSTM":
        model = model_spec(output_size=this_block_size)
    else:
        model = model_spec()

    model.fit(X_tr, y_tr)

    full      = np.concatenate([train_series, test_series])
    n_origins = len(test_series) - horizon + 1
    preds     = []

    for i in range(n_origins):
        origin   = len(train_series) + i
        x        = full[origin - n_lags: origin].reshape(1, -1)
        pred_vec = np.atleast_1d(np.asarray(model.predict(x)).ravel())
        preds.append(float(pred_vec[target_pos]))

    return np.array(preds)


# Rolling strategies

def forecast_rolling_recursive(train_series, test_series, n_lags, horizon,
                                model_name, model_spec) -> np.ndarray:
    """Recursive strategy with expanding-window refits."""
    if model_name in ("ETS", "LSTM", "RandomForest"):
        raise NotImplementedError(
            f"Rolling-Recursive not supported for {model_name} (see SKIP_COMBOS)."
        )

    full      = np.concatenate([train_series, test_series])
    n_origins = len(test_series) - horizon + 1
    preds     = []

    for i in range(n_origins):
        origin = len(train_series) + i
        avail  = full[:origin]
        if len(avail) < n_lags + 2:
            continue

        X_tr, y_tr = make_supervised(avail, n_lags, horizon=1)
        model = model_spec()
        model.fit(X_tr, y_tr)

        window = list(full[origin - n_lags: origin])
        for _ in range(horizon):
            x   = np.array(window[-n_lags:]).reshape(1, -1)
            out = model.predict(x)
            val = float(out[0]) if out.ndim == 1 else float(out[0, 0])
            window.append(val)
        preds.append(window[-1])

    return np.array(preds)


def forecast_rolling_direct(train_series, test_series, n_lags, horizon,
                             model_name, model_spec) -> np.ndarray:
    """Direct strategy with expanding-window refits."""
    if model_name in ("ETS", "LSTM", "RandomForest"):
        raise NotImplementedError(
            f"Rolling-Direct not supported for {model_name} (see SKIP_COMBOS)."
        )

    full      = np.concatenate([train_series, test_series])
    n_origins = len(test_series) - horizon + 1
    preds     = []

    for i in range(n_origins):
        origin = len(train_series) + i
        avail  = full[:origin]
        if len(avail) < n_lags + horizon + 1:
            continue

        X_tr, y_tr = make_supervised(avail, n_lags, horizon=horizon)
        model = model_spec()
        model.fit(X_tr, y_tr)

        x   = full[origin - n_lags: origin].reshape(1, -1)
        out = model.predict(x)
        preds.append(float(out[0]) if out.ndim == 1 else float(out[0, 0]))

    return np.array(preds)


def forecast_rolling_mimo(train_series, test_series, n_lags, horizon,
                           model_name, model_spec) -> np.ndarray:
    """MIMO strategy with expanding-window refits."""
    if model_name in ("ETS", "LSTM", "RandomForest"):
        raise NotImplementedError(
            f"Rolling-MIMO not supported for {model_name} (see SKIP_COMBOS)."
        )

    full      = np.concatenate([train_series, test_series])
    n_origins = len(test_series) - horizon + 1
    preds     = []

    for i in range(n_origins):
        origin = len(train_series) + i
        avail  = full[:origin]
        if len(avail) < n_lags + horizon + 1:
            continue

        X_tr, y_tr = make_supervised_mimo(avail, n_lags, max_horizon=horizon)
        model = model_spec()
        model.fit(X_tr, y_tr)

        x        = full[origin - n_lags: origin].reshape(1, -1)
        pred_vec = np.atleast_1d(np.asarray(model.predict(x)).ravel())
        preds.append(float(pred_vec[-1]))

    return np.array(preds)


# Recursive + Direct ensemble

def forecast_recdirect_ensemble(train_series, test_series, n_lags, horizon,
                                 model_name, model_spec) -> np.ndarray:
    """Average the recursive and direct forecasts."""
    if model_name == "ETS":
        raise NotImplementedError(
            "Rec+Dir Ensemble not supported for ETS (Direct is undefined)."
        )

    preds_rec = forecast_recursive(
        train_series, test_series, n_lags, horizon, model_name, model_spec
    )
    preds_dir = forecast_direct(
        train_series, test_series, n_lags, horizon, model_name, model_spec
    )
    return (preds_rec + preds_dir) / 2.0


# Strategy dispatch table

STRATEGY_FNS = {
    "Recursive":         forecast_recursive,
    "Direct":            forecast_direct,
    "MIMO":              forecast_mimo,
    "DirRec":            forecast_dirrec,
    "DIRMO-s2":          lambda *a: forecast_dirmo(*a, block_size=2),
    "DIRMO-s3":          lambda *a: forecast_dirmo(*a, block_size=3),
    "Rolling-Recursive": forecast_rolling_recursive,
    "Rolling-Direct":    forecast_rolling_direct,
    "Rolling-MIMO":      forecast_rolling_mimo,
    "Rec+Dir Ensemble":  forecast_recdirect_ensemble,
}


# Evaluation metrics

def smape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Symmetric mean absolute percentage error."""
    denom = (np.abs(actual) + np.abs(predicted)) / 2
    mask  = denom > 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs(actual[mask] - predicted[mask]) / denom[mask]) * 100)


def evaluate(actual: np.ndarray, predicted: np.ndarray) -> dict:
    return {
        "MAE":   float(mean_absolute_error(actual, predicted)),
        "RMSE":  float(np.sqrt(np.mean((actual - predicted) ** 2))),
        "SMAPE": smape(actual, predicted),
    }


# Experiment runner

def build_model_registry() -> dict:
    """Return fresh model factories."""
    registry = {
        "Ridge": lambda output_size=None: Ridge(alpha=1.0),
        "RandomForest": lambda output_size=None: RandomForestRegressor(
            n_estimators=100, max_depth=5,
            random_state=RANDOM_SEED, n_jobs=-1
        ),
    }

    if STATSMODELS_AVAILABLE:
        registry["ETS"] = lambda output_size=None: ETSForecaster(trend="add")
    else:
        print("[info] ETS skipped — statsmodels not available.")

    if TORCH_AVAILABLE:
        registry["LSTM"] = lambda output_size=1: LSTMForecaster(
            output_size=output_size,
            hidden_size=LSTM_HIDDEN,
            epochs=LSTM_EPOCHS,
            batch_size=LSTM_BATCH,
            lr=LSTM_LR,
        )
    else:
        print("[info] LSTM skipped — PyTorch not available.")

    return registry


def build_compat_report(model_names: list) -> pd.DataFrame:
    """List which model/strategy pairs were run or skipped."""
    rows = []
    for model in model_names:
        for strat in STRATEGY_FNS:
            if strat in SKIP_COMBOS.get(model, {}):
                status = "Skip"
                reason = SKIP_COMBOS[model][strat]
            else:
                status = "Run"
                reason = ""
            rows.append({"Model": model, "Strategy": strat,
                         "Status": status, "Reason": reason})
    return pd.DataFrame(rows)


def run_experiment(df: pd.DataFrame, horizons: list,
                   n_lags: int, test_ratio: float) -> tuple:
    """Run all compatible series, horizon, model, and strategy combinations."""
    models      = build_model_registry()
    compat_df   = build_compat_report(list(models.keys()))
    records     = []
    skip_logged = set()
    error_count = 0

    for col in df.columns:
        print(f"  {col}")
        series = df[col].values.astype(float)

        split        = int(len(series) * (1 - test_ratio))
        train_series = series[:split]
        test_series  = series[split:]

        for h in horizons:
            if len(test_series) < h + n_lags + 1:
                print(f"    [skip] h={h}: test set too small")
                continue

            n_origins = len(test_series) - h + 1
            actuals   = np.array([test_series[i + h - 1] for i in range(n_origins)])

            for model_name, model_spec in models.items():
                for strat_name, strat_fn in STRATEGY_FNS.items():

                    combo = (model_name, strat_name)

                    if strat_name in SKIP_COMBOS.get(model_name, {}):
                        if combo not in skip_logged:
                            reason = SKIP_COMBOS[model_name][strat_name]
                            print(f"    [skip] {model_name}+{strat_name}: "
                                  f"{reason[:80]}...")
                            skip_logged.add(combo)
                        continue

                    try:
                        preds   = strat_fn(train_series, test_series,
                                           n_lags, h, model_name, model_spec)
                        metrics = evaluate(actuals, preds)
                        records.append({
                            "Series":   col,
                            "Horizon":  h,
                            "Model":    model_name,
                            "Strategy": strat_name,
                            **metrics,
                        })
                    except Exception as exc:
                        error_count += 1
                        print(f"    [error] {col} h={h} "
                              f"{model_name}+{strat_name}: {exc}")

    if error_count:
        print(f"\n[warn] {error_count} combination(s) raised exceptions "
              f"and were excluded from results.")

    return pd.DataFrame(records), compat_df


# Table generation

def generate_tables(results: pd.DataFrame) -> dict:
    """Produce summary and best-result tables."""
    tables = {}
    tables["full"] = results.copy()

    tables["summary"] = (
        results
        .groupby(["Horizon", "Model", "Strategy"])[["MAE", "RMSE", "SMAPE"]]
        .mean()
        .round(4)
        .reset_index()
        .sort_values(["Horizon", "RMSE"])
        .reset_index(drop=True)
    )

    def _best_by_h(metric: str) -> pd.DataFrame:
        return (
            tables["summary"]
            .loc[tables["summary"].groupby("Horizon")[metric].idxmin(),
                 ["Horizon", "Model", "Strategy", "MAE", "RMSE", "SMAPE"]]
            .reset_index(drop=True)
        )

    tables["best_by_h_rmse"]  = _best_by_h("RMSE")
    tables["best_by_h_mae"]   = _best_by_h("MAE")
    tables["best_by_h_smape"] = _best_by_h("SMAPE")

    model_strat_rmse = (
        results
        .groupby(["Model", "Strategy"])["RMSE"]
        .mean()
        .reset_index()
        .rename(columns={"RMSE": "Mean_RMSE"})
    )

    tables["best_strategy"] = (
        model_strat_rmse
        .loc[model_strat_rmse.groupby("Model")["Mean_RMSE"].idxmin()]
        .sort_values("Model")
        .reset_index(drop=True)
    )

    tables["best_model"] = (
        model_strat_rmse
        .loc[model_strat_rmse.groupby("Strategy")["Mean_RMSE"].idxmin()]
        .sort_values("Strategy")
        .reset_index(drop=True)
    )

    return tables


def save_tables(tables: dict, compat_df: pd.DataFrame,
                output_dir: str = ".") -> None:
    filemap = {
        "full":             "results_full.csv",
        "summary":          "results_summary.csv",
        "best_by_h_rmse":   "results_best_by_horizon_rmse.csv",
        "best_by_h_mae":    "results_best_by_horizon_mae.csv",
        "best_by_h_smape":  "results_best_by_horizon_smape.csv",
        "best_strategy":    "results_best_strategy_per_model.csv",
        "best_model":       "results_best_model_per_strategy.csv",
    }
    for key, df in tables.items():
        path = f"{output_dir}/{filemap[key]}"
        df.to_csv(path, index=False)
        print(f"  Saved {path}  ({len(df)} rows)")

    best_path = f"{output_dir}/results_best_by_horizon.csv"
    tables["best_by_h_rmse"].to_csv(best_path, index=False)
    print(f"  Saved {best_path}  ({len(tables['best_by_h_rmse'])} rows)")

    compat_path = f"{output_dir}/results_compat_report.csv"
    compat_df.to_csv(compat_path, index=False)
    print(f"  Saved {compat_path}  ({len(compat_df)} rows)")


def print_tables(tables: dict) -> None:
    headers = {
        "summary":          "SUMMARY — mean across all series (sorted by RMSE)",
        "best_by_h_rmse":   "BEST BY HORIZON — RMSE (primary metric)",
        "best_by_h_mae":    "BEST BY HORIZON — MAE",
        "best_by_h_smape":  "BEST BY HORIZON — SMAPE (caution: near-zero series)",
        "best_strategy":    "BEST STRATEGY PER MODEL — RMSE",
        "best_model":       "BEST MODEL PER STRATEGY — RMSE",
    }
    sep = "=" * 72
    for key in ["summary", "best_by_h_rmse", "best_by_h_mae", "best_by_h_smape",
                "best_strategy", "best_model"]:
        print(f"\n{sep}\n{headers[key]}\n{sep}")
        print(tables[key].to_string(index=False))


# Main

def main():
    filepath = "2026-02-MD.csv"

    print("=" * 60)
    print("FRED-MD Multi-Step Forecasting Pipeline")
    print("=" * 60)

    print(f"\n[1/4] Loading FRED-MD: {filepath}")
    df = load_fred_md(filepath, SELECTED_SERIES)
    print(f"      {df.shape[0]} obs × {df.shape[1]} series  "
          f"({df.index[0].date()} → {df.index[-1].date()})")
    print(f"      Lags={N_LAGS}, Horizons={HORIZONS}, TestRatio={TEST_RATIO}")
    print(f"      Strategies={list(STRATEGY_FNS.keys())}")

    print(f"\n[2/4] Running experiment...")
    results, compat_df = run_experiment(df, HORIZONS, N_LAGS, TEST_RATIO)

    if results.empty:
        print("[error] No results produced. Check data and configuration.")
        return None, None, None

    print(f"\n      {len(results)} result rows — "
          f"{results['Model'].nunique()} models × "
          f"{results['Strategy'].nunique()} strategies × "
          f"{results['Series'].nunique()} series × "
          f"{results['Horizon'].nunique()} horizons")

    print("\n[3/4] Generating tables...")
    tables = generate_tables(results)

    print("\n[4/4] Saving CSV files...")
    save_tables(tables, compat_df)

    print_tables(tables)

    print("\nDone.")
    return results, tables, compat_df


if __name__ == "__main__":
    results, tables, compat_df = main()
