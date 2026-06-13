import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ============================================================
# Compare all-features vs Top-20 features with timing
# ------------------------------------------------------------
# Cases:
#   1) all_unweighted           : all numeric features
#   2) pearson_top20_unweighted : Top-20 by |Pearson r|
#   3) pearson_top20_weighted   : Top-20 by |Pearson r| + weighting
#   4) random_top20_unweighted  : random Top-20 (repeated many runs, averaged)
#
# Timing:
#   - fit_seconds
#   - predict_seconds
#   - total_seconds
#
# Random baseline:
#   - runs many random Top-20 cases
#   - saves per-run metrics
#   - reports mean / std / min / max / median / p05 / p95
#   - reports how often random beats Pearson cases
# ============================================================

CONFIG = {
    # ---------- I/O ----------
    "CSV_PATH": r"FT_features_ALL.csv",
    "OUTDIR": r"./FT_ann_wear_out_all_vs_top20_randomavg",

    # ---------- Columns ----------
    "ID_COL": "feature",
    "Y_COL": "Result",
    "PROCESS_COL": None,   # e.g. "process" if roughing/finishing labels exist; else None

    # ---------- Split ----------
    "TEST_SIZE": 0.30,
    "SEED": 42,
    "STRATIFY_BY_PROCESS": False,

    # ---------- Feature selection ----------
    "TOP_K": 20,
    # Random baseline will run over seeds [RANDOM_BASELINE_START_SEED, ..., + N_RUNS-1]
    "RANDOM_BASELINE_N_RUNS": 100,
    "RANDOM_BASELINE_START_SEED": 0,

    # ---------- Weighting ----------
    "GAMMA": 1.0,
    "W_MIN": 0.5,
    "W_MAX": 2.0,

    # ---------- ANN fixed settings ----------
    "HIDDEN_LAYER_SIZES": (64, 32),
    "ACTIVATION": "relu",
    "SOLVER": "adam",
    "ALPHA": 1e-3,
    "LEARNING_RATE_INIT": 1e-3,
    "MAX_ITER": 10000,
    "EARLY_STOPPING": True,
    "VALIDATION_FRACTION": 0.2,
    "N_ITER_NO_CHANGE": 50,

    # ---------- Outputs ----------
    "SAVE_PLOTS": True,
    "SAVE_MODELS": True,
    "SAVE_RANDOM_PREDICTIONS_EACH_RUN": False,
}


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    return str(o)


def compute_pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x0 = x - x.mean()
    y0 = y - y.mean()
    denom = float(np.sqrt(np.sum(x0 * x0)) * np.sqrt(np.sum(y0 * y0)))
    if denom == 0.0:
        return 0.0
    r = float(np.sum(x0 * y0) / denom)
    if np.isnan(r) or np.isinf(r):
        return 0.0
    return r


class ProcessAwareSelectScaleWeight(BaseEstimator, TransformerMixin):
    """
    Fixed Top-K selection and optional Pearson-based weighting.

    selection_mode:
        - 'all'     : use all numeric features
        - 'pearson' : select Top-K by |Pearson r|
        - 'random'  : randomly select Top-K

    weighting:
        - False : all weights = 1
        - True  : Eq. (3) and Eq. (4) based on selected |Pearson r|

    If process_col is provided, feature selection/weighting is fitted
    separately for each process and applied row-wise during transform.
    """

    def __init__(
        self,
        top_k=20,
        process_col=None,
        selection_mode="pearson",
        weighting=False,
        gamma=1.0,
        w_min=0.5,
        w_max=2.0,
        random_seed=42,
    ):
        self.top_k = top_k
        self.process_col = process_col
        self.selection_mode = selection_mode
        self.weighting = weighting
        self.gamma = gamma
        self.w_min = w_min
        self.w_max = w_max
        self.random_seed = random_seed

    def _split_columns(self, X: pd.DataFrame):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        process_col = self.process_col
        proc = None
        if process_col is not None and process_col in X.columns:
            proc = X[process_col].astype(str)

        feature_cols = []
        for c in X.columns:
            if c == process_col:
                continue
            if np.issubdtype(X[c].dtype, np.number):
                feature_cols.append(c)

        if not feature_cols:
            raise ValueError("No numeric feature columns found for training.")

        return proc, feature_cols

    def fit(self, X, y=None):
        if y is None:
            raise ValueError("y is required.")
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        proc_series, feature_cols = self._split_columns(X)
        self.feature_cols_ = feature_cols
        self.top_k_ = min(int(self.top_k), len(feature_cols))
        self.process_models_ = {}

        if proc_series is None:
            process_keys = ["__global__"]
            proc_values = pd.Series(["__global__"] * len(X), index=X.index)
        else:
            process_keys = sorted(proc_series.unique().tolist())
            proc_values = proc_series

        y = np.asarray(y, dtype=float)

        for idx_proc, p in enumerate(process_keys):
            mask = (proc_values == p).to_numpy()
            Xp = X.loc[mask, feature_cols]
            yp = y[mask]

            if len(Xp) == 0:
                continue

            if self.selection_mode == "all":
                selected_cols = feature_cols.copy()
                rows = []
                for col in selected_cols:
                    r = compute_pearson(Xp[col].to_numpy(dtype=float), yp)
                    rows.append((col, r, abs(r)))
                selected_df = pd.DataFrame(rows, columns=["feature", "pearson_r", "abs_r"])
            elif self.selection_mode == "pearson":
                rows = []
                for col in feature_cols:
                    r = compute_pearson(Xp[col].to_numpy(dtype=float), yp)
                    rows.append((col, r, abs(r)))
                rank_df = pd.DataFrame(rows, columns=["feature", "pearson_r", "abs_r"])
                rank_df = rank_df.sort_values("abs_r", ascending=False).reset_index(drop=True)
                selected_df = rank_df.head(self.top_k_).copy()
            elif self.selection_mode == "random":
                rng = np.random.RandomState(int(self.random_seed) + idx_proc)
                selected_cols = rng.choice(feature_cols, size=self.top_k_, replace=False).tolist()
                rows = []
                for col in selected_cols:
                    r = compute_pearson(Xp[col].to_numpy(dtype=float), yp)
                    rows.append((col, r, abs(r)))
                selected_df = pd.DataFrame(rows, columns=["feature", "pearson_r", "abs_r"])
            else:
                raise ValueError(f"Unknown selection_mode: {self.selection_mode}")

            selected_cols = selected_df["feature"].tolist()
            Xs = Xp[selected_cols].to_numpy(dtype=float)
            mean_ = Xs.mean(axis=0)
            std_ = Xs.std(axis=0)
            std_[std_ == 0] = 1.0

            abs_r = selected_df["abs_r"].to_numpy(dtype=float)
            if self.weighting:
                base = abs_r / (abs_r.mean() + 1e-12)
                weights = np.power(base, float(self.gamma))
                weights = np.clip(weights, float(self.w_min), float(self.w_max))
            else:
                weights = np.ones(len(selected_cols), dtype=float)

            self.process_models_[p] = {
                "selected_cols": selected_cols,
                "pearson_r": selected_df["pearson_r"].to_numpy(dtype=float),
                "abs_r": abs_r,
                "weights": weights,
                "mean": mean_,
                "std": std_,
            }

        if not self.process_models_:
            raise ValueError("No process models were fitted.")

        output_dim = {len(v["selected_cols"]) for v in self.process_models_.values()}
        if len(output_dim) != 1:
            raise ValueError("All process models must have the same output dimension.")
        self.output_dim_ = int(list(output_dim)[0])
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        process_col = self.process_col
        if process_col is not None and process_col in X.columns:
            proc_values = X[process_col].astype(str).tolist()
        else:
            proc_values = ["__global__"] * len(X)

        out = np.zeros((len(X), self.output_dim_), dtype=float)

        for i, p in enumerate(proc_values):
            if p not in self.process_models_:
                if "__global__" in self.process_models_:
                    p_use = "__global__"
                else:
                    raise ValueError(f"Unseen process label during transform: {p}")
            else:
                p_use = p

            model_p = self.process_models_[p_use]
            cols = model_p["selected_cols"]
            row = X.iloc[i][cols].to_numpy(dtype=float)
            row = (row - model_p["mean"]) / model_p["std"]
            row = row * model_p["weights"]
            out[i, :] = row

        return out


def build_model(case_name: str, random_seed: int):
    if case_name == "all_unweighted":
        selection_mode = "all"
        weighting = False
    elif case_name == "pearson_top20_unweighted":
        selection_mode = "pearson"
        weighting = False
    elif case_name == "pearson_top20_weighted":
        selection_mode = "pearson"
        weighting = True
    elif case_name == "random_top20_unweighted":
        selection_mode = "random"
        weighting = False
    else:
        raise ValueError(f"Unknown case_name: {case_name}")

    prep = ProcessAwareSelectScaleWeight(
        top_k=CONFIG["TOP_K"],
        process_col=CONFIG["PROCESS_COL"],
        selection_mode=selection_mode,
        weighting=weighting,
        gamma=CONFIG["GAMMA"],
        w_min=CONFIG["W_MIN"],
        w_max=CONFIG["W_MAX"],
        random_seed=random_seed,
    )

    reg = Pipeline([
        ("prep", prep),
        ("mlp", MLPRegressor(
            hidden_layer_sizes=CONFIG["HIDDEN_LAYER_SIZES"],
            activation=CONFIG["ACTIVATION"],
            solver=CONFIG["SOLVER"],
            alpha=CONFIG["ALPHA"],
            learning_rate_init=CONFIG["LEARNING_RATE_INIT"],
            max_iter=CONFIG["MAX_ITER"],
            early_stopping=CONFIG["EARLY_STOPPING"],
            validation_fraction=CONFIG["VALIDATION_FRACTION"],
            n_iter_no_change=CONFIG["N_ITER_NO_CHANGE"],
            random_state=random_seed,
        ))
    ])

    return TransformedTargetRegressor(
        regressor=reg,
        transformer=StandardScaler(),
    )


def evaluate_case(model, X_train, y_train, X_test, y_test):
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    t1 = time.perf_counter()
    pred = model.predict(X_test)
    t2 = time.perf_counter()

    metrics = {
        "r2": float(r2_score(y_test, pred)),
        "rmse": rmse(y_test, pred),
        "mae": float(mean_absolute_error(y_test, pred)),
        "fit_seconds": float(t1 - t0),
        "predict_seconds": float(t2 - t1),
        "total_seconds": float(t2 - t0),
    }
    return pred, metrics


def summarize_metric(values):
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "p05": float(np.percentile(arr, 5)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def extract_case_info(model):
    prep = model.regressor_.named_steps["prep"]
    mlp = model.regressor_.named_steps["mlp"]
    info = {
        "selection_mode": prep.selection_mode,
        "weighting": bool(prep.weighting),
        "top_k_requested": int(prep.top_k),
        "output_dim": int(prep.output_dim_),
        "gamma": float(prep.gamma),
        "w_min": float(prep.w_min),
        "w_max": float(prep.w_max),
        "hidden_layer_sizes": list(mlp.hidden_layer_sizes) if isinstance(mlp.hidden_layer_sizes, tuple) else mlp.hidden_layer_sizes,
        "activation": mlp.activation,
        "solver": mlp.solver,
        "alpha": float(mlp.alpha),
        "learning_rate_init": float(mlp.learning_rate_init),
        "max_iter": int(mlp.max_iter),
        "early_stopping": bool(mlp.early_stopping),
        "validation_fraction": float(mlp.validation_fraction),
        "n_iter_no_change": int(mlp.n_iter_no_change),
        "n_iter_": int(getattr(mlp, "n_iter_", 0)),
        "process_models": {},
    }

    for p, d in prep.process_models_.items():
        info["process_models"][p] = {
            "selected_cols": d["selected_cols"],
            "pearson_r": d["pearson_r"],
            "abs_r": d["abs_r"],
            "weights": d["weights"],
        }
    return info


def save_selected_features(outdir: Path, prefix: str, model):
    prep = model.regressor_.named_steps["prep"]
    rows = []
    for p, d in prep.process_models_.items():
        for rank, (feat, r, ar, w) in enumerate(zip(d["selected_cols"], d["pearson_r"], d["abs_r"], d["weights"]), start=1):
            rows.append({
                "process": p,
                "rank": rank,
                "feature": feat,
                "pearson_r": float(r),
                "abs_r": float(ar),
                "weight": float(w),
            })
    pd.DataFrame(rows).to_csv(outdir / f"{prefix}_selected_features.csv", index=False, encoding="utf-8-sig")


def save_plots(outdir: Path, y_test, pred_all, pred_pu, pred_pw, pred_rand_mean):
    # parity plot
    plt.figure(figsize=(6.5, 6.5))
    mn = float(min(np.min(y_test), np.min(pred_all), np.min(pred_pu), np.min(pred_pw), np.min(pred_rand_mean)))
    mx = float(max(np.max(y_test), np.max(pred_all), np.max(pred_pu), np.max(pred_pw), np.max(pred_rand_mean)))
    plt.scatter(y_test, pred_all, label="all_unweighted")
    plt.scatter(y_test, pred_pu, label="pearson_top20_unweighted")
    plt.scatter(y_test, pred_pw, label="pearson_top20_weighted")
    plt.scatter(y_test, pred_rand_mean, label="random_top20_unweighted_mean")
    plt.plot([mn, mx], [mn, mx])
    plt.xlabel("Measured VB")
    plt.ylabel("Predicted VB")
    plt.title("Predicted vs Measured VB (test set)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "parity_plot_test.png", dpi=300)
    plt.close()

    # sample-index plot
    plt.figure(figsize=(9, 4.5))
    plt.plot(y_test, label="measured VB")
    plt.plot(pred_all, label="all_unweighted")
    plt.plot(pred_pu, label="pearson_top20_unweighted")
    plt.plot(pred_pw, label="pearson_top20_weighted")
    plt.plot(pred_rand_mean, label="random_top20_unweighted_mean")
    plt.xlabel("Test sample index")
    plt.ylabel("VB")
    plt.title("Test-set prediction comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "prediction_index_plot_test.png", dpi=300)
    plt.close()


def main():
    outdir = Path(CONFIG["OUTDIR"])
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CONFIG["CSV_PATH"])
    id_col = CONFIG["ID_COL"]
    y_col = CONFIG["Y_COL"]
    process_col = CONFIG["PROCESS_COL"]

    for c in [id_col, y_col]:
        if c not in df.columns:
            raise ValueError(f"Missing required column: {c}")

    y = pd.to_numeric(df[y_col], errors="coerce")
    if y.isna().any():
        raise ValueError("Target column contains NaN or non-numeric values.")
    y = y.to_numpy(dtype=float)

    ids = df[id_col].astype(str).to_numpy()
    keep_cols = [c for c in df.columns if c not in [id_col, y_col]]
    X = df[keep_cols].copy()

    for c in X.columns:
        if c == process_col:
            continue
        if not np.issubdtype(X[c].dtype, np.number):
            raise ValueError(f"Non-numeric feature column found: {c}")

    stratify = None
    if CONFIG["STRATIFY_BY_PROCESS"] and process_col is not None and process_col in X.columns:
        stratify = X[process_col].astype(str)

    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, ids,
        test_size=CONFIG["TEST_SIZE"],
        random_state=CONFIG["SEED"],
        shuffle=True,
        stratify=stratify,
    )

    # All features
    model_all = build_model("all_unweighted", random_seed=CONFIG["SEED"])
    pred_all, metrics_all = evaluate_case(model_all, X_train, y_train, X_test, y_test)
    info_all = extract_case_info(model_all)

    # Pearson Top-20 unweighted
    model_pu = build_model("pearson_top20_unweighted", random_seed=CONFIG["SEED"])
    pred_pu, metrics_pu = evaluate_case(model_pu, X_train, y_train, X_test, y_test)
    info_pu = extract_case_info(model_pu)

    # Pearson Top-20 weighted
    model_pw = build_model("pearson_top20_weighted", random_seed=CONFIG["SEED"])
    pred_pw, metrics_pw = evaluate_case(model_pw, X_train, y_train, X_test, y_test)
    info_pw = extract_case_info(model_pw)

    # Random Top-20 baseline: many runs, average results
    random_metrics = []
    random_preds = []
    random_rows = []
    per_run_pred_rows = []
    last_random_model = None

    start_seed = int(CONFIG["RANDOM_BASELINE_START_SEED"])
    n_runs = int(CONFIG["RANDOM_BASELINE_N_RUNS"])
    seeds = list(range(start_seed, start_seed + n_runs))

    for seed_i in seeds:
        model_rand = build_model("random_top20_unweighted", random_seed=seed_i)
        pred_rand_i, metrics_rand_i = evaluate_case(model_rand, X_train, y_train, X_test, y_test)
        random_metrics.append(metrics_rand_i)
        random_preds.append(pred_rand_i)
        random_rows.append({
            "seed": seed_i,
            **metrics_rand_i,
            "beat_pearson_unweighted_r2": int(metrics_rand_i["r2"] >= metrics_pu["r2"]),
            "beat_pearson_weighted_r2": int(metrics_rand_i["r2"] >= metrics_pw["r2"]),
            "beat_pearson_unweighted_rmse": int(metrics_rand_i["rmse"] <= metrics_pu["rmse"]),
            "beat_pearson_weighted_rmse": int(metrics_rand_i["rmse"] <= metrics_pw["rmse"]),
            "beat_pearson_unweighted_mae": int(metrics_rand_i["mae"] <= metrics_pu["mae"]),
            "beat_pearson_weighted_mae": int(metrics_rand_i["mae"] <= metrics_pw["mae"]),
        })
        if CONFIG.get("SAVE_RANDOM_PREDICTIONS_EACH_RUN", False):
            for sid, y_true_i, y_pred_i in zip(id_test, y_test, pred_rand_i):
                per_run_pred_rows.append({
                    id_col: sid,
                    "seed": seed_i,
                    "VB_true": float(y_true_i),
                    "VB_pred": float(y_pred_i),
                    "error": float(y_pred_i - y_true_i),
                })
        last_random_model = model_rand

    random_preds_arr = np.vstack(random_preds)
    pred_rand_mean = np.mean(random_preds_arr, axis=0)

    r2_vals = [m["r2"] for m in random_metrics]
    rmse_vals = [m["rmse"] for m in random_metrics]
    mae_vals = [m["mae"] for m in random_metrics]
    fit_vals = [m["fit_seconds"] for m in random_metrics]
    pred_vals = [m["predict_seconds"] for m in random_metrics]
    total_vals = [m["total_seconds"] for m in random_metrics]

    metrics_rand_mean = {
        "n_runs": int(n_runs),
        "seed_start": int(start_seed),
        "seed_end": int(start_seed + n_runs - 1),
        "r2": float(np.mean(r2_vals)),
        "rmse": float(np.mean(rmse_vals)),
        "mae": float(np.mean(mae_vals)),
        "fit_seconds": float(np.mean(fit_vals)),
        "predict_seconds": float(np.mean(pred_vals)),
        "total_seconds": float(np.mean(total_vals)),
        "r2_std": float(np.std(r2_vals)),
        "rmse_std": float(np.std(rmse_vals)),
        "mae_std": float(np.std(mae_vals)),
        "fit_seconds_std": float(np.std(fit_vals)),
        "predict_seconds_std": float(np.std(pred_vals)),
        "total_seconds_std": float(np.std(total_vals)),
        "r2_min": float(np.min(r2_vals)),
        "r2_p05": float(np.percentile(r2_vals, 5)),
        "r2_median": float(np.median(r2_vals)),
        "r2_p95": float(np.percentile(r2_vals, 95)),
        "r2_max": float(np.max(r2_vals)),
        "rmse_min": float(np.min(rmse_vals)),
        "rmse_p05": float(np.percentile(rmse_vals, 5)),
        "rmse_median": float(np.median(rmse_vals)),
        "rmse_p95": float(np.percentile(rmse_vals, 95)),
        "rmse_max": float(np.max(rmse_vals)),
        "mae_min": float(np.min(mae_vals)),
        "mae_p05": float(np.percentile(mae_vals, 5)),
        "mae_median": float(np.median(mae_vals)),
        "mae_p95": float(np.percentile(mae_vals, 95)),
        "mae_max": float(np.max(mae_vals)),
        "beat_pearson_unweighted_r2_count": int(sum(v >= metrics_pu["r2"] for v in r2_vals)),
        "beat_pearson_weighted_r2_count": int(sum(v >= metrics_pw["r2"] for v in r2_vals)),
        "beat_pearson_unweighted_rmse_count": int(sum(v <= metrics_pu["rmse"] for v in rmse_vals)),
        "beat_pearson_weighted_rmse_count": int(sum(v <= metrics_pw["rmse"] for v in rmse_vals)),
        "beat_pearson_unweighted_mae_count": int(sum(v <= metrics_pu["mae"] for v in mae_vals)),
        "beat_pearson_weighted_mae_count": int(sum(v <= metrics_pw["mae"] for v in mae_vals)),
    }

    pd.DataFrame(random_rows).to_csv(outdir / "random_top20_baseline_runs.csv", index=False, encoding="utf-8-sig")
    if per_run_pred_rows:
        pd.DataFrame(per_run_pred_rows).to_csv(outdir / "random_top20_predictions_each_run.csv", index=False, encoding="utf-8-sig")

    random_summary_df = pd.DataFrame([
        {"metric": "r2", **summarize_metric(r2_vals)},
        {"metric": "rmse", **summarize_metric(rmse_vals)},
        {"metric": "mae", **summarize_metric(mae_vals)},
        {"metric": "fit_seconds", **summarize_metric(fit_vals)},
        {"metric": "predict_seconds", **summarize_metric(pred_vals)},
        {"metric": "total_seconds", **summarize_metric(total_vals)},
    ])
    random_summary_df.to_csv(outdir / "random_top20_baseline_summary.csv", index=False, encoding="utf-8-sig")

    # Summary table
    summary_df = pd.DataFrame([
        {"case": "all_unweighted", **metrics_all, "n_input_features": info_all["output_dim"]},
        {"case": "pearson_top20_unweighted", **metrics_pu, "n_input_features": info_pu["output_dim"]},
        {"case": "pearson_top20_weighted", **metrics_pw, "n_input_features": info_pw["output_dim"]},
        {"case": "random_top20_unweighted_mean", **metrics_rand_mean, "n_input_features": CONFIG["TOP_K"]},
    ])
    summary_df.to_csv(outdir / "summary_all_vs_top20.csv", index=False, encoding="utf-8-sig")

    # Save selected feature logs
    save_selected_features(outdir, "all_unweighted", model_all)
    save_selected_features(outdir, "pearson_top20_unweighted", model_pu)
    save_selected_features(outdir, "pearson_top20_weighted", model_pw)
    if last_random_model is not None:
        save_selected_features(outdir, "random_top20_unweighted_last_run", last_random_model)

    # Save predictions
    pred_df = pd.DataFrame({
        id_col: id_test,
        "VB_true": y_test,
        "pred_all_unweighted": pred_all,
        "pred_pearson_top20_unweighted": pred_pu,
        "pred_pearson_top20_weighted": pred_pw,
        "pred_random_top20_unweighted_mean": pred_rand_mean,
        "err_all_unweighted": pred_all - y_test,
        "err_pearson_top20_unweighted": pred_pu - y_test,
        "err_pearson_top20_weighted": pred_pw - y_test,
        "err_random_top20_unweighted_mean": pred_rand_mean - y_test,
    })
    pred_df.to_csv(outdir / "predictions_compare_test.csv", index=False, encoding="utf-8-sig")

    # Save report
    report = {
        "config": CONFIG,
        "split": {
            "n_total": int(len(df)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "test_size": float(CONFIG["TEST_SIZE"]),
            "seed": int(CONFIG["SEED"]),
        },
        "test_metrics": {
            "all_unweighted": metrics_all,
            "pearson_top20_unweighted": metrics_pu,
            "pearson_top20_weighted": metrics_pw,
            "random_top20_unweighted_mean": metrics_rand_mean,
        },
        "all_unweighted_info": info_all,
        "pearson_top20_unweighted_info": info_pu,
        "pearson_top20_weighted_info": info_pw,
        "random_top20_baseline_runs": random_rows,
    }
    (outdir / "all_vs_top20_timed_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=json_default),
        encoding="utf-8",
    )

    # Save models
    if CONFIG["SAVE_MODELS"]:
        joblib.dump(model_all, outdir / "model_all_unweighted.joblib")
        joblib.dump(model_pu, outdir / "model_pearson_top20_unweighted.joblib")
        joblib.dump(model_pw, outdir / "model_pearson_top20_weighted.joblib")
        if last_random_model is not None:
            joblib.dump(last_random_model, outdir / "model_random_top20_unweighted_last_run.joblib")

    if CONFIG["SAVE_PLOTS"]:
        save_plots(outdir, y_test, pred_all, pred_pu, pred_pw, pred_rand_mean)

    print("=== Test-set results ===")
    print(json.dumps({
        "all_unweighted": metrics_all,
        "pearson_top20_unweighted": metrics_pu,
        "pearson_top20_weighted": metrics_pw,
        "random_top20_unweighted_mean": metrics_rand_mean,
    }, indent=2, ensure_ascii=False, default=json_default))
    print(f"Saved to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
