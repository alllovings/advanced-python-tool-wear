import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import ExperimentConfig
from decorators import log_run, timed
from selector import ProcessAwareSelectScaleWeight


def _rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


class DataLoader:
    """CSV 로드, 타입 검증, train/test 분리 담당."""

    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg

    @log_run
    def load(self):
        cfg = self.cfg
        df = pd.read_csv(cfg.csv_path)

        for c in [cfg.id_col, cfg.y_col]:
            if c not in df.columns:
                raise ValueError(f"Missing required column: {c}")

        y = pd.to_numeric(df[cfg.y_col], errors="coerce")
        if y.isna().any():
            raise ValueError("Target column contains NaN or non-numeric values.")
        y = y.to_numpy(dtype=float)

        ids = df[cfg.id_col].astype(str).to_numpy()
        keep_cols = [c for c in df.columns if c not in [cfg.id_col, cfg.y_col]]
        X = df[keep_cols].copy()

        for c in X.columns:
            if c == cfg.process_col:
                continue
            if not np.issubdtype(X[c].dtype, np.number):
                raise ValueError(f"Non-numeric feature column found: {c}")

        stratify = None
        if cfg.stratify_by_process and cfg.process_col and cfg.process_col in X.columns:
            stratify = X[cfg.process_col].astype(str)

        X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
            X, y, ids,
            test_size=cfg.test_size,
            random_state=cfg.seed,
            shuffle=True,
            stratify=stratify,
        )
        return X_train, X_test, y_train, y_test, id_train, id_test


class Trainer:
    """모델 빌드 및 fit 담당."""

    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg

    def build_model(self, case_name: str, random_seed: int) -> TransformedTargetRegressor:
        mode_map = {
            "all_unweighted":          ("all",    False),
            "pearson_top20_unweighted": ("pearson", False),
            "pearson_top20_weighted":   ("pearson", True),
            "random_top20_unweighted":  ("random",  False),
        }
        if case_name not in mode_map:
            raise ValueError(f"Unknown case_name: {case_name}")
        selection_mode, weighting = mode_map[case_name]

        cfg = self.cfg
        prep = ProcessAwareSelectScaleWeight(
            top_k=cfg.top_k,
            process_col=cfg.process_col,
            selection_mode=selection_mode,
            weighting=weighting,
            gamma=cfg.gamma,
            w_min=cfg.w_min,
            w_max=cfg.w_max,
            random_seed=random_seed,
        )
        reg = Pipeline([
            ("prep", prep),
            ("mlp", MLPRegressor(
                hidden_layer_sizes=cfg.hidden_layer_sizes,
                activation=cfg.activation,
                solver=cfg.solver,
                alpha=cfg.alpha,
                learning_rate_init=cfg.learning_rate_init,
                max_iter=cfg.max_iter,
                early_stopping=cfg.early_stopping,
                validation_fraction=cfg.validation_fraction,
                n_iter_no_change=cfg.n_iter_no_change,
                random_state=random_seed,
            )),
        ])
        return TransformedTargetRegressor(regressor=reg, transformer=StandardScaler())

    @timed
    def fit(self, model, X_train, y_train):
        model.fit(X_train, y_train)
        return model


class Evaluator:
    """예측 및 지표 계산 담당."""

    @timed
    def predict(self, model, X_test):
        return model.predict(X_test)

    def evaluate(self, model, X_train, y_train, X_test, y_test):
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        t1 = time.perf_counter()
        pred = model.predict(X_test)
        t2 = time.perf_counter()

        metrics = {
            "r2":              float(r2_score(y_test, pred)),
            "rmse":            _rmse(y_test, pred),
            "mae":             float(mean_absolute_error(y_test, pred)),
            "fit_seconds":     float(t1 - t0),
            "predict_seconds": float(t2 - t1),
            "total_seconds":   float(t2 - t0),
        }
        return pred, metrics

    @log_run
    def run_random_baseline(self, trainer, X_train, y_train, X_test, y_test):
        """
        100회 random run을 온라인 평균으로 집계.
        Before: random_preds = [] 에 100개 배열 누적 후 np.vstack + np.mean
        After:  running_sum / n (온라인 평균) → 중간 배열 100개 불필요
        """
        cfg = trainer.cfg
        n_runs = cfg.random_baseline_n_runs
        start_seed = cfg.random_baseline_start_seed

        random_metrics = []
        random_rows = []
        last_model = None

        # 온라인 평균: 배열 누적 없이 실행 시 갱신
        running_sum = None

        for seed_i in range(start_seed, start_seed + n_runs):
            model_rand = trainer.build_model("random_top20_unweighted", random_seed=seed_i)
            pred_i, metrics_i = self.evaluate(model_rand, X_train, y_train, X_test, y_test)

            if running_sum is None:
                running_sum = pred_i.copy()
            else:
                running_sum += pred_i

            random_metrics.append(metrics_i)
            random_rows.append({"seed": seed_i, **metrics_i})
            last_model = model_rand

        pred_rand_mean = running_sum / n_runs
        return pred_rand_mean, random_metrics, random_rows, last_model

    @staticmethod
    def summarize_metric(values):
        arr = np.asarray(values, dtype=float)
        return {
            "mean": float(np.mean(arr)), "std": float(np.std(arr)),
            "min": float(np.min(arr)),   "p05": float(np.percentile(arr, 5)),
            "median": float(np.median(arr)), "p95": float(np.percentile(arr, 95)),
            "max": float(np.max(arr)),
        }


class Reporter:
    """결과 저장 (CSV, JSON, 선택 피처, 예측값, 플롯) 담당."""

    def __init__(self, cfg: ExperimentConfig, outdir: Path):
        self.cfg = cfg
        self.outdir = outdir

    def save_selected_features(self, prefix: str, model):
        prep = model.regressor_.named_steps["prep"]
        rows = (
            {
                "process": p, "rank": rank,
                "feature": feat,
                "pearson_r": float(r), "abs_r": float(ar), "weight": float(w),
            }
            for p, d in prep.process_models_.items()
            for rank, (feat, r, ar, w) in enumerate(
                zip(d["selected_cols"], d["pearson_r"], d["abs_r"], d["weights"]), start=1
            )
        )
        pd.DataFrame(rows).to_csv(
            self.outdir / f"{prefix}_selected_features.csv", index=False, encoding="utf-8-sig"
        )

    def save_predictions(self, id_test, y_test, pred_all, pred_pu, pred_pw, pred_rand_mean):
        id_col = self.cfg.id_col
        pd.DataFrame({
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
        }).to_csv(self.outdir / "predictions_compare_test.csv", index=False, encoding="utf-8-sig")

    def save_random_baseline_csv(self, random_rows, random_metrics):
        pd.DataFrame(random_rows).to_csv(
            self.outdir / "random_top20_baseline_runs.csv", index=False, encoding="utf-8-sig"
        )
        ev = Evaluator()
        r2v    = [m["r2"]              for m in random_metrics]
        rmsev  = [m["rmse"]            for m in random_metrics]
        maev   = [m["mae"]             for m in random_metrics]
        fitv   = [m["fit_seconds"]     for m in random_metrics]
        predv  = [m["predict_seconds"] for m in random_metrics]
        totalv = [m["total_seconds"]   for m in random_metrics]
        pd.DataFrame([
            {"metric": "r2",              **ev.summarize_metric(r2v)},
            {"metric": "rmse",            **ev.summarize_metric(rmsev)},
            {"metric": "mae",             **ev.summarize_metric(maev)},
            {"metric": "fit_seconds",     **ev.summarize_metric(fitv)},
            {"metric": "predict_seconds", **ev.summarize_metric(predv)},
            {"metric": "total_seconds",   **ev.summarize_metric(totalv)},
        ]).to_csv(self.outdir / "random_top20_baseline_summary.csv", index=False, encoding="utf-8-sig")

    def save_summary(self, metrics_all, metrics_pu, metrics_pw, metrics_rand_mean):
        pd.DataFrame([
            {"case": "all_unweighted",              **metrics_all,       "n_input_features": metrics_all.get("n_features", self.cfg.top_k)},
            {"case": "pearson_top20_unweighted",    **metrics_pu,        "n_input_features": self.cfg.top_k},
            {"case": "pearson_top20_weighted",      **metrics_pw,        "n_input_features": self.cfg.top_k},
            {"case": "random_top20_unweighted_mean", **metrics_rand_mean, "n_input_features": self.cfg.top_k},
        ]).to_csv(self.outdir / "summary_all_vs_top20.csv", index=False, encoding="utf-8-sig")

    def save_report_json(self, split_info, metrics_all, metrics_pu, metrics_pw,
                         metrics_rand_mean, info_all, info_pu, info_pw, random_rows):
        report = {
            "config": {f.name: getattr(self.cfg, f.name) for f in self.cfg.__dataclass_fields__.values()},
            "split": split_info,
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
        (self.outdir / "all_vs_top20_timed_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )

    def save_plots(self, y_test, pred_all, pred_pu, pred_pw, pred_rand_mean):
        mn = float(min(np.min(y_test), np.min(pred_all), np.min(pred_pu), np.min(pred_pw), np.min(pred_rand_mean)))
        mx = float(max(np.max(y_test), np.max(pred_all), np.max(pred_pu), np.max(pred_pw), np.max(pred_rand_mean)))

        plt.figure(figsize=(6.5, 6.5))
        plt.scatter(y_test, pred_all, label="all_unweighted")
        plt.scatter(y_test, pred_pu, label="pearson_top20_unweighted")
        plt.scatter(y_test, pred_pw, label="pearson_top20_weighted")
        plt.scatter(y_test, pred_rand_mean, label="random_top20_unweighted_mean")
        plt.plot([mn, mx], [mn, mx])
        plt.xlabel("Measured VB"); plt.ylabel("Predicted VB")
        plt.title("Predicted vs Measured VB (test set)")
        plt.legend(); plt.tight_layout()
        plt.savefig(self.outdir / "parity_plot_test.png", dpi=300); plt.close()

        plt.figure(figsize=(9, 4.5))
        plt.plot(y_test, label="measured VB")
        plt.plot(pred_all, label="all_unweighted")
        plt.plot(pred_pu, label="pearson_top20_unweighted")
        plt.plot(pred_pw, label="pearson_top20_weighted")
        plt.plot(pred_rand_mean, label="random_top20_unweighted_mean")
        plt.xlabel("Test sample index"); plt.ylabel("VB")
        plt.title("Test-set prediction comparison")
        plt.legend(); plt.tight_layout()
        plt.savefig(self.outdir / "prediction_index_plot_test.png", dpi=300); plt.close()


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
        "hidden_layer_sizes": list(mlp.hidden_layer_sizes),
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
