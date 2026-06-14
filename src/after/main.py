import json
import sys
from pathlib import Path

import joblib
import numpy as np

from config import CONFIG, ExperimentConfig
from experiment import DataLoader, Evaluator, Reporter, Trainer, extract_case_info


def main(cfg: ExperimentConfig = CONFIG):
    outdir = Path(cfg.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    loader = DataLoader(cfg)
    trainer = Trainer(cfg)
    evaluator = Evaluator()
    reporter = Reporter(cfg, outdir)

    X_train, X_test, y_train, y_test, id_train, id_test = loader.load()

    model_all = trainer.build_model("all_unweighted",          random_seed=cfg.seed)
    model_pu  = trainer.build_model("pearson_top20_unweighted", random_seed=cfg.seed)
    model_pw  = trainer.build_model("pearson_top20_weighted",   random_seed=cfg.seed)

    pred_all, metrics_all = evaluator.evaluate(model_all, X_train, y_train, X_test, y_test)
    pred_pu,  metrics_pu  = evaluator.evaluate(model_pu,  X_train, y_train, X_test, y_test)
    pred_pw,  metrics_pw  = evaluator.evaluate(model_pw,  X_train, y_train, X_test, y_test)

    pred_rand_mean, random_metrics, random_rows, last_rand_model = evaluator.run_random_baseline(
        trainer, X_train, y_train, X_test, y_test
    )

    r2_vals   = [m["r2"]          for m in random_metrics]
    rmse_vals = [m["rmse"]        for m in random_metrics]
    mae_vals  = [m["mae"]         for m in random_metrics]
    fit_vals  = [m["fit_seconds"] for m in random_metrics]

    metrics_rand_mean = {
        "n_runs": cfg.random_baseline_n_runs,
        "seed_start": cfg.random_baseline_start_seed,
        "seed_end": cfg.random_baseline_start_seed + cfg.random_baseline_n_runs - 1,
        "r2": float(np.mean(r2_vals)),   "r2_std": float(np.std(r2_vals)),
        "rmse": float(np.mean(rmse_vals)), "rmse_std": float(np.std(rmse_vals)),
        "mae": float(np.mean(mae_vals)),   "mae_std": float(np.std(mae_vals)),
        "fit_seconds": float(np.mean(fit_vals)), "fit_seconds_std": float(np.std(fit_vals)),
        "beat_pearson_unweighted_r2_count":  int(sum(v >= metrics_pu["r2"]   for v in r2_vals)),
        "beat_pearson_weighted_r2_count":    int(sum(v >= metrics_pw["r2"]   for v in r2_vals)),
        "beat_pearson_unweighted_rmse_count": int(sum(v <= metrics_pu["rmse"] for v in rmse_vals)),
        "beat_pearson_weighted_rmse_count":   int(sum(v <= metrics_pw["rmse"] for v in rmse_vals)),
    }

    info_all = extract_case_info(model_all)
    info_pu  = extract_case_info(model_pu)
    info_pw  = extract_case_info(model_pw)

    reporter.save_random_baseline_csv(random_rows, random_metrics)
    reporter.save_summary(metrics_all, metrics_pu, metrics_pw, metrics_rand_mean)
    reporter.save_selected_features("all_unweighted",             model_all)
    reporter.save_selected_features("pearson_top20_unweighted",   model_pu)
    reporter.save_selected_features("pearson_top20_weighted",     model_pw)
    if last_rand_model:
        reporter.save_selected_features("random_top20_unweighted_last_run", last_rand_model)
    reporter.save_predictions(id_test, y_test, pred_all, pred_pu, pred_pw, pred_rand_mean)

    split_info = {
        "n_total": len(X_train) + len(X_test),
        "n_train": len(X_train), "n_test": len(X_test),
        "test_size": cfg.test_size, "seed": cfg.seed,
    }
    reporter.save_report_json(split_info, metrics_all, metrics_pu, metrics_pw,
                               metrics_rand_mean, info_all, info_pu, info_pw, random_rows)

    if cfg.save_models:
        joblib.dump(model_all, outdir / "model_all_unweighted.joblib")
        joblib.dump(model_pu,  outdir / "model_pearson_top20_unweighted.joblib")
        joblib.dump(model_pw,  outdir / "model_pearson_top20_weighted.joblib")
        if last_rand_model:
            joblib.dump(last_rand_model, outdir / "model_random_top20_unweighted_last_run.joblib")

    if cfg.save_plots:
        reporter.save_plots(y_test, pred_all, pred_pu, pred_pw, pred_rand_mean)

    result = {
        "all_unweighted": metrics_all,
        "pearson_top20_unweighted": metrics_pu,
        "pearson_top20_weighted": metrics_pw,
        "random_top20_unweighted_mean": metrics_rand_mean,
    }
    print("=== Test-set results ===")
    print(json.dumps(result, indent=2, ensure_ascii=False,
                     default=lambda o: float(o) if isinstance(o, (np.floating,)) else int(o)))
    print(f"Saved to: {outdir.resolve()}")
    return result


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        cfg = ExperimentConfig(csv_path=sys.argv[1])
    else:
        cfg = CONFIG
    main(cfg)
