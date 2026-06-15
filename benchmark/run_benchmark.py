"""
벤치마크 스크립트 — Before vs After 비교 4가지 측정 + decorator 오버헤드
실행: python benchmark/run_benchmark.py [CSV경로]
결과: results/benchmark_results.csv, results/env_info.txt
"""

import importlib.util
import platform
import sys
import time
import timeit
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src" / "after"))
sys.path.insert(0, str(PROJECT / "src" / "before"))

RESULTS = PROJECT / "results"
RESULTS.mkdir(exist_ok=True)

csv_path = sys.argv[1] if len(sys.argv) >= 2 else str(PROJECT / "FT_features_ALL.csv")

# ---------- Before 모듈 로드 ----------
spec = importlib.util.spec_from_file_location(
    "before", PROJECT / "src/before/train_ann_wear_all_vs_top20_randomavg.py"
)
bmod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bmod)

# ---------- 공통 데이터 ----------
df = pd.read_csv(csv_path)
y = pd.to_numeric(df["Result"], errors="coerce").to_numpy(dtype=float)
ids = df["feature"].astype(str).to_numpy()
keep = [c for c in df.columns if c not in ["feature", "Result"]]
X = df[keep].copy()
X_train, X_test, y_train, y_test, _, _ = train_test_split(
    X, y, ids, test_size=0.30, random_state=42, shuffle=True
)

n_features = X_train.shape[1]
yp_arr = y_train
X_mat = X_train.to_numpy(dtype=float)
print(f"데이터: train={X_train.shape}, test={X_test.shape}")

# ---------- After 임포트 ----------
from config import ExperimentConfig
from experiment import Evaluator, Trainer
from selector import ProcessAwareSelectScaleWeight, _corrcoef_pearson_matrix, _heapq_top_k

rows = []


# ===========================================================
# 측정 1: compute_pearson 반복 vs np.corrcoef
# ===========================================================
print("\n[1/5] compute_pearson 반복 vs np.corrcoef 벡터화")
feature_sizes = [10, 50, 100, 176, 500]

for n_feat in feature_sizes:
    X_sub = X_mat[:, :min(n_feat, n_features)]
    y_sub = yp_arr
    feat_list = [f"f{i}" for i in range(X_sub.shape[1])]

    # Before: 반복 호출 (50회 반복)
    def before_pearson():
        for col_idx in range(X_sub.shape[1]):
            bmod.compute_pearson(X_sub[:, col_idx], y_sub)

    # After: np.corrcoef 1회
    def after_pearson():
        _corrcoef_pearson_matrix(X_sub, y_sub)

    # warm-up
    before_pearson(); after_pearson()

    n_repeat = 50
    t_before = timeit.timeit(before_pearson, number=n_repeat) / n_repeat * 1000  # ms
    t_after  = timeit.timeit(after_pearson,  number=n_repeat) / n_repeat * 1000

    speedup = t_before / t_after if t_after > 0 else float("inf")
    print(f"  n_feat={X_sub.shape[1]:>3}: before={t_before:.3f}ms  after={t_after:.3f}ms  speedup={speedup:.2f}x")
    rows.append({
        "benchmark": "pearson_vectorize",
        "n_feat": X_sub.shape[1],
        "before_ms": round(t_before, 4),
        "after_ms":  round(t_after,  4),
        "speedup":   round(speedup,  3),
        "unit": "ms/call",
    })


# ===========================================================
# 측정 2: random_preds 누적 vs 온라인 평균 (메모리)
# ===========================================================
print("\n[2/5] random_preds 누적 vs 온라인 평균 (peak memory)")
n_runs_list = [10, 50, 100, 200]
dummy_pred = np.random.rand(X_test.shape[0])

for n_runs in n_runs_list:
    # Before: 리스트 누적
    tracemalloc.start()
    preds_list = []
    for _ in range(n_runs):
        preds_list.append(dummy_pred.copy())
    arr = np.vstack(preds_list)
    _ = np.mean(arr, axis=0)
    _, peak_before = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # After: 온라인 평균
    tracemalloc.start()
    running = None
    for i in range(n_runs):
        p = dummy_pred.copy()
        running = p.copy() if running is None else running + p
    _ = running / n_runs
    _, peak_after = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    ratio = peak_before / peak_after if peak_after > 0 else float("inf")
    print(f"  n_runs={n_runs:>3}: before={peak_before:>8,}B  after={peak_after:>8,}B  ratio={ratio:.2f}x")
    rows.append({
        "benchmark": "online_avg_memory",
        "n_runs": n_runs,
        "before_bytes": peak_before,
        "after_bytes":  peak_after,
        "ratio": round(ratio, 3),
        "unit": "peak_bytes",
    })


# ===========================================================
# 측정 3: transform() for 루프 vs 행렬 벡터화
# ===========================================================
print("\n[3/5] transform() 행 단위 for 루프 vs 행렬 벡터화")

# 공통 setup: selector fit
n_samples_list = [22, 100, 500, 2000]

for n_samp in n_samples_list:
    if n_samp <= len(X_train):
        X_s = X_train.iloc[:n_samp].copy()
        y_s = y_train[:n_samp]
    else:
        # 실제 컬럼 구조 유지하되 값은 난수 (타이밍 측정용)
        rng = np.random.RandomState(0)
        X_mat_real = X_train.to_numpy(dtype=float)
        col_means = X_mat_real.mean(axis=0)
        col_stds  = np.maximum(X_mat_real.std(axis=0), 1e-9)
        synth_mat = rng.normal(0, 1, (n_samp, n_features)) * col_stds + col_means
        X_s = pd.DataFrame(synth_mat, columns=X_train.columns)
        y_s = rng.uniform(float(y_train.min()), float(y_train.max()), n_samp)

    cfg_sel = ExperimentConfig()
    sel = ProcessAwareSelectScaleWeight(
        top_k=20, process_col=None, selection_mode="pearson", weighting=False
    )
    sel.fit(X_s, y_s)

    # Before: 행 단위 for 루프 (원래 transform 로직)
    def before_transform():
        proc_values = ["__global__"] * len(X_s)
        out = np.zeros((len(X_s), sel.output_dim_), dtype=float)
        for i, p in enumerate(proc_values):
            model_p = sel.process_models_[p]
            row = X_s.iloc[i][model_p["selected_cols"]].to_numpy(dtype=float)
            row = (row - model_p["mean"]) / model_p["std"]
            out[i, :] = row * model_p["weights"]
        return out

    # After: 행렬 슬라이싱 (vectorized transform)
    def after_transform():
        model_p = sel.process_models_["__global__"]
        X_mat_t = X_s[model_p["selected_cols"]].to_numpy(dtype=float)
        X_mat_t = (X_mat_t - model_p["mean"]) / model_p["std"]
        return X_mat_t * model_p["weights"]

    # warm-up
    before_transform(); after_transform()

    n_repeat = 100
    t_before = timeit.timeit(before_transform, number=n_repeat) / n_repeat * 1000
    t_after  = timeit.timeit(after_transform,  number=n_repeat) / n_repeat * 1000
    speedup = t_before / t_after if t_after > 0 else float("inf")
    print(f"  n_samp={n_samp:>4}: before={t_before:.3f}ms  after={t_after:.3f}ms  speedup={speedup:.2f}x")
    rows.append({
        "benchmark": "transform_vectorize",
        "n_samp": n_samp,
        "before_ms": round(t_before, 4),
        "after_ms":  round(t_after,  4),
        "speedup":   round(speedup,  3),
        "unit": "ms/call",
    })


# ===========================================================
# 측정 4: 전체 파이프라인 Before vs After (warm-up 1회, 30회)
# ===========================================================
print("\n[4/5] 전체 파이프라인 Before vs After (warm-up 1, 30회 반복)")

bmod.CONFIG["CSV_PATH"]    = csv_path
bmod.CONFIG["SAVE_PLOTS"]  = False
bmod.CONFIG["SAVE_MODELS"] = False
bmod.CONFIG["OUTDIR"]      = str(RESULTS / "_bench_before_run")
bmod.CONFIG["RANDOM_BASELINE_N_RUNS"] = 5   # 반복 측정 시간 단축용

cfg_bench = ExperimentConfig(
    csv_path=csv_path, save_plots=False, save_models=False,
    random_baseline_n_runs=5,
    outdir=str(RESULTS / "_bench_after_run"),
)
trainer_b = Trainer(cfg_bench)
evaluator_b = Evaluator()

def pipeline_before():
    import importlib.util as ilu
    bmod.CONFIG["RANDOM_BASELINE_N_RUNS"] = 5
    # 핵심 경로: pearson fit + transform만 측정 (ANN fit은 stochastic — 별도)
    m = bmod.build_model("pearson_top20_unweighted", random_seed=42)
    m.fit(X_train, y_train)
    m.predict(X_test)

def pipeline_after():
    m = trainer_b.build_model("pearson_top20_unweighted", random_seed=42)
    m.fit(X_train, y_train)
    m.predict(X_test)

# warm-up
pipeline_before(); pipeline_after()

n_repeat = 30
times_before = []
times_after  = []

for _ in range(n_repeat):
    t0 = time.perf_counter()
    pipeline_before()
    times_before.append(time.perf_counter() - t0)

for _ in range(n_repeat):
    t0 = time.perf_counter()
    pipeline_after()
    times_after.append(time.perf_counter() - t0)

tb_mean, tb_std = np.mean(times_before)*1000, np.std(times_before)*1000
ta_mean, ta_std = np.mean(times_after)*1000,  np.std(times_after)*1000
speedup_pipe = tb_mean / ta_mean if ta_mean > 0 else float("inf")

print(f"  Before: {tb_mean:.1f} ± {tb_std:.1f} ms")
print(f"  After:  {ta_mean:.1f} ± {ta_std:.1f} ms")
print(f"  Speedup: {speedup_pipe:.2f}x")
rows.append({
    "benchmark": "pipeline_full",
    "before_ms_mean": round(tb_mean, 2),
    "before_ms_std":  round(tb_std, 2),
    "after_ms_mean":  round(ta_mean, 2),
    "after_ms_std":   round(ta_std, 2),
    "speedup":        round(speedup_pipe, 3),
    "n_repeat": n_repeat,
    "unit": "ms/pipeline (pearson case, n_random=5)",
})


# ===========================================================
# 측정 4-1: decorator 오버헤드 단독 측정
# ===========================================================
print("\n[5/5] decorator 오버헤드 측정 (@timed, @validate_inputs, @log_run)")
import functools, logging
from decorators import timed, validate_inputs, log_run

logging.disable(logging.CRITICAL)   # log_run 출력 억제

def noop(): pass

@timed
def noop_timed(): pass

@log_run
def noop_log_run(): pass

@validate_inputs
def noop_validate(self, X, y=None): pass

class _FakeTransformer:
    pass

fake_self = _FakeTransformer()
fake_df = X_train.head(5)
fake_y  = y_train[:5]

n_overhead = 100000

t_bare    = timeit.timeit(noop,       number=n_overhead) / n_overhead * 1e6   # us
t_timed   = timeit.timeit(noop_timed, number=n_overhead) / n_overhead * 1e6
t_log     = timeit.timeit(noop_log_run, number=n_overhead) / n_overhead * 1e6
t_validate = timeit.timeit(lambda: noop_validate(fake_self, fake_df, fake_y), number=n_overhead) / n_overhead * 1e6

print(f"  bare function:      {t_bare:.3f} us")
print(f"  @timed overhead:    {t_timed - t_bare:.3f} us  (total {t_timed:.3f} us)")
print(f"  @log_run overhead:  {t_log - t_bare:.3f} us  (total {t_log:.3f} us)")
print(f"  @validate_inputs:   {t_validate:.3f} us  (DataFrame isinstance check)")

logging.disable(logging.NOTSET)

rows.append({
    "benchmark": "decorator_overhead",
    "bare_us": round(t_bare, 4),
    "timed_us": round(t_timed, 4),
    "timed_overhead_us": round(t_timed - t_bare, 4),
    "log_run_us": round(t_log, 4),
    "log_run_overhead_us": round(t_log - t_bare, 4),
    "validate_inputs_us": round(t_validate, 4),
    "n_repeat": n_overhead,
    "unit": "us/call",
})


# ===========================================================
# 결과 저장
# ===========================================================
results_df = pd.DataFrame(rows)
out_csv = RESULTS / "benchmark_results.csv"
results_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
print(f"\n결과 저장: {out_csv}")

# 환경 정보
import sklearn, joblib as jl
env_lines = [
    "== 측정 환경 ==",
    f"OS:            {platform.system()} {platform.release()} {platform.machine()}",
    f"Python:        {sys.version}",
    f"NumPy:         {np.__version__}",
    f"Pandas:        {pd.__version__}",
    f"scikit-learn:  {sklearn.__version__}",
    f"joblib:        {jl.__version__}",
    f"CPU:           {platform.processor()}",
    f"",
    f"== 입력 데이터 ==",
    f"CSV:           {csv_path}",
    f"데이터 shape:   전체={df.shape}, train={X_train.shape}, test={X_test.shape}",
    f"Seed:          42",
    f"Warm-up:       있음 (각 측정 전 1회)",
]
env_path = RESULTS / "env_info.txt"
env_path.write_text("\n".join(env_lines), encoding="utf-8")
print(f"환경 저장:  {env_path}")
print("\n=== 벤치마크 완료 ===")
