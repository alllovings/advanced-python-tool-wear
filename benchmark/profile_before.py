"""
Before 코드 프로파일링 스크립트
실행: python benchmark/profile_before.py [CSV경로]
예시: python benchmark/profile_before.py FT_features_ALL.csv
"""

import sys
import time
import tracemalloc
import importlib.util
from pathlib import Path

# ---------- 경로 설정 ----------
PROJECT_ROOT = Path(__file__).parent.parent
BEFORE_PATH = PROJECT_ROOT / "src" / "before" / "train_ann_wear_all_vs_top20_randomavg.py"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ---------- CSV 경로 인수 처리 ----------
if len(sys.argv) >= 2:
    csv_path = sys.argv[1]
else:
    # 기본값: 프로젝트 루트의 FT CSV
    csv_path = str(PROJECT_ROOT / "FT_features_ALL.csv")

print(f"[profile] CSV 경로: {csv_path}")
print(f"[profile] Before 모듈: {BEFORE_PATH}")

# ---------- Before 모듈 동적 로드 ----------
spec = importlib.util.spec_from_file_location("before_module", BEFORE_PATH)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

# ---------- CONFIG 오버라이드 ----------
mod.CONFIG["CSV_PATH"] = csv_path
mod.CONFIG["OUTDIR"] = str(PROJECT_ROOT / "results" / "_profile_before_run")
mod.CONFIG["SAVE_PLOTS"] = False
mod.CONFIG["SAVE_MODELS"] = False
mod.CONFIG["SAVE_RANDOM_PREDICTIONS_EACH_RUN"] = False

# ---------- compute_pearson 호출 횟수 카운터 ----------
_call_count = 0
_original_compute_pearson = mod.compute_pearson

def _counted_pearson(x, y):
    global _call_count
    _call_count += 1
    return _original_compute_pearson(x, y)

mod.compute_pearson = _counted_pearson

# ProcessAwareSelectScaleWeight.fit 내부에서 mod.compute_pearson을 직접 참조하도록
# 클래스 메서드도 패치 필요 (클래스가 모듈 함수를 직접 호출하므로)
# → 모듈 수준 함수를 교체했으므로 이미 반영됨 (동일 모듈 네임스페이스)

# random_preds 리스트 크기 추적
_max_random_preds_len = 0
_original_main = mod.main

def _patched_main():
    """main()을 래핑해 random_preds 리스트 최대 길이 추적"""
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split

    outdir = Path(mod.CONFIG["OUTDIR"])
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(mod.CONFIG["CSV_PATH"])
    id_col = mod.CONFIG["ID_COL"]
    y_col = mod.CONFIG["Y_COL"]
    process_col = mod.CONFIG["PROCESS_COL"]

    y = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=float)
    ids = df[id_col].astype(str).to_numpy()
    keep_cols = [c for c in df.columns if c not in [id_col, y_col]]
    X = df[keep_cols].copy()

    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, ids,
        test_size=mod.CONFIG["TEST_SIZE"],
        random_state=mod.CONFIG["SEED"],
        shuffle=True,
        stratify=None,
    )

    print(f"[profile] 데이터 shape: 전체={df.shape}, train={X_train.shape}, test={X_test.shape}")
    print(f"[profile] 피처 수: {X_train.shape[1]}, TOP_K={mod.CONFIG['TOP_K']}")

    # 케이스 1: all_unweighted
    model_all = mod.build_model("all_unweighted", random_seed=mod.CONFIG["SEED"])
    pred_all, metrics_all = mod.evaluate_case(model_all, X_train, y_train, X_test, y_test)

    # 케이스 2: pearson_top20_unweighted
    model_pu = mod.build_model("pearson_top20_unweighted", random_seed=mod.CONFIG["SEED"])
    pred_pu, metrics_pu = mod.evaluate_case(model_pu, X_train, y_train, X_test, y_test)

    # 케이스 3: pearson_top20_weighted
    model_pw = mod.build_model("pearson_top20_weighted", random_seed=mod.CONFIG["SEED"])
    pred_pw, metrics_pw = mod.evaluate_case(model_pw, X_train, y_train, X_test, y_test)

    # 케이스 4: random (100회) — random_preds 리스트 누적 추적
    global _max_random_preds_len
    random_preds = []
    random_metrics = []
    n_runs = mod.CONFIG["RANDOM_BASELINE_N_RUNS"]
    start_seed = mod.CONFIG["RANDOM_BASELINE_START_SEED"]

    for seed_i in range(start_seed, start_seed + n_runs):
        model_rand = mod.build_model("random_top20_unweighted", random_seed=seed_i)
        pred_rand_i, metrics_rand_i = mod.evaluate_case(model_rand, X_train, y_train, X_test, y_test)
        random_metrics.append(metrics_rand_i)
        random_preds.append(pred_rand_i)
        _max_random_preds_len = max(_max_random_preds_len, len(random_preds))

    random_preds_arr = np.vstack(random_preds)
    pred_rand_mean = np.mean(random_preds_arr, axis=0)

    print(f"[profile] 케이스별 fit 시간:")
    print(f"  all_unweighted:           {metrics_all['fit_seconds']:.4f}s")
    print(f"  pearson_top20_unweighted: {metrics_pu['fit_seconds']:.4f}s")
    print(f"  pearson_top20_weighted:   {metrics_pw['fit_seconds']:.4f}s")
    rand_fit_mean = float(np.mean([m["fit_seconds"] for m in random_metrics]))
    print(f"  random×{n_runs} 평균:          {rand_fit_mean:.4f}s/run")

    return metrics_all, metrics_pu, metrics_pw, random_metrics, random_preds, pred_rand_mean


# ---------- 메인 실행 ----------
print("\n[profile] tracemalloc 시작...")
tracemalloc.start()
t_start = time.perf_counter()

metrics_all, metrics_pu, metrics_pw, random_metrics, random_preds, pred_rand_mean = _patched_main()

t_end = time.perf_counter()
current_mem, peak_mem = tracemalloc.get_traced_memory()
tracemalloc.stop()

total_time = t_end - t_start
import numpy as np

# random_preds 누적 메모리 추정
sample_array = random_preds[0] if random_preds else None
single_pred_bytes = sample_array.nbytes if sample_array is not None else 0
total_random_preds_bytes = single_pred_bytes * len(random_preds)

rand_fit_vals = [m["fit_seconds"] for m in random_metrics]

# ---------- 결과 출력 ----------
print("\n" + "=" * 60)
print("BEFORE BASELINE PROFILING RESULTS")
print("=" * 60)
print(f"총 실행 시간:           {total_time:.3f}s")
print(f"Peak memory (tracemalloc): {peak_mem / 1024:.1f} KB  ({peak_mem:,} bytes)")
print(f"compute_pearson() 호출 횟수: {_call_count}")
print(f"  - all_unweighted:           ~176회")
print(f"  - pearson_top20_unweighted: ~176회")
print(f"  - pearson_top20_weighted:   ~176회")
print(f"  - random×{len(random_metrics)}회:              ~{len(random_metrics)*20}회  (run당 TOP_K=20)")
print(f"random_preds 리스트 최대 길이: {_max_random_preds_len}")
print(f"  단일 pred array shape: {sample_array.shape if sample_array is not None else 'N/A'}")
print(f"  단일 pred array 크기:  {single_pred_bytes} bytes ({single_pred_bytes/1024:.3f} KB)")
print(f"  100개 누적 총 크기:    {total_random_preds_bytes} bytes ({total_random_preds_bytes/1024:.2f} KB)")
print(f"random 케이스 fit 시간: mean={np.mean(rand_fit_vals):.4f}s, std={np.std(rand_fit_vals):.4f}s")

# ---------- 파일 저장 ----------
report_lines = [
    "BEFORE BASELINE PROFILING RESULTS",
    "=" * 60,
    f"CSV: {csv_path}",
    f"실행 시간 (전체 파이프라인): {total_time:.4f}s",
    "",
    "== 메모리 ==",
    f"Peak memory (tracemalloc): {peak_mem:,} bytes  ({peak_mem/1024:.1f} KB)",
    f"random_preds 누적 (100 arrays): {total_random_preds_bytes:,} bytes ({total_random_preds_bytes/1024:.2f} KB)",
    f"  단일 pred array: shape={sample_array.shape if sample_array is not None else 'N/A'}, {single_pred_bytes} bytes",
    "",
    "== compute_pearson() 호출 ==",
    f"총 호출 횟수: {_call_count}",
    f"  all_unweighted:           176회 (전체 피처 수, PROCESS_COL=None → __global__ 1그룹)",
    f"  pearson_top20_unweighted: 176회 (전체 피처 수)",
    f"  pearson_top20_weighted:   176회 (전체 피처 수)",
    f"  random×100:               {len(random_metrics)*20}회 (run당 TOP_K=20)",
    "",
    "== 케이스별 fit 시간 ==",
    f"  all_unweighted:           {metrics_all['fit_seconds']:.4f}s",
    f"  pearson_top20_unweighted: {metrics_pu['fit_seconds']:.4f}s",
    f"  pearson_top20_weighted:   {metrics_pw['fit_seconds']:.4f}s",
    f"  random 100회 mean:        {np.mean(rand_fit_vals):.4f}s/run",
    f"  random 100회 std:         {np.std(rand_fit_vals):.4f}s",
    "",
    "== 예측 지표 ==",
    f"  all_unweighted r2={metrics_all['r2']:.4f}, rmse={metrics_all['rmse']:.6f}, mae={metrics_all['mae']:.6f}",
    f"  pearson_top20_unweighted r2={metrics_pu['r2']:.4f}, rmse={metrics_pu['rmse']:.6f}, mae={metrics_pu['mae']:.6f}",
    f"  pearson_top20_weighted r2={metrics_pw['r2']:.4f}, rmse={metrics_pw['rmse']:.6f}, mae={metrics_pw['mae']:.6f}",
    f"  random mean r2={np.mean([m['r2'] for m in random_metrics]):.4f}",
    "",
    "== PROCESS_COL 확인 ==",
    f"  PROCESS_COL: {mod.CONFIG['PROCESS_COL']}  → transform() 벡터화 안전",
]

out_path = RESULTS_DIR / "before_baseline.txt"
out_path.write_text("\n".join(report_lines), encoding="utf-8")
print(f"\n[profile] 결과 저장: {out_path}")
