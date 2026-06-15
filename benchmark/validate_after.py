"""
Before vs After 검증 스크립트
실행: python benchmark/validate_after.py [CSV경로]
"""

import sys
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "src" / "after"))
sys.path.insert(0, str(PROJECT / "src" / "before"))

csv_path = sys.argv[1] if len(sys.argv) >= 2 else str(PROJECT / "FT_features_ALL.csv")

# ---------- Before 모듈 로드 ----------
spec = importlib.util.spec_from_file_location(
    "before", PROJECT / "src/before/train_ann_wear_all_vs_top20_randomavg.py"
)
bmod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bmod)

bmod.CONFIG["CSV_PATH"] = csv_path
bmod.CONFIG["SAVE_PLOTS"] = False
bmod.CONFIG["SAVE_MODELS"] = False

# ---------- 공통 데이터 분할 ----------
df = pd.read_csv(csv_path)
y = pd.to_numeric(df["Result"], errors="coerce").to_numpy(dtype=float)
ids = df["feature"].astype(str).to_numpy()
keep = [c for c in df.columns if c not in ["feature", "Result"]]
X = df[keep].copy()
X_train, X_test, y_train, y_test, _, _ = train_test_split(
    X, y, ids, test_size=0.30, random_state=42, shuffle=True
)
print(f"데이터: {df.shape}, train={X_train.shape}, test={X_test.shape}")

# ---------- Before 실행 ----------
model_all_b  = bmod.build_model("all_unweighted",          random_seed=42)
model_pu_b   = bmod.build_model("pearson_top20_unweighted", random_seed=42)
model_pw_b   = bmod.build_model("pearson_top20_weighted",   random_seed=42)

pred_all_b, m_all_b = bmod.evaluate_case(model_all_b,  X_train, y_train, X_test, y_test)
pred_pu_b,  m_pu_b  = bmod.evaluate_case(model_pu_b,   X_train, y_train, X_test, y_test)
pred_pw_b,  m_pw_b  = bmod.evaluate_case(model_pw_b,   X_train, y_train, X_test, y_test)

sel_b_all = model_all_b.regressor_.named_steps["prep"].process_models_["__global__"]["selected_cols"]
sel_b_pu  = model_pu_b.regressor_.named_steps["prep"].process_models_["__global__"]["selected_cols"]
sel_b_pw  = model_pw_b.regressor_.named_steps["prep"].process_models_["__global__"]["selected_cols"]

print(f"\n[Before] all_unweighted:  r2={m_all_b['r2']:.6f}  rmse={m_all_b['rmse']:.8f}  mae={m_all_b['mae']:.8f}")
print(f"[Before] pearson_pu:      r2={m_pu_b['r2']:.6f}  rmse={m_pu_b['rmse']:.8f}  mae={m_pu_b['mae']:.8f}")
print(f"[Before] pearson_pw:      r2={m_pw_b['r2']:.6f}  rmse={m_pw_b['rmse']:.8f}  mae={m_pw_b['mae']:.8f}")
print(f"[Before] selected_pu top5: {sel_b_pu[:5]}")

# ---------- After 실행 ----------
from config import ExperimentConfig
from experiment import Evaluator, Trainer

cfg = ExperimentConfig(csv_path=csv_path, save_plots=False, save_models=False)
trainer  = Trainer(cfg)
evaluator = Evaluator()

model_all_a = trainer.build_model("all_unweighted",          random_seed=42)
model_pu_a  = trainer.build_model("pearson_top20_unweighted", random_seed=42)
model_pw_a  = trainer.build_model("pearson_top20_weighted",   random_seed=42)

pred_all_a, m_all_a = evaluator.evaluate(model_all_a, X_train, y_train, X_test, y_test)
pred_pu_a,  m_pu_a  = evaluator.evaluate(model_pu_a,  X_train, y_train, X_test, y_test)
pred_pw_a,  m_pw_a  = evaluator.evaluate(model_pw_a,  X_train, y_train, X_test, y_test)

sel_a_all = model_all_a.regressor_.named_steps["prep"].process_models_["__global__"]["selected_cols"]
sel_a_pu  = model_pu_a.regressor_.named_steps["prep"].process_models_["__global__"]["selected_cols"]
sel_a_pw  = model_pw_a.regressor_.named_steps["prep"].process_models_["__global__"]["selected_cols"]

print(f"\n[After]  all_unweighted:  r2={m_all_a['r2']:.6f}  rmse={m_all_a['rmse']:.8f}  mae={m_all_a['mae']:.8f}")
print(f"[After]  pearson_pu:      r2={m_pu_a['r2']:.6f}  rmse={m_pu_a['rmse']:.8f}  mae={m_pu_a['mae']:.8f}")
print(f"[After]  pearson_pw:      r2={m_pw_a['r2']:.6f}  rmse={m_pw_a['rmse']:.8f}  mae={m_pw_a['mae']:.8f}")
print(f"[After]  selected_pu top5: {sel_a_pu[:5]}")

# ---------- 검증 (Step 25) ----------
print("\n=== VALIDATION (np.allclose rtol=1e-7) ===")
checks = {
    "allclose r2   (all_unweighted)":  np.allclose(m_all_b["r2"],   m_all_a["r2"],   rtol=1e-7),
    "allclose rmse (all_unweighted)":  np.allclose(m_all_b["rmse"], m_all_a["rmse"], rtol=1e-7),
    "allclose mae  (all_unweighted)":  np.allclose(m_all_b["mae"],  m_all_a["mae"],  rtol=1e-7),
    "allclose r2   (pearson_pu)":      np.allclose(m_pu_b["r2"],    m_pu_a["r2"],    rtol=1e-7),
    "allclose rmse (pearson_pu)":      np.allclose(m_pu_b["rmse"],  m_pu_a["rmse"],  rtol=1e-7),
    "allclose r2   (pearson_pw)":      np.allclose(m_pw_b["r2"],    m_pw_a["r2"],    rtol=1e-7),
    "allclose rmse (pearson_pw)":      np.allclose(m_pw_b["rmse"],  m_pw_a["rmse"],  rtol=1e-7),
    "feature set identical (all)":     set(sel_b_all) == set(sel_a_all),
    "feature set identical (pu)":      set(sel_b_pu)  == set(sel_a_pu),
    "feature set identical (pw)":      set(sel_b_pw)  == set(sel_a_pw),
}

for name, ok in checks.items():
    status = "OK" if ok else "FAIL"
    print(f"  [{status}] {name}")

all_pass = all(checks.values())
print()
print("VALIDATION PASSED" if all_pass else "VALIDATION FAILED")

# ---------- Before 수치 저장 (results/before_baseline.txt 업데이트) ----------
baseline_path = PROJECT / "results" / "before_baseline.txt"
extra = (
    "\n== 예측 지표 (Before, After 비교 기준) ==\n"
    f"  all_unweighted:  r2={m_all_b['r2']:.6f}  rmse={m_all_b['rmse']:.8f}  mae={m_all_b['mae']:.8f}\n"
    f"  pearson_pu:      r2={m_pu_b['r2']:.6f}  rmse={m_pu_b['rmse']:.8f}  mae={m_pu_b['mae']:.8f}\n"
    f"  pearson_pw:      r2={m_pw_b['r2']:.6f}  rmse={m_pw_b['rmse']:.8f}  mae={m_pw_b['mae']:.8f}\n"
    f"\n== 검증 결과 ==\n"
    f"  {'PASSED' if all_pass else 'FAILED'}\n"
)
if baseline_path.exists():
    content = baseline_path.read_text(encoding="utf-8")
    if "예측 지표" not in content:
        baseline_path.write_text(content + extra, encoding="utf-8")
        print(f"\nbefore_baseline.txt 업데이트 완료: {baseline_path}")

sys.exit(0 if all_pass else 1)
