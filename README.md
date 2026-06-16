# CNC Tool Wear ANN Experiment — Python Optimization

Advanced Python Programming final assignment: Optimizing a CNC tool wear prediction ANN pipeline.

## Overview

Original code: `src/before/train_ann_wear_all_vs_top20_randomavg.py` (683 lines, 1 file)  
Optimized code: `src/after/` (5 files, A+B+C+D optimization applied)

Optimization items applied:
- **A. Data structures / Complexity**: `np.corrcoef` vectorization (176 Pearson calls → 1 matrix op), `heapq.nlargest` O(n log k), `transform()` matrix slicing, `range()` lazy iteration
- **B. Generator / Lazy**: Online average (`running_sum / n`), generator expression in `save_selected_features()`
- **C. Class / SRP**: `@dataclass(frozen=True) ExperimentConfig`, 4 classes (DataLoader/Trainer/Evaluator/Reporter), 1→5 file split
- **D. Decorator**: `@timed`, `@validate_inputs`, `@log_run` + `functools.wraps`

## Project Structure

```
.
├── src/
│   ├── before/   # Original code (1 file, 683 lines)
│   └── after/    # Optimized code (5 files)
├── benchmark/
│   ├── generate_synthetic.py  # Synthetic data generator
│   ├── profile_before.py      # Before profiling script
│   ├── run_benchmark.py       # A/B/C/D benchmark
│   └── validate_after.py      # Before vs After validation
├── results/
│   ├── benchmark_results.csv
│   ├── before_baseline.txt
│   └── env_info.txt
└── report/
    └── report.pdf
```

## Requirements

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Running the Optimized Code

Real CSV data is excluded from this repository (`.gitignore`). Use synthetic data for demonstration:

```bash
# Generate synthetic FT data (same column structure as real data)
python benchmark/generate_synthetic.py --process FT --n_samples 32 --out synthetic_FT.csv

# Run optimized pipeline
python src/after/main.py synthetic_FT.csv

# Run original pipeline
python src/before/train_ann_wear_all_vs_top20_randomavg.py
# (edit CSV_PATH in CONFIG dict first)
```

## Running Benchmarks

```bash
# Before vs After validation (checks np.allclose + feature set identity)
python benchmark/validate_after.py FT_features_ALL.csv

# Full benchmark (4 measurements + decorator overhead)
python benchmark/run_benchmark.py FT_features_ALL.csv
```

## Key Results

| Optimization | Before | After | Improvement |
|---|---|---|---|
| Pearson (176 features) | 4.42 ms | 0.36 ms | **12.5x** |
| random_preds memory (100 runs) | 43,264 B | 656 B | **65.9x** |
| transform() (n=2000) | 920 ms | 1.07 ms | **861x** |
| Full pipeline (30-run mean) | 160.2 ms | 123.2 ms | **1.30x** |
| main() function lines | 235 | 92 | **61% reduction** |
| Files | 1 | 5 | SRP applied |

## FT / RT Process Switching

Before (2 places to edit):
```python
CONFIG["CSV_PATH"] = "RT_features_ALL.csv"
CONFIG["OUTDIR"]   = "./RT_ann_wear_out_..."
```

After (1 argument):
```python
cfg = ExperimentConfig(csv_path="RT_features_ALL.csv")
```

## Validation

All results validated with `np.allclose(rtol=1e-7)` and feature set identity assert — PASSED.
