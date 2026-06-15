"""
generate_synthetic.py
---------------------
실제 연구 데이터(FT_features_ALL.csv / RT_features_ALL.csv)와 동일한 컬럼 구조·
통계 특성을 가진 synthetic 데이터를 생성합니다.

Usage:
    python benchmark/generate_synthetic.py            # FT 32샘플 생성 (기본)
    python benchmark/generate_synthetic.py --process RT --n_samples 34
    python benchmark/generate_synthetic.py --process FT --n_samples 200 --seed 99
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# 피처별 통계는 실제 데이터에서 추출된 값 (실제 데이터 비공개)
STATS_FILE = Path(__file__).parent / "_column_stats.json"


def load_stats() -> dict:
    if not STATS_FILE.exists():
        raise FileNotFoundError(
            f"{STATS_FILE} 없음. "
            "실제 데이터가 있는 환경에서 generate_synthetic.py를 한 번 실행하여 통계 파일을 생성하세요."
        )
    with open(STATS_FILE, encoding="utf-8") as f:
        return json.load(f)


def generate(process: str, n_samples: int, seed: int) -> pd.DataFrame:
    stats = load_stats()
    rng = np.random.default_rng(seed)

    columns = stats["columns"]
    feature_cols = [c for c in columns if c not in ("feature", "Result")]

    key_mean = f"{process.lower()}_mean"
    key_std  = f"{process.lower()}_std"

    rows = []
    for i in range(n_samples):
        row = {
            "feature": f"{process}_synthetic_file{i + 1}",
        }
        for col in feature_cols:
            mu  = stats["stats"][col][key_mean]
            sig = stats["stats"][col][key_std]
            row[col] = float(rng.normal(mu, sig))

        result_min = stats[f"{process.lower()}_result"]["min"]
        result_max = stats[f"{process.lower()}_result"]["max"]
        row["Result"] = float(rng.uniform(result_min, result_max))
        rows.append(row)

    return pd.DataFrame(rows, columns=columns)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic tool-wear dataset generator")
    parser.add_argument("--process",   default="FT",  choices=["FT", "RT"], help="FT(정삭) or RT(황삭)")
    parser.add_argument("--n_samples", default=None,  type=int,             help="생성할 샘플 수 (기본: FT=32, RT=34)")
    parser.add_argument("--seed",      default=0,     type=int,             help="random seed")
    parser.add_argument("--out",       default=None,                        help="출력 CSV 경로 (기본: 자동)")
    args = parser.parse_args()

    default_n = {"FT": 32, "RT": 34}
    n = args.n_samples if args.n_samples is not None else default_n[args.process]

    df = generate(args.process, n, args.seed)

    out_path = Path(args.out) if args.out else Path(f"{args.process}_features_synthetic.csv")
    df.to_csv(out_path, index=False)
    print(f"[generate_synthetic] {args.process} × {n} 샘플 → {out_path}  (seed={args.seed})")
    print(f"  shape: {df.shape},  Result range: {df['Result'].min():.4f} ~ {df['Result'].max():.4f}")


if __name__ == "__main__":
    main()
