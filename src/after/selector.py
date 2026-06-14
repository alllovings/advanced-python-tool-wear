import heapq

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from decorators import validate_inputs


def _corrcoef_pearson_matrix(X_mat: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    176개 피처와 y의 Pearson r을 np.corrcoef 1회 호출로 계산.
    Before: compute_pearson() 반복 176회 호출 (O(n) × 176)
    After:  np.corrcoef 1회 → 내부 BLAS 행렬 연산 (O(n × p))
    """
    mat = np.vstack([X_mat.T, y])   # shape: (p+1, n)
    corr = np.corrcoef(mat)         # shape: (p+1, p+1)
    return corr[:-1, -1]            # 마지막 행 = 각 피처와 y의 r값


def _heapq_top_k(abs_r: np.ndarray, feature_cols: list, k: int) -> list:
    """
    상위 k개 피처를 heapq.nlargest O(n log k) 로 선택.
    Before: sort_values().head(k) → 전체 정렬 O(n log n)
    동점 처리: (abs_r, -idx) 키로 인덱스 오름차순 우선 → Before의 stable sort 순서와 일치
    """
    items = [(-ar, i) for i, ar in enumerate(abs_r)]   # nsmallest로 최댓값 추출
    top = heapq.nsmallest(k, items)                     # O(n log k)
    top_sorted = sorted(top, key=lambda x: x[0])       # abs_r 내림차순 유지
    return [feature_cols[i] for _, i in top_sorted]


class ProcessAwareSelectScaleWeight(BaseEstimator, TransformerMixin):
    """
    Fixed Top-K selection and optional Pearson-based weighting.

    selection_mode: 'all' | 'pearson' | 'random'
    weighting: False (weights=1) | True (Pearson r 기반 가중치)
    process_col=None 가정 시 transform()을 행렬 연산으로 벡터화.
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
        process_col = self.process_col
        proc = None
        if process_col is not None and process_col in X.columns:
            proc = X[process_col].astype(str)

        feature_cols = [
            c for c in X.columns
            if c != process_col and np.issubdtype(X[c].dtype, np.number)
        ]
        if not feature_cols:
            raise ValueError("No numeric feature columns found for training.")
        return proc, feature_cols

    @validate_inputs
    def fit(self, X, y=None):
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

            X_mat = Xp.to_numpy(dtype=float)
            # np.corrcoef 벡터화: 176 pearson 호출 → 1회 행렬 연산
            pearson_r = _corrcoef_pearson_matrix(X_mat, yp)
            abs_r = np.abs(pearson_r)

            if self.selection_mode == "all":
                selected_cols = feature_cols.copy()
                sel_r = pearson_r
                sel_abs_r = abs_r

            elif self.selection_mode == "pearson":
                # heapq.nlargest O(n log k) 대신 nsmallest on negated
                selected_cols = _heapq_top_k(abs_r, feature_cols, self.top_k_)
                sel_idx = [feature_cols.index(c) for c in selected_cols]
                sel_r = pearson_r[sel_idx]
                sel_abs_r = abs_r[sel_idx]

            elif self.selection_mode == "random":
                rng = np.random.RandomState(int(self.random_seed) + idx_proc)
                selected_cols = rng.choice(feature_cols, size=self.top_k_, replace=False).tolist()
                sel_idx = [feature_cols.index(c) for c in selected_cols]
                sel_r = pearson_r[sel_idx]
                sel_abs_r = abs_r[sel_idx]

            else:
                raise ValueError(f"Unknown selection_mode: {self.selection_mode}")

            Xs = Xp[selected_cols].to_numpy(dtype=float)
            mean_ = Xs.mean(axis=0)
            std_ = Xs.std(axis=0)
            std_[std_ == 0] = 1.0

            if self.weighting:
                base = sel_abs_r / (sel_abs_r.mean() + 1e-12)
                weights = np.clip(np.power(base, float(self.gamma)), float(self.w_min), float(self.w_max))
            else:
                weights = np.ones(len(selected_cols), dtype=float)

            self.process_models_[p] = {
                "selected_cols": selected_cols,
                "pearson_r": sel_r,
                "abs_r": sel_abs_r,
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

        # PROCESS_COL=None → 모든 행이 __global__ 하나의 모델
        # → 행 단위 for 루프 대신 행렬 슬라이싱으로 한번에 처리
        if self.process_col is None or self.process_col not in X.columns:
            model_p = self.process_models_["__global__"]
            cols = model_p["selected_cols"]
            X_mat = X[cols].to_numpy(dtype=float)           # (n, k) 슬라이싱
            X_mat = (X_mat - model_p["mean"]) / model_p["std"]  # 브로드캐스트 정규화
            return X_mat * model_p["weights"]               # 브로드캐스트 가중치

        # PROCESS_COL 있는 경우: 기존 행 단위 처리 유지
        proc_values = X[self.process_col].astype(str).tolist()
        out = np.zeros((len(X), self.output_dim_), dtype=float)
        for i, p in enumerate(proc_values):
            p_use = p if p in self.process_models_ else "__global__"
            if p_use not in self.process_models_:
                raise ValueError(f"Unseen process label during transform: {p}")
            model_p = self.process_models_[p_use]
            row = X.iloc[i][model_p["selected_cols"]].to_numpy(dtype=float)
            out[i] = (row - model_p["mean"]) / model_p["std"] * model_p["weights"]
        return out
