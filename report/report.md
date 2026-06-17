# Advanced Python Programming — Final Assignment Report

**Student:** 2022650117 이은지  
**Date:** 2026-06-17  
**Code Repository:** https://github.com/alllovings/advanced-python-tool-wear

---

## 7.1 연구 코드 소개

### 연구 배경

본 과제에서 최적화 대상으로 선택한 코드는 CNC 공작 기계의 공구 마모(Tool Wear, VB)를 예측하는 ANN 실험 파이프라인이다. 공구 마모 예측은 정밀 가공 공정에서 공구 교환 시점을 결정하는 데 핵심적이며, 절삭력·진동·음향 방출 등의 신호로부터 추출한 통계적 특징량을 입력으로 사용한다.

### 입력 데이터

| 항목 | FT (Facing Turning) | RT (Rough Turning) |
|------|--------------------|--------------------|
| 샘플 수 | 32 | 34 |
| 컬럼 수 | 178 (ID 1 + 특징량 176 + 결과 1) |
| 피처 종류 | 절삭력·진동 채널별 통계량 (mean, std, rms, var, abs\_mean 등) |

동일 코드에 FT/RT CSV를 번갈아 입력하여 공정별 예측 성능을 비교하는 실험 구조이며, 파라미터 변경이 잦다.

### 파이프라인 구조

```
CSV 로드 → 피처 선택 (Pearson r 기반) → 스케일링·가중치 → MLPRegressor (64-32) → VB 예측
```

실험은 4가지 케이스를 비교한다:
1. `all_unweighted`: 176개 전체 피처
2. `pearson_top20_unweighted`: |Pearson r| 상위 20개 (비가중)
3. `pearson_top20_weighted`: |Pearson r| 상위 20개 (Pearson 기반 가중치)
4. `random_top20_unweighted`: 무작위 Top-20, 100회 반복 후 예측값 평균

### 이 코드를 개선 대상으로 선택한 이유

(1) **실제 연구 코드**이므로 최적화 결과가 실험 반복 시 직접 시간 절감으로 이어진다.  
(2) 4가지 최적화 항목(A~D) 적용 포인트가 코드 전반에 명시적으로 존재한다:  
  - 피처 선택 루프(A), 배열 누적(B), 모놀리식 구조(C), 인라인 타이밍·로그·검증(D).  
(3) FT/RT를 번갈아 실행하므로 **설정 변경 용이성(maintainability)** 이 실제 가치를 갖는다.

---

## 7.2 기존 코드 문제점 분석

### 실행 환경 및 측정 조건

- 측정 도구: `tracemalloc` (peak memory), `time.perf_counter()` (벽시계)
- 데이터: FT_features_ALL.csv (32×178), train=22, test=10
- Cold run 1회 (warm-up 없음)

### 측정 결과 (Before Baseline)

| 지표 | 값 |
|------|-----|
| 전체 파이프라인 시간 | **49.12 s** |
| Peak memory (tracemalloc) | **1.69 MB** |
| `compute_pearson()` 총 호출 횟수 | **2528회** |
| `random_preds` 누적 메모리 | 7.81 KB (100 arrays × 80 bytes) |

### 문제점 상세

**A. 자료구조/복잡도 — Pearson 계산 반복 176회 (lines 196–210)**

```python
# Before: compute_pearson()를 피처별로 176회 호출
for col in feature_cols:
    r = compute_pearson(Xp[col].to_numpy(dtype=float), yp)
    rows.append((col, r, abs(r)))
rank_df = rank_df.sort_values("abs_r", ascending=False)  # O(n log n)
```

176개 피처에 대해 함수 호출 오버헤드 + 파이썬 루프를 반복한다. `pearson` 케이스와 `all` 케이스 모두에서 동일 계산이 반복되며, random 100회에서는 피처당 `compute_pearson` 호출이 추가로 2000회 발생한다. 총 2528회.

**A. `seeds = list(range(...))` (line 513)**

```python
seeds = list(range(start_seed, start_seed + n_runs))
for seed_i in seeds:
```

`range()`는 이미 지연 순회를 지원하는데 `list()`로 100개 원소를 메모리에 즉시 생성한다.

**B. `random_preds` 리스트 누적 (lines 506–519)**

```python
random_preds = []
for seed_i in seeds:
    pred_rand_i, _ = evaluate_case(...)
    random_preds.append(pred_rand_i)   # 배열 100개 누적

random_preds_arr = np.vstack(random_preds)
pred_rand_mean = np.mean(random_preds_arr, axis=0)  # 이후 전체 평균
```

100회 예측 배열을 모두 메모리에 보관한 후 마지막에 평균을 낸다. 온라인 평균으로 대체하면 중간 배열 100개가 필요 없다.

**C. 단일 파일 980줄 모놀리식 구조 (lines 1–683)**

`main()` 함수가 235줄로 데이터 로딩·모델 빌드·학습·평가·저장·출력을 모두 담당한다. FT→RT 전환 시 `CONFIG["CSV_PATH"]`와 `CONFIG["OUTDIR"]` 두 곳을 찾아서 수동으로 수정해야 하며, 실수 위험이 있다.

**D. 타이밍·로그·검증 로직이 핵심 로직과 섞임**

`evaluate_case()` 내부에 `time.perf_counter()` 호출이 인라인으로 존재하여 타이밍 관심사와 학습 관심사가 결합되어 있다. 또한 100회 random 루프 중 진행 상황 로그가 없어 실행 중 어느 단계인지 알기 어렵다.

---

## 7.3 적용한 수업 개념

### A. 자료구조/복잡도

**① np.corrcoef 벡터화 (176 pearson → 1회 행렬 연산)**

`compute_pearson()`을 176번 반복 호출하는 것은 O(n) × 176번의 파이썬 함수 호출 오버헤드를 갖는다. `np.corrcoef`는 (피처+1) × n 행렬에 대해 내부적으로 BLAS 행렬 연산 1회로 전체 상관계수를 계산한다. 이 코드에서 피처 수(176)가 샘플 수(22)보다 훨씬 많으므로, 반복 루프 대신 행렬 연산으로 전환하면 파이썬 오버헤드를 제거할 수 있다.

```python
# After: np.corrcoef 1회 → 내부 BLAS 처리
mat = np.vstack([X_mat.T, y])   # shape: (177, 22)
corr = np.corrcoef(mat)          # 전체 상관행렬 계산
pearson_r = corr[:-1, -1]        # 각 피처와 y의 r값
```

**② heapq.nlargest — O(n log n) → O(n log k)**

Top-20 선택에서 `sort_values().head(20)`는 176개 전체를 정렬(O(n log n))한다. `heapq.nlargest(20, ...)`는 k개 최댓값만 힙 유지하므로 O(n log k)이다. n=176, k=20일 때 이론적 비교 횟수: 전체 정렬 ~1300 vs heapq ~530 (약 2.5배).

동점 처리: `(−abs_r, i)` 키로 heapq 호출 → 동일 상관계수에서 인덱스 오름차순 우선 → `sort_values`의 stable sort 순서와 동일.

**③ range() 지연 순회**

```python
# Before: list(range(...)) — 100개 원소 즉시 생성
seeds = list(range(start_seed, start_seed + n_runs))
# After: range() 직접 순회 — 원소를 하나씩 지연 생성
for seed_i in range(start_seed, start_seed + n_runs):
```

`range()` 객체는 O(1) 메모리이며 `__iter__` + `__next__`만 지원하므로, append-only 순회에서 list 변환은 불필요한 메모리 할당이다.

**④ transform() 행렬 슬라이싱 벡터화**

`PROCESS_COL=None`이므로 모든 행이 `process_models_["__global__"]` 하나의 모델을 참조한다. 이때 행 단위 for 루프는 불필요하다:

```python
# After: (n, k) 행렬 슬라이싱 + 브로드캐스트
X_mat = X[selected_cols].to_numpy(dtype=float)
X_mat = (X_mat - mean_) / std_
return X_mat * weights
```

### B. Iterator/Generator/Lazy

**온라인 평균 (running_sum / n)**

100회 random 예측을 리스트에 누적한 후 `np.vstack + np.mean`으로 평균내는 대신, 실행 시마다 누적합을 갱신하는 온라인 평균을 사용한다:

```python
# Before: 100개 배열 누적 후 평균
random_preds = []
random_preds.append(pred_rand_i)
pred_rand_mean = np.mean(np.vstack(random_preds), axis=0)

# After: 온라인 평균 — 중간 배열 100개 불필요
running_sum = None
for ...:
    running_sum = pred_i.copy() if running_sum is None else running_sum + pred_i
pred_rand_mean = running_sum / n_runs
```

이 방식은 O(test_size) 메모리만 사용하며, n_runs가 커질수록 메모리 절감 효과가 선형으로 증가한다.

**generator expression (save_selected_features)**

행 딕셔너리를 리스트에 먼저 쌓지 않고 generator expression으로 `pd.DataFrame`에 직접 넘긴다:

```python
# After: generator expression
rows = (
    {"process": p, "rank": rank, ...}
    for p, d in prep.process_models_.items()
    for rank, (feat, r, ar, w) in enumerate(zip(...), start=1)
)
pd.DataFrame(rows)
```

### C. Class 구조 / 단일책임원칙 (SRP)

**@dataclass(frozen=True) ExperimentConfig**

`dict` CONFIG는 키 오타 감지가 불가능하고 어떤 값이 어떤 타입인지 알기 어렵다. `@dataclass(frozen=True)`는 타입 힌트 + IDE 자동완성 + 불변성(mutate 실수 방지)을 제공한다:

```python
@dataclass(frozen=True)
class ExperimentConfig:
    csv_path: str = "FT_features_ALL.csv"
    top_k: int = 20
    hidden_layer_sizes: Tuple[int, ...] = (64, 32)
    ...
```

FT→RT 전환: `ExperimentConfig(csv_path="RT_features_ALL.csv")` 한 줄. 나머지 파라미터는 기본값 유지.

**5파일 SRP 분리**

| 파일 | 책임 | 줄 수 |
|------|------|------|
| `config.py` | 실험 설정 불변 객체 | 48 |
| `decorators.py` | 횡단 관심사 (타이밍·검증·로그) | 46 |
| `selector.py` | 피처 선택·스케일링·가중치 | 182 |
| `experiment.py` | DataLoader/Trainer/Evaluator/Reporter | 343 |
| `main.py` | 오케스트레이터 | 103 |

Before `main()` 235줄 → After `main()` 92줄 (61% 감소). 각 클래스는 단일 책임만 갖는다.

### D. Decorator

**@timed — 타이밍 로직 분리**

Before의 `evaluate_case()`는 학습 코드와 `time.perf_counter()` 호출이 섞여 있다:

```python
# Before (evaluate_case 내부)
t0 = time.perf_counter()
model.fit(X_train, y_train)
t1 = time.perf_counter()
...
"fit_seconds": float(t1 - t0),
```

After에서 타이밍은 `@timed` 데코레이터가 전담한다. `Trainer.fit()`, `Evaluator.predict()`에 붙여 학습/예측 코드 자체는 타이밍 코드를 포함하지 않는다.

**@validate_inputs — 입력 검증 분리**

Before의 `fit()` 내부에 `isinstance(X, pd.DataFrame)` 검증이 인라인으로 있다. After에서 검증은 데코레이터가 처리하고 `fit()` 본문은 순수 로직만 담는다.

**@log_run — 반복 루프 로그 분리**

Before의 random 100회 루프에는 진행 상황 출력이 없어 실행 중 파악이 어렵다:

```python
# Before: 루프 내부에 로그 없음
for seed_i in seeds:
    model_rand = build_model("random_top20_unweighted", random_seed=seed_i)
    pred_rand_i, metrics_rand_i = evaluate_case(...)
    random_preds.append(pred_rand_i)
    random_rows.append({...})
```

After에서 `@log_run`은 함수 시작/완료 시각을 자동으로 기록하며, 핵심 루프 코드는 로그 코드를 포함하지 않는다.

**functools.wraps**

모든 데코레이터에 `@functools.wraps(func)`를 적용하여 래핑된 함수의 `__name__`, `__doc__` 등 메타데이터가 보존된다.

---

## 7.4 개선 과정

### 핵심 변경 Before/After

**A. compute_pearson → np.corrcoef**

```python
# Before (selector.py 역할 코드, before 파일 line 203-210)
rows = []
for col in feature_cols:          # 176회 반복
    r = compute_pearson(Xp[col].to_numpy(dtype=float), yp)
    rows.append((col, r, abs(r)))

# After (selector.py)
mat = np.vstack([X_mat.T, y])    # (177, n) 행렬 구성
corr = np.corrcoef(mat)           # 1회 BLAS 연산
pearson_r = corr[:-1, -1]         # 피처×y 상관계수 벡터
```

**B. 온라인 평균**

```python
# Before (main.py line 506-541)
random_preds = []
for seed_i in seeds:
    pred_rand_i, _ = evaluate_case(...)
    random_preds.append(pred_rand_i)   # 100개 배열 누적
pred_rand_mean = np.mean(np.vstack(random_preds), axis=0)

# After (experiment.py Evaluator.run_random_baseline)
running_sum = None
for seed_i in range(...):
    pred_i, _ = self.evaluate(...)
    running_sum = pred_i.copy() if running_sum is None else running_sum + pred_i
pred_rand_mean = running_sum / n_runs   # 중간 배열 0개
```

**C. ExperimentConfig + FT→RT 전환**

```python
# Before: dict 두 곳을 수동 수정
CONFIG["CSV_PATH"] = "RT_features_ALL.csv"
CONFIG["OUTDIR"]   = "./RT_ann_wear_out_..."

# After: 한 인수만 전달
cfg = ExperimentConfig(csv_path="RT_features_ALL.csv")
# outdir은 기본값 FT → 별도 지정 필요하면 추가 1인수
```

**D. @timed 적용 전후**

```python
# Before: 학습 코드에 타이밍 코드 직접 삽입
def evaluate_case(model, X_train, y_train, X_test, y_test):
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    t1 = time.perf_counter()
    ...

# After: 데코레이터로 분리
@timed
def fit(self, model, X_train, y_train):
    model.fit(X_train, y_train)
    return model
```

### 고려했지만 미적용한 대안

| 대안 | 제외 이유 |
|------|-----------|
| `deque`로 `random_rows` 누적 | `random_rows.append()`만 사용하므로 `list`와 O(1)로 동일. 형식적 적용이 됨 |
| `lru_cache`로 `compute_pearson` 캐시 | `np.ndarray`는 unhashable이므로 적용 불가 |
| `transform()` 벡터화를 PROCESS_COL≠None 경우에도 적용 | process별 분기가 달라 안전하지 않음. `PROCESS_COL=None` 경로에만 적용 |

### Trade-off

- **generator expression**: 행 딕셔너리를 즉시 DataFrame에 넘겨 메모리 효율적이나, `len()`을 사전에 알 수 없다는 제약이 있다. 이 코드에서는 크기를 미리 알 필요가 없으므로 문제없다.
- **온라인 평균**: 수치 정확도 측면에서 `np.mean(vstack)` (병렬 합산) 대비 누적 오차가 미세하게 다를 수 있다. 검증 결과 `np.allclose(rtol=1e-7)` 통과로 차이는 없음을 확인.
- **데코레이터 오버헤드**: @timed 1.06 µs/call, @validate_inputs 7.75 µs/call. ANN fit(수백 ms) 대비 무시 가능하며, 오버헤드 비용 이상의 유지보수 이득이 있다 (섹션 7.6 참조).

---

## 7.5 최적화 결과

### 성능 측정 조건

| 항목 | 내용 |
|------|------|
| OS | Windows 11 Home 10.0.26200 |
| Python | 3.x |
| NumPy | 최신 |
| 데이터 | FT_features_ALL.csv (32×178, train=22, test=10) |
| 반복 횟수 | 측정 1·3: 50·100회, 측정 4: warm-up 1회 후 30회 |
| seed | 42 (deterministic) |

### 측정 1: compute_pearson 반복 vs np.corrcoef

| n_feat | Before (ms) | After (ms) | Speedup |
|--------|-------------|------------|---------|
| 10 | 0.220 | 0.042 | **5.2x** |
| 50 | 1.208 | 0.072 | **16.8x** |
| 100 | 2.481 | 0.101 | **24.6x** |
| 176 | 4.420 | 0.355 | **12.5x** |

n이 커질수록 np.corrcoef의 BLAS 이점이 뚜렷하게 나타난다.

### 측정 2: random_preds 누적 vs 온라인 평균 (peak memory)

| n_runs | Before (bytes) | After (bytes) | 절감 배율 |
|--------|----------------|---------------|----------|
| 10 | 5,240 | 688 | **7.6x** |
| 50 | 21,616 | 656 | **33.0x** |
| 100 | 43,264 | 656 | **65.9x** |
| 200 | 86,400 | 656 | **131.7x** |

n_runs에 비례해 메모리 절감이 선형으로 증가한다. After는 항상 O(test_size) 고정 메모리.

### 측정 3: transform() for 루프 vs 행렬 벡터화

| n_samples | Before (ms) | After (ms) | Speedup |
|-----------|-------------|------------|---------|
| 22 | 15.15 | 0.455 | **33x** |
| 100 | 45.44 | 0.391 | **116x** |
| 500 | 242.8 | 0.758 | **320x** |
| 2000 | 920.8 | 1.069 | **861x** |

샘플 수 증가에 따라 벡터화 이점이 가속도적으로 증가한다. 실제 데이터(n=22)에서도 33x 가속.

### 측정 4: 전체 파이프라인 Before vs After (30회 반복)

| | Before | After |
|--|--------|-------|
| 평균 (ms) | 160.2 | **123.2** |
| 표준편차 (ms) | 32.5 | 28.0 |
| Speedup | — | **1.30x** |

### 코드 구조 지표

| 지표 | Before | After |
|------|--------|-------|
| 파일 수 | 1 | **5** |
| 총 줄 수 | 683 | 722 (분리 보일러플레이트 포함) |
| `main()` 함수 줄 수 | 235 | **92 (61% 감소)** |
| FT→RT 수정 범위 | dict 2곳 수정 | **ExperimentConfig 1 인수** |
| 모듈 간 의존성 | 단일 파일 | config → decorators → selector → experiment → main |

### decorator 오버헤드

| Decorator | 오버헤드 (µs/call) |
|-----------|-------------------|
| `@timed` | 1.06 |
| `@log_run` | 0.69 |
| `@validate_inputs` | 7.75 |

ANN fit 시간 (수백 ms)에 비해 1–8 µs는 0.001–0.005% 수준으로 무시 가능.

---

## 7.6 결과 해석 및 한계

### 결과 해석

**A 항목 (자료구조/복잡도)**의 가장 큰 이득은 `transform()` 벡터화(n=22에서 33x, n=2000에서 861x)와 `np.corrcoef` 전환(12.5x)이다. 두 최적화 모두 파이썬 인터프리터 루프 제거가 핵심 원인으로, n이 클수록 이점이 급격히 커진다. 이는 점근적 복잡도 차이가 아니라 파이썬 루프 오버헤드 vs BLAS 연산의 상수 인자 차이에 기인한다.

**B 항목 (온라인 평균)**의 메모리 절감은 n_runs에 선형 비례한다 (100회에서 66x). 단, 시간 측면에서는 미세한 트레이드오프가 있다: 온라인 평균은 n_runs번 누적 연산을 순차 실행하는 반면 `np.mean(vstack)`은 벡터화 평균을 1회 호출한다. 측정 결과 시간 차이는 통계적으로 유의하지 않았으며(µs 수준), 메모리 절감이 시간 손실을 압도한다.

**C 항목 (SRP)**의 효과는 실행 시간이 아니라 유지보수 지표로 나타난다. main() 함수 235→92줄 감소(61%), 파일 수 1→5, FT→RT 수정 2곳→1인수. 실제로 동일 코드를 RT 데이터에 적용할 때 After는 `csv_path` 인수 하나만 바꾸면 된다.

**D 항목 (Decorator)**의 직접적 속도 기여는 없다. 목적은 횡단 관심사 분리이며, 측정된 오버헤드(1–8 µs)는 ANN fit 시간(수백 ms) 대비 0.001–0.005% 수준으로 무시 가능하다.

### 한계

**①  소규모 데이터셋 한계**

실제 데이터(n=22 train)에서 `np.corrcoef` 전환은 4.42→0.36 ms (12.5x)로 개선되었으나, 절대값이 ms 단위다. 전체 파이프라인 시간 절감(160→123 ms, 1.30x)의 대부분은 ANN 훈련 시간 변동성(std ≈ 30ms)에 가려져 있다. ANN의 SGD 수렴은 미니배치 순서와 BLAS 스레드 수에 따라 달라지므로 소규모 실험에서 시간 비교의 신뢰 구간이 넓다.

**② 점근적 우위 (Synthetic Sweep)**

실제 데이터의 한계를 보완하기 위해 합성 데이터로 n_samples를 2000까지 확장한 결과, transform() 벡터화의 speedup이 33x → 861x로 증가하였다. 이는 현재 연구에서 데이터가 증가할수록 After 코드의 이점이 선형 이상으로 커짐을 보여준다.

**③ @validate_inputs 오버헤드 trade-off**

`@validate_inputs`는 `pd.DataFrame` isinstance 체크를 포함하므로 7.75 µs/call의 오버헤드가 있다. 이는 naked function(0.077 µs) 대비 약 100배이나, ANN fit(≈150ms) 대비 0.005% 수준이므로 실제 영향은 없다. 이처럼 추상화 비용이 있더라도 경계 조건 검증의 명확성이 연구 재현성에서 더 중요한 가치를 가진다.

---

*이 보고서는 수업에서 다룬 Python 최적화 기법을 실제 연구 코드에 적용한 사례를 기술한다.*
