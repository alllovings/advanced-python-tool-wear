from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass(frozen=True)
class ExperimentConfig:
    # I/O
    csv_path: str = "FT_features_ALL.csv"
    outdir: str = "./FT_ann_wear_out_all_vs_top20_randomavg"

    # Columns
    id_col: str = "feature"
    y_col: str = "Result"
    process_col: Optional[str] = None

    # Split
    test_size: float = 0.30
    seed: int = 42
    stratify_by_process: bool = False

    # Feature selection
    top_k: int = 20
    random_baseline_n_runs: int = 100
    random_baseline_start_seed: int = 0

    # Weighting
    gamma: float = 1.0
    w_min: float = 0.5
    w_max: float = 2.0

    # ANN
    hidden_layer_sizes: Tuple[int, ...] = (64, 32)
    activation: str = "relu"
    solver: str = "adam"
    alpha: float = 1e-3
    learning_rate_init: float = 1e-3
    max_iter: int = 10000
    early_stopping: bool = True
    validation_fraction: float = 0.2
    n_iter_no_change: int = 50

    # Outputs
    save_plots: bool = True
    save_models: bool = True
    save_random_predictions_each_run: bool = False


CONFIG = ExperimentConfig()
