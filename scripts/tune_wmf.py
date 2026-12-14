"""Script tinh chỉnh siêu tham số `WMFRecommender` trên MovieLens-100K.

Thực hiện tìm kiếm lưới theo phân chia 3 phần (Sub-Train / Validation / Test) nhằm
tránh rò rỉ tập kiểm tra, sau đó lưu kết quả vào `results/wmf_ml100k_tuning.json`.

Cách chạy:
    python scripts/tune_wmf.py
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from recsys.data.loaders import MovieLensDataLoader
from recsys.evaluation.evaluator import ModelEvaluator
from recsys.evaluation.metrics import (
    HitRateAtK,
    MAPAtK,
    NDCGAtK,
    PrecisionAtK,
    RecallAtK,
)
from recsys.models.improved_mf import WMFRecommender
from recsys.models.matrix_factorization import MatrixFactorizationRecommender
from recsys.models.popularity import PopularityRecommender


def _round_metrics(raw: dict[str, float]) -> dict[str, float]:
    return {k: round(float(v), 4) for k, v in raw.items() if not k.startswith("_")}


def main() -> None:
    """Chạy tìm kiếm lưới cho WMF trên tập Validation và đối sánh trên tập Test."""
    data_dir = ROOT_DIR / "data" / "ml-100k"
    dataset = MovieLensDataLoader(data_dir=data_dir).load()

    train_full_ds, test_ds = dataset.train_test_split(
        test_ratio=0.2, random_state=42, stratified=True
    )
    sub_train_ds, val_ds = train_full_ds.train_test_split(
        test_ratio=0.15, random_state=42, stratified=True
    )

    k = 10
    rating_threshold = 3.5
    evaluator = ModelEvaluator(
        metrics=[PrecisionAtK(), RecallAtK(), NDCGAtK(), MAPAtK(), HitRateAtK()]
    )

    param_grid: dict[str, list[Any]] = {
        "n_factors": [16, 32, 64],
        "alpha": [0.5, 1.5, 3.0],
        "reg": [30.0, 50.0],
        "time_decay": [0.0, 0.5],
    }

    keys, values = zip(*param_grid.items(), strict=True)
    combinations = [dict(zip(keys, v, strict=True)) for v in itertools.product(*values)]

    trials: list[dict[str, Any]] = []
    best_trial: dict[str, Any] | None = None

    print(
        f"Running WMF Grid Search ({len(combinations)} trials) on Sub-Train "
        f"({sub_train_ds.num_interactions:,}) -> Val ({val_ds.num_interactions:,})..."
    )

    for idx, params in enumerate(combinations, start=1):
        t0 = time.perf_counter()
        model = WMFRecommender(
            **params,
            n_iters=15,
            confidence_mode="linear",
            time_decay_mode="normalized",
            random_state=42,
        ).fit(sub_train_ds)
        fit_sec = round(time.perf_counter() - t0, 3)

        val_res = _round_metrics(
            evaluator.evaluate(
                model, sub_train_ds, val_ds, k=k, rating_threshold=rating_threshold
            )
        )
        trial_record: dict[str, Any] = {
            "trial": idx,
            **params,
            "n_iters": 15,
            "final_loss": round(model.loss_history[-1], 2),
            "val_NDCG@10": val_res["NDCG@10"],
            "val_HitRate@10": val_res["HitRate@10"],
            "val_Precision@10": val_res["Precision@10"],
            "fit_time_seconds": fit_sec,
        }
        trials.append(trial_record)
        print(
            f"[{idx:02d}/{len(combinations)}] {params} -> "
            f"val NDCG@10={val_res['NDCG@10']:.4f} | HR@10={val_res['HitRate@10']:.4f} ({fit_sec:.2f}s)"
        )

        if best_trial is None or trial_record["val_NDCG@10"] > best_trial["val_NDCG@10"]:
            best_trial = trial_record

    assert best_trial is not None

    baselines: dict[str, Any] = {}
    for label, base_model in (
        ("Popularity(count)", PopularityRecommender(strategy="count")),
        (
            "MatrixFactorization_SGD(factors=20, epochs=15)",
            MatrixFactorizationRecommender(
                n_factors=20, n_epochs=15, lr=0.005, reg=0.02, random_state=42
            ),
        ),
        (
            "WMF_Default(factors=32, alpha=1.5, reg=50.0, time_decay=0.0)",
            WMFRecommender(random_state=42),
        ),
        (
            "WMF_BestVal",
            WMFRecommender(
                n_factors=best_trial["n_factors"],
                alpha=best_trial["alpha"],
                reg=best_trial["reg"],
                time_decay=best_trial["time_decay"],
                n_iters=15,
                random_state=42,
            ),
        ),
    ):
        t0 = time.perf_counter()
        base_model.fit(train_full_ds)
        fit_sec = round(time.perf_counter() - t0, 3)
        test_res = _round_metrics(
            evaluator.evaluate(
                base_model, train_full_ds, test_ds, k=k, rating_threshold=rating_threshold
            )
        )
        baselines[label] = {
            "model_name": base_model.name,
            "fit_time_seconds": fit_sec,
            **test_res,
        }

    output_payload = {
        "experiment": {
            "name": "WMF (Implicit ALS) hyperparameter tuning on MovieLens-100K",
            "command": "python scripts/tune_wmf.py",
            "dataset": "MovieLens-100K",
            "outer_split": {"test_ratio": 0.2, "random_state": 42, "stratified": True},
            "inner_val_split": {
                "val_ratio_from_train": 0.15,
                "random_state": 42,
                "stratified": True,
            },
            "evaluation": {"k": k, "rating_threshold": rating_threshold},
            "tuning_grid": param_grid,
        },
        "best_validation_trial": best_trial,
        "test_set_comparison": baselines,
        "trials": trials,
    }

    out_path = ROOT_DIR / "results" / "wmf_ml100k_tuning.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(output_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nBest Validation Trial: {best_trial}")
    print(f"Saved tuning results to: {out_path}")


if __name__ == "__main__":
    main()
