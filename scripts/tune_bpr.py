"""Script tinh chỉnh siêu tham số `BPRRecommender` trên MovieLens-100K.

Thực hiện tìm kiếm lưới theo phân chia 3 phần (Sub-Train / Validation / Test) nhằm
tránh rò rỉ tập kiểm tra, sau đó lưu kết quả vào `results/bpr_ml100k_tuning.json`.

Cách chạy:
    python scripts/tune_bpr.py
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
from recsys.models.bpr import BPRRecommender
from recsys.models.matrix_factorization import MatrixFactorizationRecommender
from recsys.models.popularity import PopularityRecommender


def _round_metrics(raw: dict[str, float]) -> dict[str, float]:
    return {k: round(float(v), 4) for k, v in raw.items() if not k.startswith("_")}


def main() -> None:
    """Chạy tìm kiếm lưới cho BPR trên tập Validation và đối sánh trên tập Test."""
    data_dir = ROOT_DIR / "data" / "ml-100k"
    dataset = MovieLensDataLoader(data_dir=data_dir).load()

    train_full_ds, test_ds = dataset.train_test_split(
        test_ratio=0.2,
        random_state=42,
        stratified=True,
    )
    sub_train_ds, val_ds = train_full_ds.train_test_split(
        test_ratio=0.15,
        random_state=42,
        stratified=True,
    )

    k = 10
    rating_threshold = 3.5
    evaluator = ModelEvaluator(
        metrics=[PrecisionAtK(), RecallAtK(), NDCGAtK(), MAPAtK(), HitRateAtK()]
    )

    pop_val_model = PopularityRecommender(strategy="count").fit(sub_train_ds)
    pop_val_res = _round_metrics(
        evaluator.evaluate(
            pop_val_model, sub_train_ds, val_ds, k=k, rating_threshold=rating_threshold
        )
    )
    print(
        f"[Validation Baseline Popularity] NDCG@{k}: {pop_val_res['NDCG@10']:.4f} | "
        f"HR@{k}: {pop_val_res['HitRate@10']:.4f}\n"
    )

    param_grid: dict[str, list[Any]] = {
        "n_factors": [32, 64],
        "lr": [0.015, 0.03],
        "reg": [0.002, 0.005],
        "n_epochs": [40, 60],
        "batch_size": [256, 512],
    }

    keys, values = zip(*param_grid.items(), strict=True)
    combinations = [dict(zip(keys, v, strict=True)) for v in itertools.product(*values)]

    trials: list[dict[str, Any]] = []
    best_trial: dict[str, Any] | None = None

    print(
        f"Running BPR Grid Search ({len(combinations)} trials) on Sub-Train "
        f"({sub_train_ds.num_interactions:,}) -> Val ({val_ds.num_interactions:,})..."
    )

    for idx, params in enumerate(combinations, start=1):
        t0 = time.perf_counter()
        model = BPRRecommender(**params, random_state=42).fit(sub_train_ds)
        fit_sec = round(time.perf_counter() - t0, 3)

        val_res = _round_metrics(
            evaluator.evaluate(
                model, sub_train_ds, val_ds, k=k, rating_threshold=rating_threshold
            )
        )
        trial_record: dict[str, Any] = {
            "trial": idx,
            **params,
            "final_loss": round(model.loss_history[-1], 4),
            "val_NDCG@10": val_res["NDCG@10"],
            "val_HitRate@10": val_res["HitRate@10"],
            "val_Precision@10": val_res["Precision@10"],
            "fit_time_seconds": fit_sec,
        }
        trials.append(trial_record)
        print(
            f"[{idx:02d}/{len(combinations)}] {params} -> "
            f"Loss={trial_record['final_loss']:.4f} | "
            f"val NDCG@10={val_res['NDCG@10']:.4f} | HR@10={val_res['HitRate@10']:.4f} ({fit_sec:.2f}s)"
        )

        if best_trial is None or trial_record["val_NDCG@10"] > best_trial["val_NDCG@10"]:
            best_trial = trial_record

    assert best_trial is not None

    test_comparison: dict[str, Any] = {}
    for label, eval_model in (
        ("Popularity(count)", PopularityRecommender(strategy="count")),
        (
            "MatrixFactorization_SGD(factors=20, epochs=15)",
            MatrixFactorizationRecommender(
                n_factors=20, n_epochs=15, lr=0.005, reg=0.02, random_state=42
            ),
        ),
        (
            "BPR_Default(factors=64, lr=0.03, reg=0.005, epochs=40, batch_size=256)",
            BPRRecommender(random_state=42),
        ),
        (
            "BPR_BestVal",
            BPRRecommender(
                n_factors=best_trial["n_factors"],
                lr=best_trial["lr"],
                reg=best_trial["reg"],
                n_epochs=best_trial["n_epochs"],
                batch_size=best_trial["batch_size"],
                random_state=42,
            ),
        ),
    ):
        t0 = time.perf_counter()
        eval_model.fit(train_full_ds)
        fit_sec = round(time.perf_counter() - t0, 3)
        test_res = _round_metrics(
            evaluator.evaluate(
                eval_model, train_full_ds, test_ds, k=k, rating_threshold=rating_threshold
            )
        )
        test_comparison[label] = {
            "model_name": eval_model.name,
            "fit_time_seconds": fit_sec,
            **test_res,
        }

    output_payload = {
        "experiment": {
            "name": "BPR hyperparameter tuning on MovieLens-100K",
            "command": "python scripts/tune_bpr.py",
            "dataset": "MovieLens-100K",
            "outer_split": {"test_ratio": 0.2, "random_state": 42, "stratified": True},
            "inner_val_split": {
                "val_ratio_from_train": 0.15,
                "random_state": 42,
                "stratified": True,
            },
            "evaluation": {"k": k, "rating_threshold": rating_threshold},
            "model_random_state": 42,
            "tuning_grid": param_grid,
        },
        "validation_baseline": {
            "model_name": pop_val_model.name,
            **pop_val_res,
        },
        "best_validation_trial": best_trial,
        "test_set_comparison": test_comparison,
        "trials": trials,
    }

    out_path = ROOT_DIR / "results" / "bpr_ml100k_tuning.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(output_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nBest Validation Trial: {best_trial}")
    print(f"Saved tuning results to: {out_path}")


if __name__ == "__main__":
    main()
