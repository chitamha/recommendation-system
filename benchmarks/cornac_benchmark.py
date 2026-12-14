"""Đối chuẩn độc lập: DeepSick OOP RecSys (Scratch) vs Cornac 3.0.

Chạy cả hai hệ thống trên cùng một phép chia MovieLens-100K (`test_ratio=0.2`,
`random_state=42`, `stratified=True`) qua `BaseMethod.from_splits(...)` để loại
bỏ sai lệch chia tập. Lưu ý: `cornac.metrics.MAP()` tính trên toàn danh mục thay
vì cắt tại `K`, nên cột `MAP@K` phía Cornac được để `NaN`.
"""

from __future__ import annotations

import contextlib
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, cast

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

for stream in (sys.stdout, sys.stderr):
    reconfig = getattr(stream, "reconfigure", None)
    if callable(reconfig):
        with contextlib.suppress(OSError, ValueError, AttributeError):
            reconfig(encoding="utf-8", errors="backslashreplace")

import cornac
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cornac.eval_methods import BaseMethod
from cornac.metrics import AUC as CornacAUC
from cornac.metrics import NDCG, HitRatio, Precision, Recall
from cornac.metrics import RMSE as CornacRMSE
from cornac.models import BPR as CornacBPR
from cornac.models import NMF as CornacNMF
from cornac.models import SVD, ItemKNN, MostPop
from tabulate import tabulate

from recsys.data import MovieLensDataLoader
from recsys.evaluation import (
    RMSE,
    ExtendedModelEvaluator,
    HitRateAtK,
    MAPAtK,
    NDCGAtK,
    PrecisionAtK,
    RecallAtK,
)
from recsys.models import (
    BPRRecommender,
    ItemKNNRecommender,
    MatrixFactorizationRecommender,
    NMFRecommender,
    PopularityRecommender,
    WMFRecommender,
)


def _resolve_data_dir(data_dir: str = "data/ml-100k") -> Path:
    """Tìm thư mục dữ liệu theo đường dẫn tương đối hoặc gốc dự án."""
    path = Path(data_dir)
    if path.exists():
        return path
    repo_path = PROJECT_ROOT / data_dir
    return repo_path if repo_path.exists() else path


def _resolve_output_dir(output_dir: str = "benchmarks") -> Path:
    """Đảm bảo thư mục xuất kết quả tồn tại."""
    path = Path(output_dir)
    if not path.is_absolute():
        path = PROJECT_ROOT / output_dir
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_benchmark(
    data_dir: str = "data/ml-100k",
    output_dir: str = "benchmarks",
    k: int = 10,
    rating_threshold: float = 3.5,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Thực thi benchmark đối sánh và xuất bảng CSV kèm biểu đồ trực quan."""
    resolved_data_dir = _resolve_data_dir(data_dir)
    out_path = _resolve_output_dir(output_dir)

    print("=" * 88)
    print("OBJECT-ORIENTED RECOMMENDATION SYSTEM: EMPIRICAL BENCHMARK VS CORNAC 3.0")
    print(f"Dataset: MovieLens-100K | Shared Stratified 80/20 Split (seed={random_seed})")
    print(f"Ranking Cutoff: K={k} | Positive Rating Threshold: {rating_threshold}")
    print("=" * 88)

    print("\n[1/3] Loading MovieLens-100K and evaluating Scratch OOP Models...")
    dataset = MovieLensDataLoader(data_dir=resolved_data_dir).load()
    train_ds, test_ds = dataset.train_test_split(
        test_ratio=0.2, random_state=random_seed, stratified=True
    )

    custom_models = [
        ("Popularity (Count)", PopularityRecommender(strategy="count")),
        ("Popularity (Bayesian)", PopularityRecommender(strategy="bayesian_rating")),
        ("ItemKNN (k=20)", ItemKNNRecommender(k_neighbors=20, shrinkage=10.0)),
        (
            "Matrix Factorization (SGD)",
            MatrixFactorizationRecommender(
                n_factors=20, n_epochs=15, lr=0.005, reg=0.02, random_state=random_seed
            ),
        ),
        (
            "BPR (factors=64)",
            BPRRecommender(
                n_factors=64,
                n_epochs=40,
                lr=0.03,
                reg=0.005,
                batch_size=256,
                random_state=random_seed,
            ),
        ),
        (
            "NMF (factors=15)",
            NMFRecommender(
                n_factors=15,
                n_epochs=80,
                reg=0.08,
                prior_count=15.0,
                random_state=random_seed,
            ),
        ),
        (
            "WMF (factors=32)",
            WMFRecommender(
                n_factors=32,
                n_iters=15,
                alpha=1.5,
                reg=50.0,
                time_decay=0.0,
                random_state=random_seed,
            ),
        ),
    ]

    evaluator = ExtendedModelEvaluator(
        metrics=[PrecisionAtK(), RecallAtK(), NDCGAtK(), MAPAtK(), HitRateAtK()],
        rating_metrics=[RMSE()],
    )

    results_list: list[dict[str, Any]] = []
    for label, model in custom_models:
        print(f"  -> Training & evaluating Scratch Model: {label}...")
        t0 = time.perf_counter()
        model.fit(train_ds)
        train_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        scores = evaluator.evaluate(
            model=model,
            train_dataset=train_ds,
            test_dataset=test_ds,
            k=k,
            rating_threshold=rating_threshold,
        )
        eval_time = time.perf_counter() - t1
        n_users = int(scores.pop("_num_eval_users", 1))
        infer_time = (
            evaluator.last_inference_time_s
            if evaluator.last_inference_time_s is not None
            else eval_time
        )
        latency_ms = (infer_time / max(1, n_users)) * 1000.0

        results_list.append(
            {
                "System": "Our OOP RecSys (Scratch)",
                "Model": label,
                f"Precision@{k}": scores.get(f"Precision@{k}", 0.0),
                f"Recall@{k}": scores.get(f"Recall@{k}", 0.0),
                f"NDCG@{k}": scores.get(f"NDCG@{k}", 0.0),
                f"MAP@{k}": scores.get(f"MAP@{k}", 0.0),
                f"HitRate@{k}": scores.get(f"HitRate@{k}", 0.0),
                "AUC": scores.get("AUC", 0.0),
                "RMSE": scores.get("RMSE", float("nan")),
                "Train Time (s)": train_time,
                "Latency (ms/user)": latency_ms,
            }
        )

    print("\n[2/3] Running Cornac 3.0 Benchmark on identical train/test split...")
    train_uir = [
        (inter.user_id, inter.item_id, float(inter.rating))
        for inter in train_ds.interactions
    ]
    test_uir = [
        (inter.user_id, inter.item_id, float(inter.rating))
        for inter in test_ds.interactions
    ]

    cornac_eval_method = BaseMethod.from_splits(
        train_data=train_uir,
        test_data=test_uir,
        fmt="UIR",
        rating_threshold=rating_threshold,
        exclude_unknowns=True,
        seed=random_seed,
        verbose=False,
    )

    cornac_models = [
        MostPop(),
        ItemKNN(k=20, mean_centered=True, verbose=False),
        SVD(
            k=20,
            max_iter=15,
            learning_rate=0.005,
            lambda_reg=0.02,
            seed=random_seed,
            verbose=False,
        ),
        CornacBPR(
            k=64,
            max_iter=40,
            learning_rate=0.03,
            lambda_reg=0.005,
            use_bias=False,
            seed=random_seed,
            verbose=False,
        ),
        CornacNMF(
            k=15,
            max_iter=80,
            use_bias=False,
            seed=random_seed,
            verbose=False,
        ),
    ]
    non_rating_cornac_names = {"MostPop", "BPR"}

    cornac_metrics = [
        Precision(k=k),
        Recall(k=k),
        NDCG(k=k),
        HitRatio(k=k),
        CornacAUC(),
        CornacRMSE(),
    ]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        exp = cornac.Experiment(
            eval_method=cornac_eval_method,
            models=cornac_models,
            metrics=cornac_metrics,
            verbose=False,
            save_dir=tmp_dir,
        )
        exp.run()

    if exp.result is not None:
        test_set = cornac_eval_method.test_set
        num_test_users = test_set.num_users if test_set is not None else 1

        for res in exp.result:
            model_name = res.model_name
            metric_dict = dict(res.metric_avg_results)

            train_time = float(metric_dict.get("Train (s)") or 0.0)
            test_time = float(metric_dict.get("Test (s)") or 0.0)
            cornac_latency = (test_time / max(1, num_test_users)) * 1000.0
            rmse_val = (
                float("nan")
                if model_name in non_rating_cornac_names
                else float(metric_dict.get("RMSE") or float("nan"))
            )

            results_list.append(
                {
                    "System": "Cornac (Benchmark)",
                    "Model": f"Cornac {model_name}",
                    f"Precision@{k}": float(metric_dict.get(f"Precision@{k}") or 0.0),
                    f"Recall@{k}": float(metric_dict.get(f"Recall@{k}") or 0.0),
                    f"NDCG@{k}": float(metric_dict.get(f"NDCG@{k}") or 0.0),
                    f"MAP@{k}": float("nan"),
                    f"HitRate@{k}": float(
                        metric_dict.get(f"HitRatio@{k}") or float("nan")
                    ),
                    "AUC": float(metric_dict.get("AUC") or 0.0),
                    "RMSE": rmse_val,
                    "Train Time (s)": train_time,
                    "Latency (ms/user)": cornac_latency,
                }
            )

    df = pd.DataFrame(results_list)
    csv_file = out_path / "benchmark_results.csv"
    df.to_csv(csv_file, index=False)

    print("\n[3/3] Generating Visual Comparison Plots & Tables...")
    table_str = tabulate(cast(Any, df), headers="keys", tablefmt="pipe", floatfmt=".4f")
    print("\n" + table_str + "\n")

    chart_file = out_path / "benchmark_comparison.png"
    _generate_chart(df, chart_file, k=k)

    print(
        f"\nArtifacts saved successfully:\n  - CSV Table : {csv_file}\n  - Visual Plot: {chart_file}"
    )
    return df


def _generate_chart(df: pd.DataFrame, save_path: Path, k: int = 10) -> None:
    """Vẽ biểu đồ cột chất lượng gợi ý và biểu đồ phân tán hiệu năng thời gian."""
    _fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    metrics_to_plot = [f"NDCG@{k}", f"Precision@{k}", f"Recall@{k}", "AUC"]
    x = np.arange(len(df))
    width = 0.2
    colors = ["#2b5c8f", "#e67e22", "#27ae60", "#9b59b6"]
    for idx, (metric, color) in enumerate(zip(metrics_to_plot, colors, strict=True)):
        offset = (idx - 1.5) * width
        axes[0].bar(
            x + offset, df[metric].fillna(0), width=width, label=metric, color=color, alpha=0.9
        )

    axes[0].set_title(
        f"Recommendation Quality Comparison (Top-K={k})", fontsize=13, fontweight="bold"
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["Model"], rotation=32, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Metric Score", fontsize=11)
    axes[0].legend(loc="upper left")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    systems = df["System"].unique()
    markers = {"Our OOP RecSys (Scratch)": "o", "Cornac (Benchmark)": "s"}
    colors_sys = {"Our OOP RecSys (Scratch)": "#1f77b4", "Cornac (Benchmark)": "#d62728"}

    for sys_name in systems:
        sub = df[df["System"] == sys_name]
        axes[1].scatter(
            sub["Train Time (s)"],
            sub["Latency (ms/user)"],
            label=sys_name,
            s=120,
            marker=markers.get(sys_name, "o"),
            color=colors_sys.get(sys_name, "#333"),
            edgecolors="black",
            alpha=0.85,
        )
        for _, row in sub.iterrows():
            label = (
                str(row["Model"])
                .replace("Popularity ", "Pop ")
                .replace("Matrix Factorization", "MF")
                .replace("Cornac ", "C_")
            )
            axes[1].annotate(
                label,
                (row["Train Time (s)"], row["Latency (ms/user)"]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=8,
            )

    axes[1].set_title(
        "Runtime Efficiency: Training Time vs Latency", fontsize=13, fontweight="bold"
    )
    axes[1].set_xlabel("Training Time (seconds)", fontsize=11)
    axes[1].set_ylabel("Evaluation / Inference Latency (ms/user)", fontsize=11)
    axes[1].set_xscale("symlog", linthresh=0.01)
    axes[1].set_yscale("symlog", linthresh=0.01)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


if __name__ == "__main__":
    run_benchmark()
