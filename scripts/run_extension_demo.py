"""Kịch bản demo & benchmark mở rộng cho toàn bộ 6 mô hình gợi ý.

Quy trình thực thi:
1. Nạp MovieLens-100K (hoặc DummyDataLoader với `--fast`) và chia Train/Test phân tầng.
2. Benchmark đồng nhất 6 mô hình (`Popularity`, `ItemKNN`, `MatrixFactorization`, `BPR`,
   `NMF`, `WMF`) bằng `ExtendedModelEvaluator.compare_models()`.
3. Diễn giải các chủ đề phim ẩn tiêu biểu của `NMFRecommender` qua `top_items_per_factor()`.
4. Minh họa `RecommendationService.switch_model()` và dự phòng cold-start user.

Cách chạy:
    python scripts/run_extension_demo.py
    python scripts/run_extension_demo.py --fast
"""

from __future__ import annotations

import argparse
import contextlib
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    with contextlib.suppress(OSError, ValueError):
        sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from tabulate import tabulate
except ImportError:  # pragma: no cover - fallback khi chưa cài tabulate
    tabulate = None  # type: ignore[assignment]

from recsys.data.dataset import MovieLensDataset
from recsys.data.loaders import DummyDataLoader, MovieLensDataLoader
from recsys.evaluation.extended_evaluator import ExtendedModelEvaluator
from recsys.models.base import BaseRecommender
from recsys.models.bpr import BPRRecommender
from recsys.models.improved_mf import WMFRecommender
from recsys.models.item_knn import ItemKNNRecommender
from recsys.models.matrix_factorization import MatrixFactorizationRecommender
from recsys.models.nmf import NMFRecommender
from recsys.models.popularity import PopularityRecommender
from recsys.service.service import RecommendationService

# =============================================================================
# Tiện ích định dạng bảng & khởi tạo mô hình benchmark
# =============================================================================


def _render_table(
    rows: list[list[Any]], headers: list[str], tablefmt: str = "pipe"
) -> str:
    """Hiển thị bảng bằng `tabulate` (hoặc fallback sang `DataFrame.to_string`)."""
    if tabulate is not None:
        return tabulate(rows, headers=headers, tablefmt=tablefmt, disable_numparse=True)
    return pd.DataFrame(rows, columns=headers).to_string(index=False)


def _format_metric_cell(value: Any, decimals: int = 4) -> str:
    """Định dạng ô số thực cho bảng benchmark; hiển thị `'N/A'` khi gặp `NaN`."""
    if isinstance(value, (float, np.floating)):
        if math.isnan(float(value)):
            return "N/A"
        return f"{float(value):.{decimals}f}"
    return str(value)


def build_benchmark_models(seed: int = 42) -> list[BaseRecommender]:
    """Khởi tạo danh sách 6 mô hình gợi ý chưa huấn luyện để đo thời gian train chuẩn."""
    return [
        PopularityRecommender(strategy="count"),
        ItemKNNRecommender(k_neighbors=20, shrinkage=10.0),
        MatrixFactorizationRecommender(
            n_factors=20,
            n_epochs=15,
            lr=0.005,
            reg=0.02,
            random_state=seed,
        ),
        BPRRecommender(
            n_factors=64,
            n_epochs=40,
            lr=0.03,
            reg=0.005,
            batch_size=256,
            random_state=seed,
        ),
        NMFRecommender(
            n_factors=15,
            n_epochs=80,
            reg=0.08,
            prior_count=15.0,
            random_state=seed,
        ),
        WMFRecommender(random_state=seed),
    ]


# =============================================================================
# Diễn giải chủ đề phim ẩn NMF
# =============================================================================


def select_diverse_nmf_topics(
    nmf_model: NMFRecommender,
    dataset: MovieLensDataset,
    n_topics: int = 3,
    top_n: int = 5,
    min_interactions: int = 20,
) -> list[dict[str, Any]]:
    """Chọn ra `n_topics` nhân tố ẩn NMF có chủ đề thể loại rõ nét và ít trùng lặp nhất."""
    candidates: list[dict[str, Any]] = []
    effective_min_inter = min_interactions
    item_counts = nmf_model.item_counts

    # Hạ ngưỡng lọc khi chạy trên tập dữ liệu giả lập nhỏ (--fast).
    if (
        item_counts is not None
        and item_counts.size > 0
        and int(np.max(item_counts)) < effective_min_inter
    ):
        effective_min_inter = 1

    for f_idx in range(nmf_model.n_factors):
        top_items = nmf_model.top_items_per_factor(
            factor_idx=f_idx,
            top_n=top_n,
            min_interactions=effective_min_inter,
        )
        if not top_items:
            continue

        genre_counter: Counter[str] = Counter()
        enriched_movies: list[dict[str, Any]] = []
        for item_id, title, weight in top_items:
            item_entity = dataset.get_item(item_id)
            genres = list(item_entity.genres) if item_entity.genres else ["Unknown"]
            for genre in genres:
                if genre.lower() != "unknown":
                    genre_counter[genre] += 1

            item_idx = dataset.get_item_idx(item_id)
            count = (
                int(item_counts[item_idx])
                if item_counts is not None
                else len(dataset.get_item_ratings(item_idx))
            )
            enriched_movies.append(
                {
                    "item_id": item_id,
                    "title": title,
                    "genres": genres,
                    "weight": weight,
                    "ratings_count": count,
                }
            )

        top_genres = [g for g, _ in genre_counter.most_common(2)]
        dominant_genre = top_genres[0] if top_genres else "General"
        coherence_score = (
            genre_counter[dominant_genre] / float(len(top_items))
            if dominant_genre != "General"
            else 0.0
        )
        top1_matches = int(dominant_genre in enriched_movies[0]["genres"])
        mean_weight = float(np.mean([m["weight"] for m in enriched_movies]))

        candidates.append(
            {
                "factor_idx": f_idx,
                "dominant_genre": dominant_genre,
                "top_genres": top_genres or ["General"],
                "coherence": coherence_score,
                "top1_matches": top1_matches,
                "mean_weight": mean_weight,
                "movies": enriched_movies,
            }
        )

    candidates.sort(
        key=lambda c: (c["coherence"], c["top1_matches"], c["mean_weight"]),
        reverse=True,
    )

    selected: list[dict[str, Any]] = []
    used_dominant_genres: set[str] = set()
    used_movie_sets: list[set[Any]] = []

    # Ưu tiên chọn các nhân tố có thể loại chính khác nhau và ít trùng phim.
    for cand in candidates:
        if len(selected) >= n_topics:
            break
        movie_ids = {m["item_id"] for m in cand["movies"]}
        if cand["dominant_genre"] in used_dominant_genres:
            continue
        if any(len(movie_ids & prev) > 1 for prev in used_movie_sets):
            continue
        selected.append(cand)
        used_dominant_genres.add(cand["dominant_genre"])
        used_movie_sets.append(movie_ids)

    selected_ids = {c["factor_idx"] for c in selected}
    for cand in candidates:
        if len(selected) >= n_topics:
            break
        if cand["factor_idx"] not in selected_ids:
            selected.append(cand)
            selected_ids.add(cand["factor_idx"])

    return selected


# =============================================================================
# Các bước thực thi chính
# =============================================================================


def _load_and_split_dataset(
    args: argparse.Namespace,
) -> tuple[MovieLensDataset, MovieLensDataset]:
    if args.fast:
        print("\n[Step 1] Đang nạp dữ liệu giả lập (--fast DummyDataLoader)...")
        dataset = DummyDataLoader(
            num_users=60,
            num_items=80,
            num_interactions=1200,
            seed=args.seed,
        ).load()
    else:
        if not args.data_dir.exists() or not (args.data_dir / "u.data").exists():
            print(f"[ERROR] Không tìm thấy dữ liệu MovieLens-100K tại: {args.data_dir}")
            sys.exit(1)
        print(f"\n[Step 1] Đang nạp MovieLens-100K từ '{args.data_dir}'...")
        dataset = MovieLensDataLoader(data_dir=args.data_dir).load()

    train_ds, test_ds = dataset.train_test_split(
        test_ratio=0.2,
        random_state=args.seed,
        stratified=True,
    )

    train_csr = train_ds.to_csr_matrix()
    cold_items_count = int(
        np.sum(np.bincount(train_csr.indices, minlength=train_ds.num_items) == 0)
    )
    print(
        f"  + Tổng tập dữ liệu   : {dataset.num_users:,} users | "
        f"{dataset.num_items:,} items | {dataset.num_interactions:,} interactions"
    )
    print(
        f"  + Train / Test split : {train_ds.num_interactions:,} train / "
        f"{test_ds.num_interactions:,} test (seed={args.seed}, stratified=True)"
    )
    print(
        f"  + Global Mean Rating : {train_ds.global_mean_rating:.4f} | "
        f"Cold items trong train: {cold_items_count}"
    )
    return train_ds, test_ds


def _print_benchmark_results(
    models: list[BaseRecommender],
    train_ds: MovieLensDataset,
    test_ds: MovieLensDataset,
    k: int,
    rating_threshold: float,
) -> tuple[pd.DataFrame, NMFRecommender]:
    print(
        f"\n[Step 2] Chạy Benchmark thống nhất ({len(models)} mô hình, "
        f"K={k}, threshold={rating_threshold})..."
    )

    evaluator = ExtendedModelEvaluator()
    comparison_df = evaluator.compare_models(
        models=models,
        train_dataset=train_ds,
        test_dataset=test_ds,
        k=k,
        rating_threshold=rating_threshold,
    )

    desired_columns = [
        "Model",
        f"Precision@{k}",
        f"Recall@{k}",
        f"NDCG@{k}",
        f"MAP@{k}",
        f"HitRate@{k}",
        "AUC",
        "RMSE",
        "MAE",
        "Train Time (s)",
        "Inference Latency (ms/user)",
    ]
    display_cols = [c for c in desired_columns if c in comparison_df.columns]
    table_rows = [
        [
            row["Model"]
            if col == "Model"
            else _format_metric_cell(
                row[col],
                decimals=2 if "Latency" in col else (3 if "Time" in col else 4),
            )
            for col in display_cols
        ]
        for _, row in comparison_df.iterrows()
    ]
    print("\n" + _render_table(table_rows, headers=display_cols, tablefmt="pipe"))

    nmf_model = next(m for m in models if isinstance(m, NMFRecommender))
    nmf_row = comparison_df[comparison_df["Model"] == nmf_model.name].iloc[0]
    pop_row = comparison_df[comparison_df["Model"].str.startswith("Popularity")].iloc[0]
    mf_row = comparison_df[
        comparison_df["Model"].str.startswith("MatrixFactorization")
    ].iloc[0]

    print("\n[Tổng hợp nhanh kết quả mô hình]")
    p_nonneg = nmf_model.user_factors is not None and bool(
        np.all(nmf_model.user_factors >= 0.0)
    )
    q_nonneg = nmf_model.item_factors is not None and bool(
        np.all(nmf_model.item_factors >= 0.0)
    )
    loss_hist = nmf_model.loss_history
    loss_decreasing = len(loss_hist) >= 2 and loss_hist[-1] < loss_hist[0]
    print(
        f"  + NMF ràng buộc không âm : P >= 0 ({p_nonneg}), Q >= 0 ({q_nonneg}) | "
        f"Loss: {loss_hist[0]:.4f} -> {loss_hist[-1]:.4f} (giảm dần: {loss_decreasing})"
    )
    nmf_train_s = float(nmf_row["Train Time (s)"])
    mf_train_s = float(mf_row["Train Time (s)"])
    speedup = mf_train_s / max(1e-6, nmf_train_s)
    print(
        f"  + NMF tốc độ & RMSE      : Train Time = {nmf_train_s:.3f}s (nhanh hơn {speedup:.1f}x MF SGD) | "
        f"RMSE = {nmf_row['RMSE']:.4f} vs MF = {mf_row['RMSE']:.4f} | "
        f"AUC = {nmf_row['AUC']:.4f} vs MF = {mf_row['AUC']:.4f}"
    )

    pop_ndcg = float(pop_row[f"NDCG@{k}"])
    for model in models:
        if isinstance(model, (BPRRecommender, WMFRecommender)):
            row_m = comparison_df[comparison_df["Model"] == model.name].iloc[0]
            m_ndcg = float(row_m[f"NDCG@{k}"])
            status = "PASS" if m_ndcg > pop_ndcg else "CHƯA VƯỢT"
            print(
                f"  + {model.name:28s}: NDCG@{k} = {m_ndcg:.4f} vs Popularity = {pop_ndcg:.4f} "
                f"[{status}] | Train Time = {row_m['Train Time (s)']:.3f}s"
            )

    return comparison_df, nmf_model


def _print_nmf_topics(
    nmf_model: NMFRecommender,
    train_ds: MovieLensDataset,
    n_topics: int,
    top_n: int,
    min_interactions: int,
) -> None:
    print(
        f"\n[Step 3] Diễn giải {n_topics} chủ đề phim ẩn tiêu biểu từ NMF "
        f"(top_items_per_factor, min_interactions={min_interactions}):"
    )
    topics = select_diverse_nmf_topics(
        nmf_model=nmf_model,
        dataset=train_ds,
        n_topics=n_topics,
        top_n=top_n,
        min_interactions=min_interactions,
    )
    for topic_num, topic in enumerate(topics, start=1):
        genre_label = " / ".join(topic["top_genres"])
        print(
            f"\n  Chủ đề #{topic_num} — Factor {topic['factor_idx']:02d} (Thể loại nổi bật: {genre_label}):"
        )
        topic_rows = [
            [
                rank,
                movie["item_id"],
                movie["title"],
                ", ".join(movie["genres"][:3]),
                movie["ratings_count"],
                f"{movie['weight']:.4f}",
            ]
            for rank, movie in enumerate(topic["movies"], start=1)
        ]
        print(
            _render_table(
                topic_rows,
                headers=[
                    "Rank",
                    "Item ID",
                    "Title",
                    "Genres",
                    "Train Ratings",
                    "Factor Weight Q[i,f]",
                ],
                tablefmt="grid",
            )
        )


def _run_service_demo(
    models: list[BaseRecommender],
    nmf_model: NMFRecommender,
    train_ds: MovieLensDataset,
    user_id: int,
) -> None:
    print(
        "\n[Step 4] Demo tích hợp RecommendationService & Strategy Pattern (switch_model)..."
    )
    pop_model = next(m for m in models if isinstance(m, PopularityRecommender))
    target_user = user_id if train_ds.has_user(user_id) else train_ds.user_ids[0]

    service = RecommendationService(
        model=pop_model,
        dataset=train_ds,
        fallback_model=pop_model,
        allow_cold_start_fallback=True,
    )
    print(f"  + Khởi tạo Service với mô hình ban đầu: {service.model.name}")

    ranking_and_nmf_models = [
        m
        for m in models
        if isinstance(m, (BPRRecommender, NMFRecommender, WMFRecommender))
    ]
    for new_model in ranking_and_nmf_models:
        service.switch_model(new_model, fit_if_needed=False)
        resp = service.recommend(user_id=target_user, k=3)
        top_titles = ", ".join(f"{it.title} ({it.score:.2f})" for it in resp.items)
        print(
            f"  + switch_model -> {service.model.name:30s} | Top-3 cho User {target_user}: {top_titles}"
        )

    fresh_nmf = NMFRecommender(n_factors=10, n_epochs=20, reg=0.08, random_state=42)
    service.switch_model(fresh_nmf, fit_if_needed=True)
    print(
        f"  + Lazy auto-fit khi switch_model(unfitted {fresh_nmf.name}): "
        f"is_fitted={fresh_nmf.is_fitted}"
    )

    service.switch_model(nmf_model, fit_if_needed=False)
    sample_item_id = train_ds.item_ids[0]
    pred_resp = service.predict_rating(user_id=target_user, item_id=sample_item_id)
    print(
        f"  + NMF predict_rating(user={target_user}, item={sample_item_id} '{pred_resp.item_title}'): "
        f"{pred_resp.predicted_rating:.3f}"
    )

    cold_resp = service.recommend(user_id="guest_demo_99999", k=3)
    print(
        f"  + Cold-start user fallback ('guest_demo_99999'): "
        f"is_cold_start={cold_resp.is_cold_start} | strategy='{cold_resp.strategy_used}' | "
        f"items={[it.title for it in cold_resp.items]}"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Phân tích tham số dòng lệnh."""
    parser = argparse.ArgumentParser(
        description="Demo & Benchmark mở rộng (6 mô hình + diễn giải chủ đề phim NMF)."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT_DIR / "data" / "ml-100k",
        help="Đường dẫn thư mục MovieLens-100K (mặc định: data/ml-100k).",
    )
    parser.add_argument(
        "--k", type=int, default=10, help="Ngưỡng cắt xếp hạng Top-K (mặc định: 10)."
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Seed chia tập train/test (mặc định: 42)."
    )
    parser.add_argument(
        "--rating-threshold",
        type=float,
        default=3.5,
        help="Ngưỡng điểm xác định mục tích cực (mặc định: 3.5).",
    )
    parser.add_argument(
        "--user-id",
        type=int,
        default=1,
        help="User ID mẫu cho demo Service (mặc định: 1).",
    )
    parser.add_argument(
        "--n-topics",
        type=int,
        default=3,
        help="Số chủ đề phim NMF cần hiển thị (mặc định: 3).",
    )
    parser.add_argument(
        "--top-topic-items",
        type=int,
        default=5,
        help="Số phim tiêu biểu cho mỗi chủ đề NMF (mặc định: 5).",
    )
    parser.add_argument(
        "--min-topic-interactions",
        type=int,
        default=20,
        help="Số lượt đánh giá tối thiểu khi trích xuất phim tiêu biểu theo chủ đề NMF (mặc định: 20).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Dùng DummyDataLoader nhỏ thay vì MovieLens-100K để kiểm tra nhanh.",
    )
    args = parser.parse_args(argv)
    if args.k <= 0:
        parser.error("--k phải là số nguyên dương (> 0).")
    if args.n_topics <= 0:
        parser.error("--n-topics phải là số nguyên dương (> 0).")
    if args.top_topic_items <= 0:
        parser.error("--top-topic-items phải là số nguyên dương (> 0).")
    if args.min_topic_interactions < 0:
        parser.error("--min-topic-interactions phải là số nguyên không âm (>= 0).")
    return args


def main(argv: list[str] | None = None) -> pd.DataFrame:
    """Chạy toàn bộ pipeline Demo & Benchmark mở rộng."""
    args = parse_args(argv)

    print("=" * 92)
    print("DEEPSICK OOP RECOMMENDATION SYSTEM — EXTENSION DEMO & BENCHMARK")
    print("Kiến trúc 4 tầng Clean OOP: 6 mô hình gợi ý & bộ đánh giá đa chiều")
    print("=" * 92)

    train_ds, test_ds = _load_and_split_dataset(args)
    models = build_benchmark_models(seed=args.seed)
    comparison_df, nmf_model = _print_benchmark_results(
        models=models,
        train_ds=train_ds,
        test_ds=test_ds,
        k=args.k,
        rating_threshold=args.rating_threshold,
    )
    _print_nmf_topics(
        nmf_model=nmf_model,
        train_ds=train_ds,
        n_topics=args.n_topics,
        top_n=args.top_topic_items,
        min_interactions=args.min_topic_interactions,
    )
    _run_service_demo(
        models=models,
        nmf_model=nmf_model,
        train_ds=train_ds,
        user_id=args.user_id,
    )

    print("\n" + "=" * 92)
    print("EXTENSION DEMO COMPLETE!")
    print("=" * 92)
    return comparison_df


if __name__ == "__main__":
    main()
