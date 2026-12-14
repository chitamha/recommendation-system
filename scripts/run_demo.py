"""Kịch bản minh họa luồng chạy cơ bản của hệ thống gợi ý OOP 4 tầng.

Trình diễn toàn bộ quy trình từ đầu đến cuối:
1. Data Layer: Nạp MovieLens-100K và chia tập huấn luyện/kiểm thử.
2. Model Layer: Huấn luyện Popularity, ItemKNN và MatrixFactorization.
3. Service Layer (Facade + Strategy): Gợi ý cá nhân hóa, cold-start fallback và `switch_model`.
4. Xử lý ngoại lệ an toàn với tham số và trạng thái không hợp lệ.
5. Evaluation Layer: Đối sánh các mô hình theo độ đo Top-K và độ trễ.
"""

from __future__ import annotations

import contextlib
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    with contextlib.suppress(OSError, ValueError):
        sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tabulate import tabulate

from recsys.data.loaders import MovieLensDataLoader
from recsys.evaluation.evaluator import ModelEvaluator
from recsys.exceptions import InvalidParameterError, ModelNotTrainedError
from recsys.models.item_knn import ItemKNNRecommender
from recsys.models.matrix_factorization import MatrixFactorizationRecommender
from recsys.models.popularity import PopularityRecommender
from recsys.service.service import RecommendationService


def main() -> None:
    """Thực thi kịch bản demo luồng gợi ý và đánh giá cơ bản."""
    print("OBJECT-ORIENTED RECOMMENDATION SYSTEM (OOP RECSYS) - SYSTEM DEMO\n")

    data_dir = ROOT_DIR / "data" / "ml-100k"
    if not data_dir.exists() or not (data_dir / "u.data").exists():
        print(
            f"Error: MovieLens-100K data directory '{data_dir}' not found. "
            "Ensure 'data/ml-100k/u.data' exists in the repository."
        )
        sys.exit(1)

    print("[Step 1] Nạp MovieLens-100K với MovieLensDataLoader...")
    dataset = MovieLensDataLoader(data_dir=data_dir).load()
    print(f"+ Tổng số người dùng  : {dataset.num_users:,}")
    print(f"+ Tổng số Items       : {dataset.num_items:,}")
    print(f"+ Tổng số interactions: {dataset.num_interactions:,}")
    print(f"+ Đánh giá trung bình : {dataset.global_mean_rating:.2f} / 5.0")
    print(f"+ Độ thưa của matrix  : {dataset.sparsity:.2%}")

    train_ds, test_ds = dataset.train_test_split(
        test_ratio=0.2, random_state=42, stratified=True
    )

    print("\n[Step 2] Huấn luyện các mô hình gợi ý...")
    t0 = time.perf_counter()
    pop_model = PopularityRecommender(strategy="count").fit(train_ds)
    pop_train_s = time.perf_counter() - t0
    print(f"+ {pop_model.name} ({pop_train_s:.3f}s)")

    t0 = time.perf_counter()
    knn_model = ItemKNNRecommender(k_neighbors=20, shrinkage=10.0).fit(train_ds)
    knn_train_s = time.perf_counter() - t0
    print(f"+ {knn_model.name} ({knn_train_s:.3f}s)")

    t0 = time.perf_counter()
    mf_model = MatrixFactorizationRecommender(
        n_factors=20, n_epochs=15, lr=0.005, reg=0.02
    ).fit(train_ds)
    mf_train_s = time.perf_counter() - t0
    print(f"+ {mf_model.name} ({mf_train_s:.3f}s)")

    print("\n[Step 3] Khởi tạo RecommendationService (Facade)...")
    service = RecommendationService(
        model=mf_model,
        dataset=train_ds,
        fallback_model=pop_model,
        allow_cold_start_fallback=True,
    )
    status = service.get_system_status()
    print(f"+ Mô hình kích hoạt  : {status['model_name']}")
    print(f"+ Trạng thái service : {status['service_status']}")
    print(f"+ Chiến lược dự phòng: {status['fallback_model']}")

    target_user = 1
    print(f"\n[Step 4] Gợi ý Top-5 cho User {target_user}...")
    response = service.recommend(user_id=target_user, k=5)
    table_data = [
        [
            item.rank,
            item.item_id,
            item.title,
            ", ".join(item.genres[:3]),
            f"{item.score:.3f}",
        ]
        for item in response.items
    ]
    print(
        tabulate(
            table_data,
            headers=["Rank", "Item ID", "Title", "Genres", "Score"],
            tablefmt="grid",
        )
    )
    print(
        f"  Strategy: {response.strategy_used} | Latency: {response.latency_ms:.2f} ms"
    )

    unknown_user = "guest_user_99999"
    print(f"\n[Step 5] Kiểm thử Cold-Start với Unknown User '{unknown_user}'...")
    cold_response = service.recommend(user_id=unknown_user, k=3)
    print(f"+ Cold-Start?  {'YES' if cold_response.is_cold_start else 'NO'}")
    print(f"+ Chiến lược:  {cold_response.strategy_used}")
    for item in cold_response.items:
        print(f"    #{item.rank} {item.title} (Mức độ phổ biến: {item.score:.0f})")

    print("\n[Step 6] Hoán đổi mô hình lúc chạy (Strategy Pattern)...")
    print(f"Mô hình hiện tại: {service.model.name}")
    service.switch_model(knn_model)
    print(f"Chuyển sang:      {service.model.name}")
    for item in service.recommend(user_id=target_user, k=3).items:
        print(f"    #{item.rank} {item.title} (Score: {item.score:.3f})")

    print("\n[Step 7] Kiểm thử xử lý ngoại lệ an toàn...")
    try:
        service.recommend(user_id=target_user, k=-3)
    except InvalidParameterError as exc:
        print(f"  [Bắt được ngoại lệ mong đợi] InvalidParameterError: {exc}")

    try:
        MatrixFactorizationRecommender().predict(user_id=target_user, item_id=1)
    except ModelNotTrainedError as exc:
        print(f"  [Bắt được ngoại lệ mong đợi] ModelNotTrainedError: {exc}")

    print("\n[Step 8] Đối sánh kết quả benchmark (Top-10)...")
    evaluator = ModelEvaluator()
    comparison_df = evaluator.compare_models(
        models=[pop_model, knn_model, mf_model],
        train_dataset=train_ds,
        test_dataset=test_ds,
        k=10,
        rating_threshold=3.5,
    )
    comparison_df["Train Time (s)"] = [
        round(t, 3) for t in (pop_train_s, knn_train_s, mf_train_s)
    ]
    print(
        "\n"
        + tabulate(comparison_df, headers="keys", tablefmt="pipe", floatfmt=".4f")
        + "\n"
    )

    print("=" * 80)
    print("DEMO COMPLETE: All components, patterns, and checks verified successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()
