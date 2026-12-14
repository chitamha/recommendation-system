# DeepSick — OOP Recommendation System

Hệ thống gợi ý phim xây dựng từ đầu (from scratch) bằng Python theo kiến trúc hướng đối tượng 4 tầng trên tập dữ liệu **MovieLens-100K** (943 người dùng, 1,682 bộ phim, 100,000 lượt đánh giá).

## Giới thiệu nhanh

- **Kiến trúc 4 tầng độc lập:** `Data` → `Models` → `Evaluation` → `Service`.
- **Các mô hình cài đặt từ scratch:** `PopularityRecommender`, `ItemKNNRecommender`, `MatrixFactorizationRecommender` (Biased SGD), `BPRRecommender`, `NMFRecommender`, `WMFRecommender` (Implicit ALS).
- **Tính năng dịch vụ & đánh giá:** Hoán đổi mô hình lúc chạy (`switch_model`), dự phòng Cold-Start cho người dùng mới, đánh giá Top-K (`Precision@K`, `Recall@K`, `NDCG@K`, `MAP@K`, `MRR@K`, `HitRate@K`, `AUC`) cùng sai số dự đoán (`RMSE`, `MSE`, `MAE`) và benchmark độc lập với **Cornac**.

## Cấu trúc thư mục

```text
├── data/ml-100k/        # Bộ dữ liệu MovieLens-100K
├── recsys/
│   ├── data/            # Entities, MovieLensDataset, Loaders, Splitters, Checkpoint
│   ├── models/          # BaseRecommender, BaseLatentFactorRecommender & 6 mô hình gợi ý
│   ├── evaluation/      # Độ đo Top-K, AUC, RMSE/MSE/MAE & Evaluators
│   └── service/         # RecommendationService (Facade) & DTOs
├── scripts/             # Kịch bản chạy demo và tuning siêu tham số
├── benchmarks/          # Đối sánh hiệu năng với thư viện Cornac
├── docs/                # Tài liệu báo cáo kỹ thuật
└── tests/               # Bộ unit test & kiểm thử độ bền (pytest)
```

## Cài đặt

Yêu cầu **Python 3.10+**. Mở terminal tại thư mục gốc của dự án:

```powershell
# 1. Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# (Trên macOS / Linux: source .venv/bin/activate)

# 2. Cài đặt thư viện phụ thuộc
pip install -r requirements.txt
```

## Cách chạy

```powershell
# 1. Chạy kịch bản demo cơ bản (Giai đoạn 1)
python scripts/run_demo.py

# 2. Chạy kịch bản demo mở rộng 6 mô hình (Giai đoạn 2)
python scripts/run_extension_demo.py
python scripts/run_extension_demo.py --fast   # Chạy nhanh với số epoch rút gọn

# 3. Đối sánh kết quả với Cornac (xuất CSV và biểu đồ vào benchmarks/)
python benchmarks/cornac_benchmark.py

# 4. Chạy toàn bộ unit tests
python -m pytest tests/
```
