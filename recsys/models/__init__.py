"""Model Layer Package.

Cung cấp lớp cơ sở (`BaseRecommender`, `BaseLatentFactorRecommender`) và
6 mô hình gợi ý từ cơ sở đến nâng cao: `PopularityRecommender`,
`ItemKNNRecommender`, `MatrixFactorizationRecommender`, `BPRRecommender`,
`NMFRecommender` và `WMFRecommender`.
"""

from recsys.models.base import BaseRecommender
from recsys.models.bpr import BPRRecommender
from recsys.models.improved_mf import WMFRecommender
from recsys.models.item_knn import ItemKNNRecommender
from recsys.models.latent_factor import BaseLatentFactorRecommender
from recsys.models.matrix_factorization import MatrixFactorizationRecommender
from recsys.models.nmf import NMFRecommender
from recsys.models.popularity import PopularityRecommender

__all__ = [
    "BPRRecommender",
    "BaseLatentFactorRecommender",
    "BaseRecommender",
    "ItemKNNRecommender",
    "MatrixFactorizationRecommender",
    "NMFRecommender",
    "PopularityRecommender",
    "WMFRecommender",
]
