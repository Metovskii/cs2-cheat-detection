"""Model kaydı. Yeni algoritma eklemek: src/models/ altına bir dosya yaz, buraya ekle."""
from . import isolation_forest, knn, random_forest, xgboost_model

MODELS = [knn, random_forest, xgboost_model, isolation_forest]
