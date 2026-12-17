"""KNN — mesafe tabanlı; ölçeklemeye çok duyarlı (normalizasyon şart)."""
from sklearn.neighbors import KNeighborsClassifier

NAME = "KNN"
SUPERVISED = True
DEFAULT = dict(n_neighbors=7, weights="distance", metric="minkowski", p=2)
# Küçük ızgara: iç CV'de denenecek (ağır tuning yok)
PARAM_GRID = {"clf__n_neighbors": [3, 5, 7, 11, 15], "clf__weights": ["uniform", "distance"]}


def build(**kw):
    return KNeighborsClassifier(**{**DEFAULT, **kw})
