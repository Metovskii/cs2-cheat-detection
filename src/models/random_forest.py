"""Random Forest — torbalama + rastgele feature alt kümeleri; ölçeklemeye duyarsız."""
from sklearn.ensemble import RandomForestClassifier

NAME = "RandomForest"
SUPERVISED = True
DEFAULT = dict(n_estimators=300, max_depth=None, min_samples_leaf=2,
               class_weight="balanced", n_jobs=-1, random_state=42)
PARAM_GRID = {"clf__max_depth": [None, 6], "clf__min_samples_leaf": [1, 3]}


def build(**kw):
    return RandomForestClassifier(**{**DEFAULT, **kw})
