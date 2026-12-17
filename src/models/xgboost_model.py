"""XGBoost — gradient boosting; dengesiz sınıf için scale_pos_weight eğitimde ayarlanır."""
from xgboost import XGBClassifier

NAME = "XGBoost"
SUPERVISED = True
DEFAULT = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
               colsample_bytree=0.8, eval_metric="logloss", random_state=42, n_jobs=-1)
PARAM_GRID = {"clf__max_depth": [2, 3, 4], "clf__learning_rate": [0.05, 0.1]}


def build(**kw):
    return XGBClassifier(**{**DEFAULT, **kw})
