"""Ortak yardımcılar: fold-içi ön işleme + model, gruplu CV, skor alma, oyuncu düzeyine birleştirme."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer

from . import config

KEY = ["match_id", "steamid"]


def make_pipeline(model_module, **kw):
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", PowerTransformer(method="yeo-johnson", standardize=True)),
        ("clf", model_module.build(**kw)),
    ])


def cv_splits(y, groups, n_splits=None, seed=None):
    n = n_splits or config.N_FOLDS
    skf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=config.SEED if seed is None else seed)
    return list(skf.split(np.zeros(len(y)), y, groups))


def fit_predict_scores(model_module, X_tr, y_tr, X_te, **kw):
    """Pozitif sınıf skoru döndürür (yüksek = daha şüpheli)."""
    if model_module.SUPERVISED:
        if model_module.NAME == "XGBoost":
            kw.setdefault("scale_pos_weight", float((y_tr == 0).sum()) / max((y_tr == 1).sum(), 1))
        pipe = make_pipeline(model_module, **kw)
        pipe.fit(X_tr, y_tr)
        return pipe.predict_proba(X_te)[:, 1], pipe
    pipe = make_pipeline(model_module, **kw)
    pipe.fit(X_tr[y_tr == 0])
    return -pipe.score_samples(X_te), pipe


def _agg(s: pd.Series, how: str) -> float:
    v = s.to_numpy()
    if how == "mean":
        return v.mean()
    if how == "median":
        return np.median(v)
    if how == "p75":
        return np.percentile(v, 75)
    if how == "max":
        return v.max()
    if how == "top3_mean":
        return np.sort(v)[-3:].mean()
    raise ValueError(how)


def aggregate(meta: pd.DataFrame, scores, how="mean") -> pd.DataFrame:
    """Round skorlarını oyuncu-maç skoruna çevirir."""
    d = meta[KEY + ["label"]].copy()
    d["score"] = scores
    g = d.groupby(KEY)
    out = g["label"].first().to_frame()
    out["score"] = g["score"].agg(lambda s: _agg(s, how))
    out["n_rounds"] = g.size()
    return out.reset_index()


def metrics(y, s, thr=None) -> dict:
    out = {"roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s)}
    if thr is not None:
        p = (np.asarray(s) >= thr).astype(int)
        tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
        fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
        out.update(f1=f1_score(y, p, zero_division=0), precision=tp / max(tp + fp, 1),
                   recall=tp / max(tp + fn, 1), fpr=fp / max(fp + tn, 1), tp=tp, fp=fp, fn=fn, tn=tn)
    return out


def best_f1_threshold(y, s) -> float:
    cands = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    f1s = [f1_score(y, (s >= c).astype(int), zero_division=0) for c in cands]
    return float(cands[int(np.argmax(f1s))])


def player_eval(rows: pd.DataFrame, scores, how="mean"):
    """Held-out maçların TÜM oyuncularında üç görünüm:
    - çapraz (cross): hileci vs temiz-maç oyuncusu        (etiketler en temiz)
    - maç-içi (within): hileci vs aynı hileci maçlarındaki işaretlenmemiş oyuncu
                        (bağlam kısayoluna kapalı; etiket gürültüsü → alt sınır)
    - dengeli (balanced) = (çapraz AUC + maç-içi AUC) / 2  → seçim ölçütü
    """
    pl = aggregate(rows, scores, how)
    mh = rows.groupby(KEY)["match_has_cheater"].first().reset_index()
    pl = pl.merge(mh, on=KEY)
    ch = pl[pl.label == 1].score.to_numpy()
    cl = pl[pl.match_has_cheater == 0].score.to_numpy()
    ho = pl[(pl.match_has_cheater == 1) & (pl.label == 0)].score.to_numpy()

    def _auc(a, b):
        if len(a) == 0 or len(b) == 0:
            return np.nan
        return roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])
    out = {"cross_auc": _auc(ch, cl), "within_auc": _auc(ch, ho)}
    out["cross_pr_auc"] = (average_precision_score(np.r_[np.ones(len(ch)), np.zeros(len(cl))], np.r_[ch, cl])
                           if len(ch) and len(cl) else np.nan)
    out["balanced_auc"] = float(np.nanmean([out["cross_auc"], out["within_auc"]]))
    out["honest_match_type_auc"] = _auc(ho, cl)  # 0.5 ideal: model maç tipini öğrenmemiş
    return out, pl
