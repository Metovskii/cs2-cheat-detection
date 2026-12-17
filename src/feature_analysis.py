"""ADIM 5 — Feature analizi ve kaç feature kullanılacağına VERİYLE karar verme (yalnız dev).

1) Tek değişkenli: her feature için round düzeyinde AUC (etki büyüklüğü), Mann-Whitney (BH),
   mutual information. Not: ~10 bin satırda neredeyse her fark "anlamlı" çıkar; asıl ölçü AUC.
2) Gereksizlik: Spearman |rho| > 0.85 çiftlerinden zayıf olan elenir.
3) Sıralama: AUC + MI + RF önem sıralarının ortalaması (fold içinde, sadece train).
4) k seçimi: 3x5 tekrarlı gruplu CV; ölçüt oyuncu düzeyinde DENGELİ AUC
   ((çapraz + maç-içi)/2, round skorlarının ortalaması ile). En iyiye 1 standart hata içinde
   kalan EN KÜÇÜK k seçilir (1-SE kuralı).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config
from .logger import record, remember
from .models.registry import MODELS
from .pipeline_utils import cv_splits, fit_predict_scores, player_eval
from .preprocess import load
from .round_features import describe

REDUNDANCY_RHO = 0.85


def _bh(p):
    p = np.asarray(p, float); n = len(p); order = np.argsort(p)
    q = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[order] = np.minimum(q, 1)
    return out


def univariate(X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    Xi = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X), columns=X.columns)
    rows = []
    for c in X.columns:
        auc = roc_auc_score(y, Xi[c])
        a, b = X.loc[y == 1, c].dropna(), X.loc[y == 0, c].dropna()
        p = mannwhitneyu(a, b).pvalue if len(a) and len(b) else 1.0
        rows.append({"feature": c, "auc": auc, "auc_strength": abs(auc - 0.5),
                     "direction": "hilecide yüksek" if auc > 0.5 else "hilecide düşük",
                     "median_cheater": a.median(), "median_clean": b.median(), "p_value": p,
                     "missing_rate": X[c].isna().mean()})
    df = pd.DataFrame(rows)
    df["p_adj_BH"] = _bh(df["p_value"])
    sub = np.random.RandomState(config.SEED).choice(len(Xi), min(len(Xi), 8000), replace=False)
    df["mutual_info"] = mutual_info_classif(Xi.iloc[sub], y[sub], random_state=config.SEED)
    return df


def rank_features(X: pd.DataFrame, y: np.ndarray) -> list[str]:
    """Fold içinde kullanılan sıralama + gereksizlik eleme."""
    Xi = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X), columns=X.columns)
    auc = Xi.apply(lambda c: abs(roc_auc_score(y, c) - 0.5))
    sub = np.random.RandomState(config.SEED).choice(len(Xi), min(len(Xi), 8000), replace=False)
    mi = pd.Series(mutual_info_classif(Xi.iloc[sub], y[sub], random_state=config.SEED), index=X.columns)
    rf = RandomForestClassifier(n_estimators=150, min_samples_leaf=5, class_weight="balanced",
                                random_state=config.SEED, n_jobs=-1).fit(Xi, y)
    imp = pd.Series(rf.feature_importances_, index=X.columns)
    score = (auc.rank(ascending=False) + mi.rank(ascending=False) + imp.rank(ascending=False)) / 3
    corr = Xi.corr(method="spearman").abs()
    chosen = []
    for f in score.sort_values().index:
        if all(corr.loc[f, g] <= REDUNDANCY_RHO for g in chosen):
            chosen.append(f)
    return chosen


def run(lg):
    info = json.loads((config.PROCESSED_DIR / "preprocess_info.json").read_text(encoding="utf-8"))
    full = load()
    full = full[full.split == "dev"].reset_index(drop=True)
    df = full[full.train_ok].reset_index(drop=True)          # tek değişkenli analiz: eğitim satırları
    feats = info["kept_features"]
    X, y = df[feats], df["label"].to_numpy()

    uni = univariate(X, y).sort_values("auc_strength", ascending=False)
    uni["aciklama"] = uni["feature"].map(describe)
    uni.to_csv(config.METRICS_DIR / "feature_univariate.csv", index=False)
    lg.info(f"Tek değişkenli (round düzeyi, dev): {int((uni.p_adj_BH < 0.05).sum())}/{len(feats)} BH p<0.05; "
            f"|AUC-0.5|>0.1 olan: {int((uni.auc_strength > 0.1).sum())}")
    lg.info("\n" + uni[["feature", "auc", "direction", "p_adj_BH", "mutual_info", "missing_rate"]].round(4).to_string(index=False))

    corr = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X), columns=feats).corr("spearman")
    pairs = [(a, b, round(float(corr.loc[a, b]), 3)) for i, a in enumerate(feats) for b in feats[i + 1:]
             if abs(corr.loc[a, b]) > REDUNDANCY_RHO]
    lg.info(f"|rho|>{REDUNDANCY_RHO} gereksiz çiftler: {pairs}")
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(feats)), feats, rotation=90, fontsize=7)
    ax.set_yticks(range(len(feats)), feats, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman rho"); ax.set_title("Feature korelasyon matrisi (dev)")
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "feature_correlation.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 10))
    u = uni.sort_values("auc")
    ax.barh(u["feature"], u["auc"] - 0.5, color=np.where(u["auc_strength"] > 0.1, "#2a6fdb", "#b8b8b8"))
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("AUC − 0.5  (sağ: hilecide yüksek; mavi: |AUC−0.5|>0.1)")
    ax.set_title("Tek değişkenli ayırt edicilik (round düzeyi)"); ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "feature_univariate_auc.png", dpi=130); plt.close(fig)

    strat = full.groupby("match_id")["match_has_cheater"].transform("first").to_numpy()
    g_all, y_all, tok = full["match_id"].to_numpy(), full["label"].to_numpy(), full["train_ok"].to_numpy()
    splits = [sp for r in range(config.N_REPEATS) for sp in cv_splits(strat, g_all, seed=config.SEED + r)]
    splits = [(tr[tok[tr]], te) for tr, te in splits]
    lg.info(f"k seçimi: {config.N_REPEATS}x{config.N_FOLDS} = {len(splits)} gruplu fold")
    fold_rankings = [rank_features(full.iloc[tr][feats], y_all[tr]) for tr, _ in splits]
    max_k = min(len(r) for r in fold_rankings)
    grid = sorted({k for k in config.FEATURE_K_GRID if k < max_k} | {max_k})
    lg.info(f"Gereksizlik sonrası aday sayısı: {sorted({len(r) for r in fold_rankings})} → k: {grid}")
    res = []
    for k in grid:
        for m in MODELS:
            for fi, (tr, te) in enumerate(splits):
                cols = fold_rankings[fi][:k]
                s, _ = fit_predict_scores(m, full.iloc[tr][cols].to_numpy(), y_all[tr], full.iloc[te][cols].to_numpy())
                mt, _ = player_eval(full.iloc[te], s, "mean")
                res.append({"k": k, "model": m.NAME, "fold": fi, **mt})
        lg.info(f"k={k:>2} dengeli AUC: " + ", ".join(
            f"{m.NAME}={np.mean([r['balanced_auc'] for r in res if r['k'] == k and r['model'] == m.NAME]):.3f}"
            for m in MODELS))
    res = pd.DataFrame(res)
    res.to_csv(config.METRICS_DIR / "feature_k_curve.csv", index=False)

    sup = res[res["model"].isin([m.NAME for m in MODELS if m.SUPERVISED])]
    agg = sup.groupby(["k", "fold"])["balanced_auc"].mean().groupby("k").agg(["mean", "std", "count"])
    agg["se"] = agg["std"] / np.sqrt(agg["count"])
    best_k = int(agg["mean"].idxmax())
    thr = agg.loc[best_k, "mean"] - agg.loc[best_k, "se"]
    chosen_k = int(agg[agg["mean"] >= thr].index.min())
    lg.info(f"k eğrisi (denetimli 3 model ort. dengeli AUC):\n{agg.round(4).to_string()}")
    lg.info(f"En iyi k={best_k} ({agg.loc[best_k, 'mean']:.3f}); 1-SE eşiği={thr:.3f} → SEÇİLEN k={chosen_k}")

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, g in res.groupby("model"):
        mm = g.groupby("k")["balanced_auc"].mean()
        ax.plot(mm.index, mm.values, marker="o", label=name)
    ax.errorbar(agg.index, agg["mean"], yerr=agg["se"], color="k", lw=2, capsize=3, label="Denetimli ort. ± SE")
    ax.axhline(thr, color="gray", ls="--", lw=1, label="1-SE eşiği")
    ax.axvline(chosen_k, color="red", ls=":", label=f"seçilen k={chosen_k}")
    ax.set_xlabel("Feature sayısı (k)")
    ax.set_ylabel(f"Dengeli AUC ({config.N_REPEATS}x{config.N_FOLDS} gruplu CV)")
    ax.set_title("Kaç feature yeterli?"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "feature_k_curve.png", dpi=130); plt.close(fig)

    final_rank = rank_features(X, y)
    selected = final_rank[:chosen_k]
    stability = {f: sum(f in r[:chosen_k] for r in fold_rankings) for f in final_rank}
    (config.PROCESSED_DIR / "selected_features.json").write_text(json.dumps({
        "k": chosen_k, "best_k": best_k,
        "selection_rule": f"1-SE kuralı, KNN/RF/XGB ort. dengeli AUC, {config.N_REPEATS}x{config.N_FOLDS} gruplu CV (dev)",
        "selected_features": selected, "full_ranking_non_redundant": final_rank,
        "fold_stability": stability, "redundant_pairs": pairs,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    lg.info(f"Seçilen {chosen_k} feature: {selected}")
    lg.info(f"Fold kararlılığı (/{len(splits)}): {stability}")
    record("analysis", {"chosen_k": chosen_k, "best_k": best_k, "selected": selected})
    remember("Faz 2 / Adım 5 — Feature analizi ve k seçimi (round düzeyi)",
             "En ayırt edici 10 (round AUC): " + "; ".join(f"{r.feature}={r.auc:.2f}" for r in uni.head(10).itertuples())
             + f". Gereksiz çift: {len(pairs)}. k eğrisi (dengeli AUC): en iyi k={best_k}, 1-SE ile k={chosen_k} → "
             f"{selected}. Kararlılık: " + ", ".join(f"{f}={stability[f]}/{len(splits)}" for f in selected))
