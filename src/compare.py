"""ADIM 6 — Tuning, birleştirme yöntemi seçimi ve 4 modelin istatistiksel karşılaştırması (yalnız dev).

1) Küçük grid search (gruplu 3-fold, round PR-AUC) → her model için hiperparametre.
2) 5x5 tekrarlı gruplu CV: round skorları → oyuncu skoru (mean/median/p75/top3/max).
   Eğitim seçilen stratejiye göre; değerlendirme held-out maçların tüm oyuncularında.
   Birleştirme yöntemi DENGELİ AUC'ye ((çapraz + maç-içi)/2) göre seçilir.
3) Modeller arası fark: Nadeau-Bengio düzeltilmiş tekrarlı t-testi (CV fold'ları bağımsız
   olmadığı için düz t-testi aşırı iyimserdir) + Holm düzeltmesi; ayrıca Friedman testi.
4) Oyuncu düzeyi karar eşiği: dev OOF skorlarında F1'i en yükselten eşik.
"""
import itertools
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from . import config
from .logger import record, remember
from .models.registry import MODELS
from .pipeline_utils import best_f1_threshold, cv_splits, fit_predict_scores, make_pipeline, player_eval
from .preprocess import load


def tune(m, X, y, g, lg):
    if not m.SUPERVISED or not m.PARAM_GRID:
        return {}
    kw = {}
    if m.NAME == "XGBoost":
        kw["scale_pos_weight"] = float((y == 0).sum()) / max((y == 1).sum(), 1)
    gs = GridSearchCV(make_pipeline(m, **kw), m.PARAM_GRID, scoring="average_precision",
                      cv=StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=config.SEED), n_jobs=1)
    gs.fit(X, y, groups=g)
    best = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
    lg.info(f"Tuning {m.NAME}: {best} (iç CV round PR-AUC={gs.best_score_:.3f})")
    return best


def corrected_ttest(a, b, n_train, n_test):
    """Nadeau & Bengio (2003) düzeltilmiş tekrarlı-örneklem t-testi."""
    d = np.asarray(a) - np.asarray(b)
    J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    return float(t), float(2 * stats.t.sf(abs(t), J - 1))


def holm(pvals):
    p = np.asarray(pvals); order = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(run, 1)
    return adj


def run(lg):
    sel = json.loads((config.PROCESSED_DIR / "selected_features.json").read_text(encoding="utf-8"))
    cols = sel["selected_features"]
    full = load()
    full = full[full.split == "dev"].reset_index(drop=True)
    X, y, g, tok = full[cols].to_numpy(), full["label"].to_numpy(), full["match_id"].to_numpy(), full["train_ok"].to_numpy()
    strat = full.groupby("match_id")["match_has_cheater"].transform("first").to_numpy()

    params = {m.NAME: tune(m, X[tok], y[tok], g[tok], lg) for m in MODELS}
    (config.PROCESSED_DIR / "model_params.json").write_text(json.dumps(params, indent=2, default=str), encoding="utf-8")

    rows, oof0 = [], {m.NAME: np.full(len(y), np.nan) for m in MODELS}
    for rep in range(config.CV_REPEATS_COMPARE):
        for fi, (tr, te) in enumerate(cv_splits(strat, g, seed=config.SEED + 100 + rep)):
            tr = tr[tok[tr]]
            n_tr_pl = full.iloc[tr].groupby(["match_id", "steamid"]).ngroups
            n_te_pl = full.iloc[te].groupby(["match_id", "steamid"]).ngroups
            for m in MODELS:
                s, _ = fit_predict_scores(m, X[tr], y[tr], X[te], **params[m.NAME])
                if rep == 0:
                    oof0[m.NAME][te] = s
                for how in config.AGGREGATORS:
                    mt, _ = player_eval(full.iloc[te], s, how)
                    rows.append({"repeat": rep, "fold": fi, "model": m.NAME, "aggregator": how,
                                 "n_train_players": n_tr_pl, "n_test_players": n_te_pl, **mt})
        lg.info(f"Tekrar {rep + 1}/{config.CV_REPEATS_COMPARE} tamam")
    res = pd.DataFrame(rows)
    res.to_csv(config.METRICS_DIR / "compare_cv_folds.csv", index=False)

    sup = [m.NAME for m in MODELS if m.SUPERVISED]
    agg_tab = res.pivot_table(index="aggregator", columns="model", values="balanced_auc", aggfunc="mean")
    agg_tab["denetimli_ort"] = agg_tab[sup].mean(axis=1)
    best_agg = agg_tab["denetimli_ort"].idxmax()
    lg.info(f"Birleştirme yöntemi karşılaştırması (dengeli AUC):\n{agg_tab.round(4).to_string()}")
    lg.info(f"Seçilen birleştirme: {best_agg}")
    agg_tab.to_csv(config.METRICS_DIR / "aggregator_comparison.csv")

    r = res[res.aggregator == best_agg]
    summ = r.groupby("model")[["balanced_auc", "cross_auc", "within_auc", "cross_pr_auc", "honest_match_type_auc"]].agg(["mean", "std"])
    lg.info(f"5x5 CV özeti (oyuncu düzeyi, {best_agg} birleştirme):\n{summ.round(3).to_string()}")
    summ.to_csv(config.METRICS_DIR / "compare_summary.csv")

    names = [m.NAME for m in MODELS]
    piv = r.pivot_table(index=["repeat", "fold"], columns="model", values="balanced_auc")
    fr = stats.friedmanchisquare(*[piv[n] for n in names])
    n_tr, n_te = r["n_train_players"].mean(), r["n_test_players"].mean()
    pairs = []
    for a, b in itertools.combinations(names, 2):
        t, p = corrected_ttest(piv[a], piv[b], n_tr, n_te)
        pairs.append({"A": a, "B": b, "fark_ort": float((piv[a] - piv[b]).mean()), "t": t, "p": p})
    pairs = pd.DataFrame(pairs)
    pairs["p_holm"] = holm(pairs["p"])
    pairs["anlamli_0.05"] = pairs["p_holm"] < 0.05
    pairs.to_csv(config.METRICS_DIR / "compare_pairwise_tests.csv", index=False)
    lg.info(f"Friedman: chi2={fr.statistic:.2f}, p={fr.pvalue:.4g}")
    lg.info(f"İkili düzeltilmiş t-testleri (dengeli AUC, Holm):\n{pairs.round(4).to_string(index=False)}")

    thresholds = {}
    ev = full.eval_ok.to_numpy()
    for n in names:   # karar eşiği: çapraz tanımda (hileci vs temiz-maç oyuncusu) max-F1
        _, pl = player_eval(full[ev], oof0[n][ev], best_agg)
        thresholds[n] = best_f1_threshold(pl.label.to_numpy(), pl.score.to_numpy())
    (config.PROCESSED_DIR / "decision.json").write_text(json.dumps(
        {"aggregator": best_agg, "thresholds": thresholds}, indent=2), encoding="utf-8")
    lg.info(f"Oyuncu düzeyi eşikler (dev OOF, max-F1): {thresholds}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].boxplot([piv[n] for n in names], tick_labels=names)
    axes[0].set_ylabel("Dengeli AUC"); axes[0].set_title(f"5x5 gruplu CV (dev), birleştirme={best_agg}")
    axes[0].grid(alpha=0.3)
    agg_tab[names].plot.bar(ax=axes[1]); axes[1].set_ylabel("Dengeli AUC (ort.)")
    axes[1].set_title("Round skorlarını oyuncuya birleştirme yöntemi"); axes[1].set_ylim(agg_tab[names].min().min() - 0.05, 1)
    axes[1].grid(alpha=0.3); axes[1].tick_params(axis="x", rotation=0)
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "compare_models.png", dpi=130); plt.close(fig)

    record("compare", {"aggregator": best_agg, "friedman_p": fr.pvalue,
                       "balanced_auc": summ[("balanced_auc", "mean")].round(4).to_dict()})
    sig = pairs[pairs["anlamli_0.05"]]
    remember("Faz 2 / Adım 6 — Tuning ve istatistiksel karşılaştırma (dev, 5x5 CV)",
             f"Parametreler: {params}. Birleştirme: {best_agg} (adaylar {config.AGGREGATORS}). "
             "Dengeli AUC ort±std (çapraz / maç-içi): " + "; ".join(
                 f"{n} {summ.loc[n, ('balanced_auc', 'mean')]:.3f}±{summ.loc[n, ('balanced_auc', 'std')]:.3f} "
                 f"({summ.loc[n, ('cross_auc', 'mean')]:.3f} / {summ.loc[n, ('within_auc', 'mean')]:.3f})" for n in names)
             + f". Friedman p={fr.pvalue:.3g}. Holm sonrası anlamlı farklar: "
             + ("; ".join(f"{a.A}-{a.B} ({a.fark_ort:+.3f})" for a in sig.itertuples()) or "yok")
             + ". Düzeltilmiş t-testi kullanıldı çünkü CV fold'ları ortak eğitim verisi paylaşır.")
