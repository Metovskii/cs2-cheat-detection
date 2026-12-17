"""ADIM 4 — Deney tasarımı seçimi: etiket stratejisi × feature seti (YALNIZ dev).

Neden: 45 maçlık deneme koşusunda dev CV çok yüksek, test düşük çıktı. Teşhis: kısayol
öğrenme. clean_matches stratejisinde pozitifler hep hileci maçlarından, negatifler hep
temiz maçlardan; hileci maçlarındaki dürüst oyuncular da farklı davrandığı için model
"maç tipini" öğrenebiliyor. Bu adım:

1) Kısayol teşhisi: her feature için
   - maç-tipi AUC: hileci maçındaki DÜRÜST oyuncu vs temiz maç oyuncusu (bağlam)
   - maç-içi AUC : aynı maçlarda hileci vs dürüst (asıl sinyal)
2) {clean_matches, all} × {raw, relative, both} için gruplu 5-fold dev CV; her fold'da
   eğitim stratejiye göre, değerlendirme held-out maçların TÜM oyuncularında:
   dengeli AUC = (çapraz AUC + maç-içi AUC) / 2. En yüksek dengeli AUC'li tasarım seçilir.
"""
import itertools
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config
from .logger import record, remember
from .models import random_forest, xgboost_model
from .pipeline_utils import cv_splits, fit_predict_scores, player_eval
from .preprocess import load, quasi_constant
from .round_features import feature_list


def _auc(y, x):
    x = pd.Series(x)
    return roc_auc_score(y, x.fillna(x.median()))


def run(lg):
    allp = load("all")
    dev = allp[allp.split == "dev"].reset_index(drop=True)
    honest = dev[(dev.match_has_cheater == 1) & (dev.label == 0)]
    clean, cheat = dev[dev.match_has_cheater == 0], dev[dev.label == 1]

    # 1) kısayol teşhisi
    rows = []
    for f in feature_list("both"):
        if dev[f].isna().mean() > 0.5:
            continue
        rows.append({"feature": f, "tip": "göreli" if f.startswith("rel_") else "ham",
                     "mac_tipi_auc": _auc(np.r_[np.ones(len(honest)), np.zeros(len(clean))],
                                          pd.concat([honest[f], clean[f]]).to_numpy()),
                     "mac_ici_auc": _auc(np.r_[np.ones(len(cheat)), np.zeros(len(honest))],
                                         pd.concat([cheat[f], honest[f]]).to_numpy())})
    diag = pd.DataFrame(rows)
    diag["baglam_gucu"] = (diag.mac_tipi_auc - 0.5).abs()
    diag["sinyal_gucu"] = (diag.mac_ici_auc - 0.5).abs()
    diag = diag.sort_values("baglam_gucu", ascending=False)
    diag.to_csv(config.METRICS_DIR / "shortcut_diagnostic.csv", index=False)
    med = diag.groupby("tip")[["baglam_gucu", "sinyal_gucu"]].median()
    lg.info(f"Kısayol teşhisi (round düzeyi, dev; medyan |AUC−0.5|):\n{med.round(3).to_string()}")
    lg.info("Bağlamı en çok taşıyan 10 feature:\n" + diag.head(10)[["feature", "mac_tipi_auc", "mac_ici_auc"]]
            .round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.5, 6))
    for t, c in [("ham", "#d1495b"), ("göreli", "#2a6fdb")]:
        d = diag[diag.tip == t]
        ax.scatter(d.baglam_gucu, d.sinyal_gucu, c=c, label=t, alpha=0.8)
    for r in diag.head(6).itertuples():
        ax.annotate(r.feature, (r.baglam_gucu, r.sinyal_gucu), fontsize=7)
    for r in diag.sort_values("sinyal_gucu", ascending=False).head(4).itertuples():
        ax.annotate(r.feature, (r.baglam_gucu, r.sinyal_gucu), fontsize=7)
    ax.set_xlabel("Bağlam gücü |AUC−0.5|\n(dürüst oyuncu: hileci maçında vs temiz maçta)")
    ax.set_ylabel("Sinyal gücü |AUC−0.5|\n(aynı maçta hileci vs dürüst)")
    ax.set_title("Kısayol teşhisi — iyi feature sol üstte"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "shortcut_diagnostic.png", dpi=130); plt.close(fig)

    # 2) tasarım ızgarası
    strat_split = dev.groupby("match_id")["match_has_cheater"].transform("first").to_numpy()
    g = dev["match_id"].to_numpy()
    splits = cv_splits(strat_split, g)
    res = []
    for strat, mode in itertools.product(["clean_matches", "all"], ["raw", "relative", "both"]):
        train_ok = (dev.eval_ok if strat == "clean_matches" else pd.Series(True, index=dev.index)).to_numpy()
        feats = [f for f in feature_list(mode) if dev.loc[train_ok, f].isna().mean() <= 0.5]
        feats = [f for f in feats if f not in quasi_constant(dev[train_ok], feats)]
        for m in (random_forest, xgboost_model):
            fold = []
            for tr, te in splits:
                tr = tr[train_ok[tr]]
                s, _ = fit_predict_scores(m, dev.iloc[tr][feats].to_numpy(), dev.label.to_numpy()[tr],
                                          dev.iloc[te][feats].to_numpy())
                mt, _ = player_eval(dev.iloc[te], s, "mean")
                fold.append(mt)
            fm = pd.DataFrame(fold).mean()
            res.append({"strateji": strat, "feature_seti": mode, "model": m.NAME, "n_feature": len(feats),
                        **fm.round(4).to_dict()})
            lg.info(f"[{strat} | {mode}] {m.NAME}: dengeli={fm.balanced_auc:.3f} (çapraz={fm.cross_auc:.3f}, "
                    f"maç-içi={fm.within_auc:.3f}, çapraz PR={fm.cross_pr_auc:.3f}) | dürüstlerde maç-tipi AUC="
                    f"{fm.honest_match_type_auc:.3f}")
    res = pd.DataFrame(res)
    res.to_csv(config.METRICS_DIR / "design_grid.csv", index=False)
    score = res.groupby(["strateji", "feature_seti"])[["balanced_auc", "cross_auc", "within_auc",
                                                       "honest_match_type_auc"]].mean()
    best = score["balanced_auc"].idxmax()
    lg.info(f"Tasarım ızgarası (RF+XGB ort.):\n{score.round(3).to_string()}")
    lg.info(f"SEÇİLEN TASARIM: strateji={best[0]}, feature seti={best[1]}")
    (config.PROCESSED_DIR / "design.json").write_text(json.dumps(
        {"strategy": best[0], "feature_mode": best[1], "criterion": "dengeli AUC (çapraz+maç-içi)/2, dev 5-fold"},
        indent=2, ensure_ascii=False), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sc = score.reset_index()
    lbl = sc.strateji + "\n" + sc.feature_seti
    x = np.arange(len(sc)); w = 0.27
    ax.bar(x - w, sc.cross_auc, w, label="çapraz AUC (hileci vs temiz maç)")
    ax.bar(x, sc.within_auc, w, label="maç-içi AUC (hileci vs aynı maçtaki dürüst)")
    ax.bar(x + w, sc.balanced_auc, w, label="dengeli AUC (seçim ölçütü)", color="k")
    ax.set_xticks(x, lbl, fontsize=8); ax.set_ylim(0.5, 1); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
    ax.set_title("Deney tasarımı seçimi (dev, 5-fold gruplu CV, RF+XGB ort.)")
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "design_grid.png", dpi=130); plt.close(fig)

    record("design", {"best": best, "grid": score.round(4).reset_index().to_dict("records")})
    remember("Faz 2 / Adım 4 — Deney tasarımı seçimi (dev)",
             f"Kısayol teşhisi medyan |AUC−0.5| — bağlam: ham {med.loc['ham', 'baglam_gucu']:.3f} / göreli "
             f"{med.loc['göreli', 'baglam_gucu']:.3f}; sinyal: ham {med.loc['ham', 'sinyal_gucu']:.3f} / göreli "
             f"{med.loc['göreli', 'sinyal_gucu']:.3f}. Izgara (dengeli / çapraz / maç-içi / dürüstlerde maç-tipi AUC): "
             + "; ".join(f"{i[0]}+{i[1]}: {r.balanced_auc:.3f}/{r.cross_auc:.3f}/{r.within_auc:.3f}/{r.honest_match_type_auc:.3f}"
                         for i, r in score.iterrows())
             + f". SEÇİLEN: {best[0]} + {best[1]}. Grafik: outputs/figures/design_grid.png, shortcut_diagnostic.png")
