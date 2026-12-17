"""ADIM 7 — Dokunulmamış test setinde final değerlendirme + sunum soruları.

- 4 model dev'in tamamıyla eğitilir, test maçlarında BİR KEZ ölçülür.
- %95 güven aralıkları: test MAÇLARI yeniden örneklenerek bootstrap.
- Basit kural tabanları: tek bir oyuncu istatistiği + dev'de seçilen eşik ("ML'e gerek var mı?").
- Kaç round'da yakalarız: oyuncunun ilk n round'u ile skor.
- İyi oynayan dürüst oyuncu: temiz oyuncular arasında en yüksek K/D'li %20'de yanlış alarm oranı.
- Etiketsiz şüpheliler: hileci maçlarındaki işaretlenmemiş oyuncuların ne kadarı işaretleniyor.
- Açıklanabilirlik: XGBoost katkı (SHAP benzeri) değerleri + permütasyon önemi.
- Demo için JSON (outputs/demo_data.json).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from . import config
from .logger import record, remember
from .models.registry import MODELS
from .pipeline_utils import KEY, aggregate, best_f1_threshold, fit_predict_scores, metrics
from .preprocess import load
from .round_features import describe


def player_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Kural tabanları ve hata analizi için oyuncu-maç düzeyi yorumlanabilir istatistikler."""
    g = df.groupby(KEY)
    s = g[["kills", "died", "gun_hits", "shots", "head_hits", "unspotted_kills", "first_hits",
           "unseen_first_hits", "damage"]].sum()
    out = pd.DataFrame({
        "label": g["label"].first(), "n_rounds": g.size(),
        "kd": s.kills / s.died.clip(lower=1), "kills_per_round": s.kills / g.size(),
        "adr": s.damage / g.size(), "accuracy": s.gun_hits / s.shots.clip(lower=1),
        "head_hit_ratio": s.head_hits / s.gun_hits.clip(lower=1),
        "unspotted_kill_ratio": s.unspotted_kills / s.kills.clip(lower=1),
        "unseen_first_hit_ratio": s.unseen_first_hits / s.first_hits.clip(lower=1),
        "hidden_track_ratio": g["hidden_track_ratio"].mean(),
        "prefire_err_median": g["prefire_err_median"].median(),
    })
    return out.reset_index()


RULES = ["kd", "head_hit_ratio", "accuracy", "unspotted_kill_ratio", "unseen_first_hit_ratio", "hidden_track_ratio"]


def bootstrap_ci(pl: pd.DataFrame, thr, n=None, seed=None):
    rng = np.random.RandomState(config.SEED if seed is None else seed)
    matches = pl["match_id"].unique()
    by = {m: d for m, d in pl.groupby("match_id")}
    vals = {"roc_auc": [], "pr_auc": [], "f1": []}
    for _ in range(n or config.BOOTSTRAP_N):
        d = pd.concat([by[m] for m in rng.choice(matches, len(matches), replace=True)])
        if d.label.nunique() < 2:
            continue
        mt = metrics(d.label.to_numpy(), d.score.to_numpy(), thr)
        for k in vals:
            vals[k].append(mt[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in vals.items()}


def run(lg):
    sel = json.loads((config.PROCESSED_DIR / "selected_features.json").read_text(encoding="utf-8"))
    params = json.loads((config.PROCESSED_DIR / "model_params.json").read_text(encoding="utf-8"))
    dec = json.loads((config.PROCESSED_DIR / "decision.json").read_text(encoding="utf-8"))
    cols, how, thr = sel["selected_features"], dec["aggregator"], dec["thresholds"]
    df = load()
    dev = df[(df.split == "dev") & df.train_ok].reset_index(drop=True)          # eğitim: seçilen strateji
    test_all = df[df.split == "test"].reset_index(drop=True)                    # test maçlarının TÜM oyuncuları
    test = test_all[test_all.eval_ok].reset_index(drop=True)                    # çapraz tanım: hileci vs temiz maç
    Xd, yd, Xt, yt = dev[cols].to_numpy(), dev["label"].to_numpy(), test[cols].to_numpy(), test["label"].to_numpy()
    pst = player_stats(test)
    lg.info(f"Test: {len(test)} oyuncu-round, {len(pst)} oyuncu-maç ({int(pst.label.sum())} hileci), "
            f"{test.match_id.nunique()} maç. Birleştirme={how}")

    rows, scores, pipes, plv = [], {}, {}, {}
    for m in MODELS:
        s, pipe = fit_predict_scores(m, Xd, yd, Xt, **params[m.NAME])
        scores[m.NAME], pipes[m.NAME] = s, pipe
        pl = aggregate(test, s, how)
        plv[m.NAME] = pl
        mt = metrics(pl.label.to_numpy(), pl.score.to_numpy(), thr[m.NAME])
        ci = bootstrap_ci(pl, thr[m.NAME])
        rnd = metrics(yt, s)
        rows.append({"yontem": m.NAME, "tur": "ML", **mt, "round_roc_auc": rnd["roc_auc"], "round_pr_auc": rnd["pr_auc"],
                     **{f"{k}_ci": f"[{a:.3f}, {b:.3f}]" for k, (a, b) in ci.items()}})
        lg.info(f"TEST {m.NAME}: oyuncu ROC-AUC={mt['roc_auc']:.3f} PR-AUC={mt['pr_auc']:.3f} F1={mt['f1']:.3f} "
                f"(P={mt['precision']:.2f} R={mt['recall']:.2f} FPR={mt['fpr']:.2f}) | round ROC-AUC={rnd['roc_auc']:.3f} | CI {ci}")

    # Maç-içi AUC: aynı hileci maçlarında etiketli hileciler vs işaretlenmemiş oyuncular.
    # Maç bağlamı kısayolu burada işe yaramaz; etiket gürültüsü nedeniyle bir ALT sınırdır.
    allp_t = test_all[test_all.match_has_cheater == 1].reset_index(drop=True)
    within = {}
    for m in MODELS:
        sw = pipes[m.NAME].predict_proba(allp_t[cols].to_numpy())[:, 1] if m.SUPERVISED \
            else -pipes[m.NAME].score_samples(allp_t[cols].to_numpy())
        pw = aggregate(allp_t, sw, how)
        within[m.NAME] = roc_auc_score(pw.label, pw.score)
        r_ = rows[[r["yontem"] for r in rows].index(m.NAME)]
        r_["mac_ici_auc"] = within[m.NAME]
        r_["dengeli_auc"] = (r_["roc_auc"] + within[m.NAME]) / 2
    lg.info(f"TEST maç-içi AUC (hileci vs aynı maçtaki işaretlenmemiş oyuncu): "
            + ", ".join(f"{k}={v:.3f}" for k, v in within.items()))

    psd = player_stats(dev)
    for f in RULES:
        sign = 1 if roc_auc_score(psd.label, psd[f].fillna(0)) >= 0.5 else -1
        t = best_f1_threshold(psd.label.to_numpy(), sign * psd[f].fillna(0).to_numpy())
        pl = pst[KEY + ["label"]].assign(score=sign * pst[f].fillna(0))
        mt = metrics(pl.label.to_numpy(), pl.score.to_numpy(), t)
        ci = bootstrap_ci(pl, t)
        pw = player_stats(allp_t)
        mi = roc_auc_score(pw.label, sign * pw[f].fillna(0))
        rows.append({"yontem": f"Kural: {f}", "tur": "Kural", **mt, "mac_ici_auc": mi, "dengeli_auc": (mt["roc_auc"] + mi) / 2,
                     **{f"{k}_ci": f"[{a:.3f}, {b:.3f}]" for k, (a, b) in ci.items()}})
        lg.info(f"TEST Kural {f} ({'>' if sign > 0 else '<'} eşik): ROC-AUC={mt['roc_auc']:.3f} PR-AUC={mt['pr_auc']:.3f} F1={mt['f1']:.3f} maç-içi AUC={mi:.3f}")
    res = pd.DataFrame(rows)
    res.to_csv(config.METRICS_DIR / "test_results.csv", index=False)
    ml = res[res.tur == "ML"].sort_values("dengeli_auc", ascending=False)
    best_rule = res[res.tur == "Kural"].sort_values("dengeli_auc", ascending=False).iloc[0]
    lg.info(f"TEST özet (dengeli AUC'ye göre sıralı):\n{res.sort_values('dengeli_auc', ascending=False)[['yontem', 'roc_auc', 'pr_auc', 'mac_ici_auc', 'dengeli_auc', 'f1', 'fpr']].round(3).to_string(index=False)}")

    # ROC / PR
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for n, pl in plv.items():
        fpr, tpr, _ = roc_curve(pl.label, pl.score); p, r, _ = precision_recall_curve(pl.label, pl.score)
        axes[0].plot(fpr, tpr, label=f"{n} ({roc_auc_score(pl.label, pl.score):.3f})")
        axes[1].plot(r, p, label=f"{n} ({average_precision_score(pl.label, pl.score):.3f})")
    rf_ = best_rule["yontem"].replace("Kural: ", "")
    sign = 1 if roc_auc_score(psd.label, psd[rf_].fillna(0)) >= 0.5 else -1
    sc = sign * pst[rf_].fillna(0)
    fpr, tpr, _ = roc_curve(pst.label, sc); p, r, _ = precision_recall_curve(pst.label, sc)
    axes[0].plot(fpr, tpr, "k--", label=f"Kural {rf_} ({roc_auc_score(pst.label, sc):.3f})")
    axes[1].plot(r, p, "k--", label=f"Kural {rf_} ({average_precision_score(pst.label, sc):.3f})")
    axes[0].plot([0, 1], [0, 1], color="gray", lw=0.6)
    axes[0].set(xlabel="Yanlış pozitif oranı", ylabel="Doğru pozitif oranı", title="ROC — TEST (oyuncu)")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall — TEST (oyuncu)")
    for a in axes:
        a.legend(fontsize=8); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "test_roc_pr.png", dpi=130); plt.close(fig)

    # Kaç round'da yakalarız?
    test["rord"] = test.groupby(KEY)["round"].rank(method="first")
    curve = []
    for n_r in range(1, int(test["rord"].max()) + 1):
        msk = (test["rord"] <= n_r).to_numpy()
        for name, s in scores.items():
            pl = aggregate(test[msk], s[msk], how)
            mt = metrics(pl.label.to_numpy(), pl.score.to_numpy(), thr[name])
            curve.append({"n_rounds": n_r, "model": name, **mt})
    curve = pd.DataFrame(curve)
    curve.to_csv(config.METRICS_DIR / "test_rounds_to_detection.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, c in curve.groupby("model"):
        axes[0].plot(c.n_rounds, c.roc_auc, marker="o", label=name)
        axes[1].plot(c.n_rounds, c.recall, marker="o", label=name)
    axes[0].set(xlabel="Gözlenen round sayısı", ylabel="Oyuncu ROC-AUC", title="Kaç round sonra ayırt edebiliyoruz?")
    axes[1].set(xlabel="Gözlenen round sayısı", ylabel="Recall (sabit eşik)", title="Yakalanan hileci oranı")
    for a in axes:
        a.grid(alpha=0.3); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "test_rounds_to_detection.png", dpi=130); plt.close(fig)
    for name in scores:
        c = curve[curve.model == name].set_index("n_rounds")
        lg.info(f"Round→tespit {name}: " + ", ".join(f"{n}r AUC={c.loc[n, 'roc_auc']:.2f}/R={c.loc[n, 'recall']:.2f}"
                                                   for n in [1, 3, 5, 8, 12] if n in c.index))

    # Açıklanabilirlik: XGBoost katkıları + permütasyon önemi
    xp = pipes["XGBoost"]
    Zt = xp[:-1].transform(Xt)
    contrib = xp.named_steps["clf"].get_booster().predict(xgb.DMatrix(Zt), pred_contribs=True)[:, :-1]
    contrib = pd.DataFrame(contrib, columns=cols)
    gimp = contrib.abs().mean().sort_values(ascending=False)
    perm = {}
    for n in ("KNN", "RandomForest", "XGBoost"):
        pi = permutation_importance(pipes[n], Xt, yt, scoring="average_precision", n_repeats=5,
                                    random_state=config.SEED, n_jobs=1)
        perm[n] = pd.Series(pi.importances_mean, index=cols)
    perm = pd.DataFrame(perm).assign(XGB_katki_ort_abs=gimp).sort_values("XGBoost")
    perm.to_csv(config.METRICS_DIR / "test_feature_importance.csv")
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(cols) + 1.5))
    perm[["KNN", "RandomForest", "XGBoost"]].plot.barh(ax=ax)
    ax.set_xlabel("Permütasyon önemi (round PR-AUC düşüşü, test)"); ax.set_title("Hangi feature ne kadar önemli?")
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "test_feature_importance.png", dpi=130); plt.close(fig)
    lg.info(f"Permütasyon önemi (test):\n{perm.round(4).to_string()}")

    # Hata analizi (en iyi ML modeli)
    best = ml.iloc[0]["yontem"]
    pl = plv[best].drop(columns=["n_rounds"]).merge(pst, on=KEY + ["label"])
    pl["pred"] = (pl.score >= thr[best]).astype(int)
    test_c = pd.concat([test[KEY], contrib], axis=1).groupby(KEY).mean()
    def reasons(row, k=3):
        c = test_c.loc[(row.match_id, row.steamid)].sort_values(ascending=False)
        return ", ".join(f"{f} ({v:+.2f})" for f, v in c.head(k).items())
    pl["neden_xgb"] = pl.apply(reasons, axis=1)
    pl["tip"] = np.select([(pl.label == 1) & (pl.pred == 1), (pl.label == 0) & (pl.pred == 1),
                           (pl.label == 1) & (pl.pred == 0)], ["TP", "FP", "FN"], "TN")
    pl.sort_values("score", ascending=False).to_csv(config.METRICS_DIR / "test_player_predictions.csv", index=False)
    err = pl[pl.tip.isin(["FP", "FN"])]
    show = ["match_id", "steamid", "tip", "score", "n_rounds", "kd", "accuracy", "head_hit_ratio",
            "unspotted_kill_ratio", "hidden_track_ratio", "neden_xgb"]
    lg.info(f"Hata analizi ({best}): {int((pl.tip == 'FP').sum())} FP, {int((pl.tip == 'FN').sum())} FN\n"
            f"{err[show].round(3).to_string(index=False)}")
    tp_med = pl[pl.tip == "TP"][["kd", "accuracy", "head_hit_ratio", "unspotted_kill_ratio", "hidden_track_ratio"]].median()
    fn_med = pl[pl.tip == "FN"][["kd", "accuracy", "head_hit_ratio", "unspotted_kill_ratio", "hidden_track_ratio"]].median()
    lg.info(f"Yakalanan (TP) vs kaçırılan (FN) hileci medyanları:\n{pd.DataFrame({'TP': tp_med, 'FN': fn_med}).round(3).to_string()}")

    # İyi oynayan dürüst oyuncular
    clean = pl[pl.label == 0]
    top = clean[clean.kd >= clean.kd.quantile(0.8)]
    fpr_top, fpr_all = top.pred.mean(), clean.pred.mean()
    corr_kd = np.corrcoef(clean.kd, clean.score)[0, 1]
    lg.info(f"Dürüst oyuncularda yanlış alarm: tümü {fpr_all:.3f}, en yüksek K/D'li %20 → {fpr_top:.3f} "
            f"(n={len(top)}); temizlerde skor–K/D korelasyonu r={corr_kd:.2f}")

    # Etiketsiz şüpheliler: hileci maçlarındaki işaretlenmemiş oyuncular
    bm = next(m for m in MODELS if m.NAME == best)
    s_all = pipes[best].predict_proba(test_all[cols].to_numpy())[:, 1] if bm.SUPERVISED \
        else -pipes[best].score_samples(test_all[cols].to_numpy())
    pl_all = aggregate(test_all, s_all, how).merge(
        test_all.groupby(KEY)["match_has_cheater"].first().reset_index(), on=KEY).merge(player_stats(test_all).drop(columns=["label", "n_rounds"]), on=KEY)
    un = pl_all[(pl_all.match_has_cheater == 1) & (pl_all.label == 0)]
    flag_un = float((un.score >= thr[best]).mean())
    lg.info(f"Hileci maçlarında işaretlenmemiş {len(un)} oyuncunun %{100 * flag_un:.1f}'i {best} tarafından işaretlendi "
            f"(temiz maç FPR %{100 * fpr_all:.1f}; veri kartı: bu grupta etiket kesinliği %55.6)")

    # Demo verisi: test maçlarının TÜM oyuncuları
    Za = xp[:-1].transform(test_all[cols].to_numpy())
    ca = pd.DataFrame(xp.named_steps["clf"].get_booster().predict(xgb.DMatrix(Za), pred_contribs=True)[:, :-1], columns=cols)
    ca = pd.concat([test_all[KEY], ca], axis=1).groupby(KEY).mean()
    pl_all["pred"] = (pl_all.score >= thr[best]).astype(int)
    pl_all["tip"] = np.select([(pl_all.label == 1) & (pl_all.pred == 1), (pl_all.label == 1) & (pl_all.pred == 0),
                               (pl_all.match_has_cheater == 0) & (pl_all.pred == 1),
                               (pl_all.match_has_cheater == 0) & (pl_all.pred == 0), pl_all.pred == 1],
                              ["TP", "FN", "FP", "TN", "ETIKETSIZ_SUPHELI"], "ETIKETSIZ_TEMIZ")
    demo = []
    for mid, d in test_all.assign(score=s_all).groupby("match_id"):
        players = []
        for sid, p in d.groupby("steamid"):
            row = pl_all[(pl_all.match_id == mid) & (pl_all.steamid == sid)].iloc[0]
            c = ca.loc[(mid, sid)].sort_values(ascending=False).head(3)
            players.append({"player": sid, "label": int(row.label), "score": round(float(row.score), 4),
                            "flagged": int(row.pred), "type": row.tip, "team": None,
                            "rounds": {int(r): round(float(v), 3) for r, v in zip(p["round"], p["score"])},
                            "stats": {k: (None if pd.isna(row[k]) else round(float(row[k]), 3))
                                      for k in ["kd", "accuracy", "head_hit_ratio", "unspotted_kill_ratio", "hidden_track_ratio"]},
                            "reasons": [{"feature": f, "desc": describe(f), "contrib": round(float(v), 3)}
                                        for f, v in c.items()]})
        demo.append({"match_id": mid, "map": d["map"].iloc[0], "avg_rank": str(d["avg_rank"].iloc[0]),
                     "has_cheater": int(d["match_has_cheater"].iloc[0]),
                     "players": sorted(players, key=lambda x: -x["score"])})
    (config.ROOT / "outputs" / "demo_data.json").write_text(json.dumps(
        {"model": best, "aggregator": how, "threshold": thr[best], "features": cols,
         "feature_desc": {f: describe(f) for f in cols}, "matches": demo}, ensure_ascii=False), encoding="utf-8")

    summary = {"best_model": best, "best_rule": best_rule["yontem"], "fpr_all": fpr_all, "fpr_top_kd": fpr_top,
               "kd_score_corr_clean": corr_kd, "unlabeled_flag_rate": flag_un, "n_unlabeled": len(un)}
    (config.METRICS_DIR / "test_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    record("final_test", summary)
    remember("Faz 2 / Adım 7 — Dokunulmamış test sonuçları",
             "Oyuncu düzeyi TEST (çapraz ROC-AUC / PR-AUC / F1, PR-AUC %95 CI, maç-içi AUC, dengeli): " + "; ".join(
                 f"{r.yontem} {r.roc_auc:.3f}/{r.pr_auc:.3f}/{r.f1:.3f} {r.pr_auc_ci} maç-içi {r.mac_ici_auc:.3f} dengeli {r.dengeli_auc:.3f}" for r in ml.itertuples())
             + f". En iyi kural ({best_rule['yontem']}): {best_rule['roc_auc']:.3f}/{best_rule['pr_auc']:.3f}/{best_rule['f1']:.3f}, maç-içi {best_rule['mac_ici_auc']:.3f}, dengeli {best_rule['dengeli_auc']:.3f}. "
             f"Dürüst oyuncularda FPR {fpr_all:.3f}; en yüksek K/D'li %20'de {fpr_top:.3f}. "
             f"Hileci maçlarındaki etiketsiz oyuncuların %{100 * flag_un:.1f}'i işaretlendi. "
             f"En önemli feature'lar (XGB katkı): {', '.join(gimp.head(5).index)}. "
             f"Hata analizi: outputs/metrics/test_player_predictions.csv")
