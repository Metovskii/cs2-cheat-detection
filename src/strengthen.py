"""ADIM 10 — Ek sağlamlaştırma (T8–T11): sunumda en çok sorulacak dört itiraza tekrar üretilebilir cevap.

T8  Kurallar da 5x5 CV'de: K/D ve isabet kuralı, model karşılaştırmasındaki AYNI 25 dev fold'unda ölçülür;
    model − kural farkı Nadeau-Bengio düzeltilmiş t-testi + Holm ile sınanır. (Testten çok daha güçlü kanıt.)
T9  Tekrarlı dev/test bölmesi: 146 maç 5 farklı seed'le yeniden %80/%20 bölünür; seçimler (feature'lar,
    hiperparametreler, birleştirme) sabit tutulur. Test skorunun ve model − K/D farkının bölmeye duyarlılığı.
T10 Önceden belirlenmiş çalışma noktası: eşik dev OOF skorlarında "temiz-maç oyuncusunda %10 yanlış alarm"
    hedefiyle seçilir (data/processed/operating_points.json) ve testte BİR KEZ ölçülür. Triyaj senaryosu.
T11 Isolation Forest'a adil k: IF kendi k eğrisinden 1-SE kuralıyla k seçer; dev 5x5 CV + test.

Test seti yalnız raporlama için kullanılır; hiçbir seçim burada test verisine bakılarak yapılmaz.
"""
import itertools
import json
import random

import numpy as np
import pandas as pd

from . import config
from .compare import corrected_ttest, holm
from .final_test import player_stats
from .logger import record, remember
from .models import isolation_forest
from .models.registry import MODELS
from .pipeline_utils import KEY, aggregate, cv_splits, fit_predict_scores, player_eval
from .preprocess import load
from .robustness import _views

M = config.METRICS_DIR
P = config.PROCESSED_DIR
RULES = {"Kural: K/D": "kd", "Kural: isabet": "accuracy"}


def _rule_scores(train_rows, eval_rows, feat):
    """Kural skoru (oyuncu düzeyi); yön eğitim kısmında belirlenir."""
    from sklearn.metrics import roc_auc_score
    psd = player_stats(train_rows)
    sign = 1 if roc_auc_score(psd.label, psd[feat].fillna(0)) >= 0.5 else -1
    mh = eval_rows.groupby(KEY)["match_has_cheater"].first().reset_index()
    pe = player_stats(eval_rows).merge(mh, on=KEY)
    return pe[KEY + ["label", "match_has_cheater"]].assign(score=sign * pe[feat].fillna(0))


def _dev_folds(dev):
    strat = dev.groupby("match_id")["match_has_cheater"].transform("first").to_numpy()
    for rep in range(config.CV_REPEATS_COMPARE):
        for fi, (tr, te) in enumerate(cv_splits(strat, dev.match_id.to_numpy(), seed=config.SEED + 100 + rep)):
            yield rep, fi, tr, te


# ---------------------------------------------------------------- T8
def rules_in_cv(dev, how, lg):
    rows = []
    for rep, fi, tr, te in _dev_folds(dev):
        for name, feat in RULES.items():
            v = _views(_rule_scores(dev.iloc[tr], dev.iloc[te], feat))
            rows.append({"repeat": rep, "fold": fi, "model": name, "balanced_auc": v["balanced"],
                         "cross_auc": v["cross"], "within_auc": v["within"]})
    rules = pd.DataFrame(rows)
    cvf = pd.read_csv(M / "compare_cv_folds.csv")
    cvf = cvf[cvf.aggregator == how]
    n_tr, n_te = cvf.n_train_players.mean(), cvf.n_test_players.mean()
    allf = pd.concat([cvf[["repeat", "fold", "model", "balanced_auc", "cross_auc", "within_auc"]], rules])
    piv = allf.pivot_table(index=["repeat", "fold"], columns="model", values="balanced_auc")
    out = []
    for mname in ["XGBoost", "RandomForest", "KNN", "IsolationForest"]:
        for rname in RULES:
            d = piv[mname] - piv[rname]
            t, p = corrected_ttest(piv[mname], piv[rname], n_tr, n_te)
            out.append({"model": mname, "kural": rname, "model_auc": piv[mname].mean(), "kural_auc": piv[rname].mean(),
                        "fark": d.mean(), "fark_std": d.std(), "fold_model_ustun": float((d > 0).mean()), "t": t, "p": p})
    out = pd.DataFrame(out)
    out["p_holm"] = holm(out["p"])
    out["anlamli_0.05"] = out["p_holm"] < 0.05
    out.round(4).to_csv(M / "robust_cv_vs_rules.csv", index=False)
    rules.to_csv(M / "robust_cv_rule_folds.csv", index=False)
    lg.info(f"T8 Kurallar 5x5 CV'de (aynı 25 dev fold'u), düzeltilmiş t-testi + Holm:\n{out.round(4).to_string(index=False)}")
    return out


# ---------------------------------------------------------------- T9
def resplit(df, cols, params, how, lg):
    matches = df.groupby("match_id")["match_has_cheater"].first()
    orig = set(df[df.split == "test"].match_id.unique())
    rows = []
    seeds = [None] + config.RESPLIT_SEEDS
    for sd in seeds:
        if sd is None:
            test_ids = orig
        else:
            rng = random.Random(sd)
            test_ids = set()
            for v in (0, 1):
                ids = sorted(matches[matches == v].index)
                rng.shuffle(ids)
                test_ids |= set(ids[:round(len(ids) * config.TEST_FRACTION)])
        dev = df[~df.match_id.isin(test_ids)].reset_index(drop=True)
        test = df[df.match_id.isin(test_ids)].reset_index(drop=True)
        mh = test.groupby(KEY)["match_has_cheater"].first().reset_index()
        r = {"bolme": "orijinal" if sd is None else f"seed {sd}", "n_test_mac": len(test_ids),
             "n_test_hileci": int(test.groupby(KEY).label.first().sum()),
             "orijinal_dev_ile_ortak_test_mac": len(test_ids - orig)}
        for m in MODELS:
            s, _ = fit_predict_scores(m, dev[cols].to_numpy(), dev.label.to_numpy(), test[cols].to_numpy(), **params[m.NAME])
            r[m.NAME] = _views(aggregate(test, s, how).merge(mh, on=KEY))["balanced"]
        r["Kural: K/D"] = _views(_rule_scores(dev, test, "kd"))["balanced"]
        r["XGB_eksi_KD"] = r["XGBoost"] - r["Kural: K/D"]
        r["denetimli_ort_eksi_KD"] = np.mean([r[n] for n in ("XGBoost", "RandomForest", "KNN")]) - r["Kural: K/D"]
        rows.append(r)
        lg.info(f"T9 {r['bolme']}: XGB {r['XGBoost']:.3f} RF {r['RandomForest']:.3f} KNN {r['KNN']:.3f} "
                f"IF {r['IsolationForest']:.3f} K/D {r['Kural: K/D']:.3f}")
    t = pd.DataFrame(rows)
    num = t.select_dtypes("number")
    summ = pd.DataFrame({"ort": num.mean(), "std": num.std(), "min": num.min(), "max": num.max()}).T
    summ.insert(0, "bolme", summ.index)
    t = pd.concat([t, summ], ignore_index=True)
    t.round(4).to_csv(M / "robust_resplit.csv", index=False)
    lg.info(f"T9 Tekrarlı dev/test bölmesi (dengeli AUC):\n{t.round(3).to_string(index=False)}")
    return t


# ---------------------------------------------------------------- T10
def _op(pl, thr):
    f = pl.score >= thr
    ch, cl = pl.label == 1, pl.match_has_cheater == 0
    un = (pl.match_has_cheater == 1) & (pl.label == 0)
    return {"recall": float(f[ch].mean()), "fpr_temiz": float(f[cl].mean()),
            "precision_capraz": float((f & ch).sum() / max((f & (ch | cl)).sum(), 1)),
            "isaretli_etiketsiz": float(f[un].mean()), "n_isaretli": int(f.sum())}


def operating_point(df, cols, params, how, lg):
    dev = df[df.split == "dev"].reset_index(drop=True)
    test = df[df.split == "test"].reset_index(drop=True)
    mh_d = dev.groupby(KEY)["match_has_cheater"].first().reset_index()
    mh_t = test.groupby(KEY)["match_has_cheater"].first().reset_index()
    strat = dev.groupby("match_id")["match_has_cheater"].transform("first").to_numpy()
    q = 1 - config.TARGET_FPR
    thr, rows = {}, []
    for m in MODELS:
        oof = np.full(len(dev), np.nan)
        for tr, te in cv_splits(strat, dev.match_id.to_numpy(), seed=config.SEED + 100):
            oof[te], _ = fit_predict_scores(m, dev.loc[tr, cols].to_numpy(), dev.loc[tr, "label"].to_numpy(),
                                            dev.loc[te, cols].to_numpy(), **params[m.NAME])
        pld = aggregate(dev, oof, how).merge(mh_d, on=KEY)
        thr[m.NAME] = float(np.quantile(pld[pld.match_has_cheater == 0].score, q))
        s, _ = fit_predict_scores(m, dev[cols].to_numpy(), dev.label.to_numpy(), test[cols].to_numpy(), **params[m.NAME])
        rows.append({"yontem": m.NAME, "esik": thr[m.NAME], **{f"dev_{k}": v for k, v in _op(pld, thr[m.NAME]).items()},
                     **{f"test_{k}": v for k, v in _op(aggregate(test, s, how).merge(mh_t, on=KEY), thr[m.NAME]).items()}})
    rd = _rule_scores(dev, dev, "kd")
    thr["Kural: K/D"] = float(np.quantile(rd[rd.match_has_cheater == 0].score, q))
    rows.append({"yontem": "Kural: K/D", "esik": thr["Kural: K/D"], **{f"dev_{k}": v for k, v in _op(rd, thr["Kural: K/D"]).items()},
                 **{f"test_{k}": v for k, v in _op(_rule_scores(dev, test, "kd"), thr["Kural: K/D"]).items()}})
    (P / "operating_points.json").write_text(json.dumps(thr, indent=2), encoding="utf-8")
    t = pd.DataFrame(rows)
    t.round(4).to_csv(M / "robust_operating_point.csv", index=False)
    lg.info(f"T10 Önceden seçilmiş çalışma noktası (dev'de temiz-maç FPR = %{config.TARGET_FPR * 100:.0f}):\n"
            f"{t.drop(columns='esik').round(3).to_string(index=False)}")
    return t


# ---------------------------------------------------------------- T11
def if_own_k(df, sel, how, lg):
    kc = pd.read_csv(M / "feature_k_curve.csv")
    g = kc[kc.model == "IsolationForest"].groupby("k").balanced_auc
    curve = pd.DataFrame({"mean": g.mean(), "se": g.std() / np.sqrt(g.count())})
    best_k = int(curve["mean"].idxmax())
    k_if = int(curve[curve["mean"] >= curve.loc[best_k, "mean"] - curve.loc[best_k, "se"]].index.min())
    cols_if = sel["full_ranking_non_redundant"][:k_if]
    dev = df[df.split == "dev"].reset_index(drop=True)
    test = df[df.split == "test"].reset_index(drop=True)
    res = []
    for label, cs in [(f"k={sel['k']} (ortak)", sel["selected_features"]), (f"k={k_if} (IF'nin kendi 1-SE seçimi)", cols_if)]:
        vals = []
        for rep, fi, tr, te in _dev_folds(dev):
            s, _ = fit_predict_scores(isolation_forest, dev.loc[tr, cs].to_numpy(), dev.loc[tr, "label"].to_numpy(),
                                      dev.loc[te, cs].to_numpy())
            vals.append(player_eval(dev.loc[te].reset_index(drop=True), s, how)[0]["balanced_auc"])
        s, _ = fit_predict_scores(isolation_forest, dev[cs].to_numpy(), dev.label.to_numpy(), test[cs].to_numpy())
        tv = player_eval(test, s, how)[0]
        res.append({"ayar": label, "k": len(cs), "dev_5x5_dengeli": np.mean(vals), "dev_5x5_std": np.std(vals),
                    "test_dengeli": tv["balanced_auc"], "test_capraz": tv["cross_auc"], "test_mac_ici": tv["within_auc"]})
    t = pd.DataFrame(res)
    t.round(4).to_csv(M / "robust_if_own_k.csv", index=False)
    lg.info(f"T11 Isolation Forest kendi k'sıyla (IF eğrisi: en iyi k={best_k}, 1-SE → k={k_if}):\n"
            f"{t.round(3).to_string(index=False)}")
    return t


def run(lg):
    sel = json.loads((P / "selected_features.json").read_text(encoding="utf-8"))
    params = json.loads((P / "model_params.json").read_text(encoding="utf-8"))
    how = json.loads((P / "decision.json").read_text(encoding="utf-8"))["aggregator"]
    cols = sel["selected_features"]
    df = load()
    t8 = rules_in_cv(df[df.split == "dev"].reset_index(drop=True), how, lg)
    t9 = resplit(df, cols, params, how, lg)
    t10 = operating_point(df, cols, params, how, lg)
    t11 = if_own_k(df, sel, how, lg)
    record("strengthen", {"cv_vs_rules": t8.round(4).to_dict("records"), "resplit": t9.round(4).to_dict("records"),
                          "operating_point": t10.round(4).to_dict("records"), "if_own_k": t11.round(4).to_dict("records")})
    kd = t8[t8.kural == "Kural: K/D"]
    remember("Adım 10 — Ek sağlamlaştırma (T8–T11)",
             "T8 dev 5x5 CV model−K/D: " + "; ".join(f"{r.model} {r.fark:+.3f} (Holm p={r.p_holm:.3g})" for r in kd.itertuples())
             + f" | T9 {len(config.RESPLIT_SEEDS)} ek bölme, XGB−K/D ort "
             + f"{t9.loc[t9.bolme == 'ort', 'XGB_eksi_KD'].iloc[0]:+.3f} | T10 test @%{config.TARGET_FPR * 100:.0f} FPR: "
             + "; ".join(f"{r.yontem} recall {r.test_recall:.2f} FPR {r.test_fpr_temiz:.2f}" for r in t10.itertuples())
             + " | T11 IF: " + "; ".join(f"{r.ayar} dev {r.dev_5x5_dengeli:.3f} test {r.test_dengeli:.3f}" for r in t11.itertuples()))
