"""ADIM 9 — Sağlamlık analizleri: sunumdaki zayıf noktaları tekrar üretilebilir tablolara çevirir.

T1  Değerlendirme tuzakları: yanlış düzenler CV'de ne vaat ediyor, testte ne veriyor?
T2  Model, K/D kuralından gerçekten iyi mi? Testte maç düzeyi eşleştirilmiş bootstrap.
T3  Feature envanteri: her aday feature'a ne oldu (seçildi / eksik / gereksiz / sıralamada geride).
T4  Kalite filtresi sızıntı kontrolü: düşük kaliteli maçların dev/test dağılımı, eşiğe duyarlılık.
T5  Örneklem temsiliyeti: tüm veri seti vs boyut filtresi vs indirilen vs analiz.
T6  Maç düzeyi bağımlılık: her feature'ın varyansının ne kadarı maçlar arası (ICC) + havada süre ablasyonu.
T7  Elenen nişangah feature'larını birikimli medyanla geri kazanma (yalnız dev CV).

Not: T1/T2 test setini YALNIZ raporlamak için kullanır; hiçbir seçim burada yapılmaz.
"""
import json
import urllib.request

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from . import config
from .final_test import player_stats
from .logger import record, remember
from .models import xgboost_model
from .pipeline_utils import KEY, aggregate, cv_splits, fit_predict_scores, player_eval
from .preprocess import load, low_quality_matches

M = config.METRICS_DIR


def _auc(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])


def _views(pl: pd.DataFrame) -> dict:
    """pl: label, match_has_cheater, score (oyuncu düzeyi)."""
    ch = pl[pl.label == 1].score.to_numpy()
    cl = pl[pl.match_has_cheater == 0].score.to_numpy()
    ho = pl[(pl.match_has_cheater == 1) & (pl.label == 0)].score.to_numpy()
    c, w = _auc(ch, cl), _auc(ch, ho)
    return {"cross": c, "within": w, "balanced": np.nanmean([c, w])}


# ---------------------------------------------------------------- T1
def pitfalls(df, cols, params, lg):
    dev = df[df.split == "dev"].reset_index(drop=True)
    test = df[df.split == "test"].reset_index(drop=True)
    p = params["XGBoost"]
    rows = []

    def test_views(train_rows):
        s, _ = fit_predict_scores(xgboost_model, train_rows[cols].to_numpy(), train_rows.label.to_numpy(),
                                  test[cols].to_numpy(), **p)
        ev, pl = player_eval(test, s, "mean")
        rnd = roc_auc_score(test.label, s)
        return ev, rnd

    # P1 — rastgele round bölme: aynı oyuncunun round'ları hem eğitimde hem testte (sızıntı)
    skf = StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.SEED)
    cv = []
    for tr, te in skf.split(dev, dev.label):
        s, _ = fit_predict_scores(xgboost_model, dev.loc[tr, cols].to_numpy(), dev.loc[tr, "label"].to_numpy(),
                                  dev.loc[te, cols].to_numpy(), **p)
        cv.append(roc_auc_score(dev.loc[te, "label"], s))
    ev, rnd = test_views(dev)
    rows.append({"duzen": "Rastgele round bölme (aynı oyuncu iki tarafta)", "olcut": "round ROC-AUC",
                 "cv_tahmini": np.mean(cv), "test_ayni_olcut": rnd,
                 "test_capraz": ev["cross_auc"], "test_mac_ici": ev["within_auc"], "test_dengeli": ev["balanced_auc"]})

    # P2 — pilot v1 düzeni: maç gruplu ama yalnız temiz etiketler, yalnız çapraz AUC
    dclean = dev[dev.eval_ok].reset_index(drop=True)
    cv = []
    for tr, te in cv_splits(dclean.label.to_numpy(), dclean.match_id.to_numpy()):
        s, _ = fit_predict_scores(xgboost_model, dclean.loc[tr, cols].to_numpy(), dclean.loc[tr, "label"].to_numpy(),
                                  dclean.loc[te, cols].to_numpy(), **p)
        e, _ = player_eval(dclean.loc[te].reset_index(drop=True), s, "mean")
        cv.append(e["cross_auc"])
    ev, rnd = test_views(dclean)
    rows.append({"duzen": "Maç gruplu, yalnız temiz etiket, yalnız çapraz AUC (pilot v1)", "olcut": "çapraz AUC",
                 "cv_tahmini": np.mean(cv), "test_ayni_olcut": ev["cross_auc"],
                 "test_capraz": ev["cross_auc"], "test_mac_ici": ev["within_auc"], "test_dengeli": ev["balanced_auc"]})

    # P3 — bizim düzen: maç gruplu, tüm oyuncular, dengeli AUC
    cv = []
    for tr, te in cv_splits(dev.label.to_numpy(), dev.match_id.to_numpy()):
        s, _ = fit_predict_scores(xgboost_model, dev.loc[tr, cols].to_numpy(), dev.loc[tr, "label"].to_numpy(),
                                  dev.loc[te, cols].to_numpy(), **p)
        e, _ = player_eval(dev.loc[te].reset_index(drop=True), s, "mean")
        cv.append(e["balanced_auc"])
    ev, rnd = test_views(dev)
    rows.append({"duzen": "Maç gruplu, tüm oyuncular, dengeli AUC (bu çalışma)", "olcut": "dengeli AUC",
                 "cv_tahmini": np.mean(cv), "test_ayni_olcut": ev["balanced_auc"],
                 "test_capraz": ev["cross_auc"], "test_mac_ici": ev["within_auc"], "test_dengeli": ev["balanced_auc"]})
    t = pd.DataFrame(rows)
    t["iyimserlik"] = t.cv_tahmini - t.test_ayni_olcut
    t.round(4).to_csv(M / "robust_pitfalls.csv", index=False)
    lg.info(f"T1 Değerlendirme tuzakları (XGBoost):\n{t.round(3).to_string(index=False)}")
    return t


# ---------------------------------------------------------------- T2
def paired_bootstrap(df, cols, params, how, lg):
    from .models.registry import MODELS
    dev = df[df.split == "dev"].reset_index(drop=True)
    test = df[df.split == "test"].reset_index(drop=True)
    mh = test.groupby(KEY)["match_has_cheater"].first().reset_index()
    ps = player_stats(test).merge(mh, on=KEY)
    rule = ps[KEY + ["label", "match_has_cheater"]].assign(score=ps.kd.fillna(0))
    scores = {"K/D kuralı": rule}
    for m in MODELS:
        if not m.SUPERVISED:
            continue
        s, _ = fit_predict_scores(m, dev[cols].to_numpy(), dev.label.to_numpy(), test[cols].to_numpy(), **params[m.NAME])
        scores[m.NAME] = aggregate(test, s, how).merge(mh, on=KEY)
    rng = np.random.RandomState(config.SEED)
    matches = test.match_id.unique()
    by = {n: {mid: d for mid, d in pl.groupby("match_id")} for n, pl in scores.items()}
    boot = {n: [] for n in scores}
    for _ in range(config.BOOTSTRAP_N):
        pick = rng.choice(matches, len(matches), replace=True)
        for n in scores:
            boot[n].append(_views(pd.concat([by[n][mid] for mid in pick]))["balanced"])
    base = np.array(boot["K/D kuralı"])
    rows = []
    for n in scores:
        if n == "K/D kuralı":
            continue
        d = np.array(boot[n]) - base
        rows.append({"model": n, "dengeli_auc": _views(scores[n])["balanced"],
                     "kd_dengeli_auc": _views(rule)["balanced"], "fark": float(np.nanmean(d)),
                     "fark_ci_alt": float(np.nanpercentile(d, 2.5)), "fark_ci_ust": float(np.nanpercentile(d, 97.5)),
                     "p_model_daha_iyi": float(np.nanmean(d > 0))})
    t = pd.DataFrame(rows)
    t.round(4).to_csv(M / "robust_vs_kd.csv", index=False)
    lg.info(f"T2 Model − K/D kuralı, test dengeli AUC, maç düzeyi eşleştirilmiş bootstrap ({config.BOOTSTRAP_N}):\n"
            f"{t.round(3).to_string(index=False)}")
    return t


# ---------------------------------------------------------------- T3
def feature_inventory(df, lg):
    from .round_features import FEATURE_DESCRIPTIONS, feature_list
    pre = json.loads((config.PROCESSED_DIR / "preprocess_info.json").read_text(encoding="utf-8"))
    sel = json.loads((config.PROCESSED_DIR / "selected_features.json").read_text(encoding="utf-8"))
    uni = pd.read_csv(M / "feature_univariate.csv").set_index("feature")
    dev = df[(df.split == "dev") & df.train_ok]
    red = {}
    for a, b, r in sel["redundant_pairs"]:
        red.setdefault(b, f"{a} ile ρ={r:.2f}")
    rank = sel["full_ranking_non_redundant"]
    geo = {"xhair_vis_err_median", "xhair_hidden_err_median", "hidden_track_ratio", "prefire_err_median",
           "time_to_target_median", "prehit_err_median"}
    # oyuncu düzeyinde (round'lar birleşince) eksik oranı ve AUC: elenen geometrik feature'larda kayıp sinyal var mı?
    pl = dev.groupby(KEY).agg(label=("label", "first"), **{f: (f, "median") for f in geo})
    rows = []
    for f in feature_list("raw"):
        if f in sel["selected_features"]:
            st = f"seçildi (sıra {rank.index(f) + 1})"
        elif f in pre["dropped_high_missing"]:
            st = "elendi: eksik > %50"
        elif f in red:
            st = f"elendi: gereksiz ({red[f]})"
        elif f in rank:
            st = f"seçilmedi (sıra {rank.index(f) + 1})"
        else:
            st = "elendi: diğer"
        r = {"feature": f, "aciklama": FEATURE_DESCRIPTIONS.get(f, ""), "nisangah": f in geo, "durum": st,
             "round_eksik": float(dev[f].isna().mean()),
             "round_auc": float(uni.loc[f, "auc"]) if f in uni.index else np.nan}
        if f in geo:
            v = pl[[f, "label"]].dropna()
            r["oyuncu_eksik"] = float(pl[f].isna().mean())
            r["oyuncu_auc"] = float(roc_auc_score(v.label, v[f])) if v.label.nunique() == 2 else np.nan
        rows.append(r)
    t = pd.DataFrame(rows)
    t.round(4).to_csv(M / "robust_feature_inventory.csv", index=False)
    lg.info(f"T3 Nişangah feature'ları envanteri:\n"
            f"{t[t.nisangah].drop(columns=['aciklama', 'nisangah']).round(3).to_string(index=False)}")
    lg.info(f"T3 Durum özeti: {t.durum.str.split(':| \\(').str[0].value_counts().to_dict()}")
    return t


# ---------------------------------------------------------------- T4
def quality_leak(lg):
    raw = pd.read_csv(config.PROCESSED_DIR / "player_round_features.csv.gz", usecols=["match_id", "shots", "kills"])
    split = json.loads((config.PROCESSED_DIR / "split.json").read_text(encoding="utf-8"))
    test = set(split["test"])
    g = raw.groupby("match_id")[["shots", "kills"]].sum()
    g["spk"] = g.shots / g.kills.clip(lower=1)
    g["set"] = np.where(g.index.isin(test), "test", "dev")
    g["tur"] = np.where(g.index.str.startswith("wi"), "hileci maçı", "temiz maç")
    rows = []
    for thr in [2.0, 2.5, 3.0, 3.5, 4.0]:
        low = g[g.spk < thr]
        rows.append({"esik": thr, "dev_cikan": int((low.set == "dev").sum()), "dev_toplam": int((g.set == "dev").sum()),
                     "test_cikan": int((low.set == "test").sum()), "test_toplam": int((g.set == "test").sum()),
                     "hileci_maci": int((low.tur == "hileci maçı").sum()), "temiz_mac": int((low.tur == "temiz maç").sum())})
    t = pd.DataFrame(rows)
    t["dev_oran"] = t.dev_cikan / t.dev_toplam
    t["test_oran"] = t.test_cikan / t.test_toplam
    t.round(3).to_csv(M / "robust_quality_threshold.csv", index=False)
    q = g.groupby("set").spk.describe(percentiles=[0.1, 0.25, 0.5]).round(2)
    lg.info(f"T4 Kalite eşiği duyarlılığı (dev ve test eşit oranda etkileniyor mu?):\n{t.round(3).to_string(index=False)}\n"
            f"Lobi kill başına atış dağılımı:\n{q.to_string()}")
    return t


# ---------------------------------------------------------------- T5
def representativeness(df, lg):
    rows = []
    mf = config.PROCESSED_DIR / "sample_manifest.json"          # repoda olan kopya
    if not mf.exists():
        mf = config.RAW_DIR / "sample_manifest.json"
    man = json.loads(mf.read_text(encoding="utf-8"))
    for folder, tag in [("with_cheater_present", "wi"), ("no_cheater_present", "no")]:
        r = {"klasor": folder}
        try:
            with urllib.request.urlopen(f"{config.HF_API_TREE}/{folder}", timeout=60) as resp:
                items = json.loads(resp.read())
            sz = pd.Series({it["path"].split("/")[-1].split(".")[0]: it["size"] / 2 ** 20
                            for it in items if it["path"].endswith(".parquet")})
            r.update(toplam=len(sz), boyut_filtresi=int((sz <= config.MAX_PARQUET_MB).sum()),
                     medyan_mb_tum=float(sz.median()),
                     medyan_mb_ornek=float(sz[sz.index.isin(man[folder])].median()))
        except Exception as e:  # ağ yoksa tabloyu yine de üret
            lg.warning(f"HF listesi alınamadı ({e}); toplam sütunları boş")
        r["indirilen"] = len(man[folder])
        sub = df[df.match_id.str.startswith(tag)]
        r["analizde"] = sub.match_id.nunique()
        r["analizde_test"] = sub[sub.split == "test"].match_id.nunique()
        r["medyan_round"] = float(sub.groupby("match_id")["round"].nunique().median())
        rows.append(r)
    t = pd.DataFrame(rows)
    t.round(2).to_csv(M / "robust_sample.csv", index=False)
    lg.info(f"T5 Örneklem temsiliyeti:\n{t.round(1).to_string(index=False)}")
    return t


# ---------------------------------------------------------------- T6
def match_dependence(df, cols, params, lg):
    dev = df[df.split == "dev"]
    hon = dev[dev.label == 0]
    rows = []
    for f in cols:
        v = hon[[f, "match_id"]].dropna()
        tot = v[f].var()
        between = v.groupby("match_id")[f].transform("mean").var()
        grp = {"hileci": dev[dev.label == 1][f].mean(),
               "hileci_maci_durust": dev[(dev.label == 0) & (dev.match_has_cheater == 1)][f].mean(),
               "temiz_mac": dev[dev.match_has_cheater == 0][f].mean()}
        rows.append({"feature": f, "mac_arasi_varyans_payi": between / tot if tot > 0 else np.nan, **grp})
    t = pd.DataFrame(rows).sort_values("mac_arasi_varyans_payi", ascending=False)
    t.round(4).to_csv(M / "robust_match_icc.csv", index=False)
    lg.info(f"T6 Dürüst oyuncularda varyansın maçlar arası payı (yüksek = feature maç koşullarına bağlı):\n"
            f"{t.round(3).to_string(index=False)}")

    # havada süre ablasyonu: dev 5-fold gruplu CV, XGBoost, dengeli AUC
    devr = dev.reset_index(drop=True)
    res = {}
    for name, cs in [("tüm 10 feature", cols), ("airborne_ratio olmadan", [c for c in cols if c != "airborne_ratio"])]:
        vals = []
        for tr, te in cv_splits(devr.label.to_numpy(), devr.match_id.to_numpy()):
            s, _ = fit_predict_scores(xgboost_model, devr.loc[tr, cs].to_numpy(), devr.loc[tr, "label"].to_numpy(),
                                      devr.loc[te, cs].to_numpy(), **params["XGBoost"])
            vals.append(player_eval(devr.loc[te].reset_index(drop=True), s, "mean")[0])
        v = pd.DataFrame(vals)
        res[name] = {"dengeli": v.balanced_auc.mean(), "capraz": v.cross_auc.mean(), "mac_ici": v.within_auc.mean(),
                     "kisayol": v.honest_match_type_auc.mean()}
    a = pd.DataFrame(res).T
    a.round(4).to_csv(M / "robust_airborne_ablation.csv")
    lg.info(f"T6b airborne_ratio ablasyonu (dev 5-fold, XGBoost):\n{a.round(3).to_string()}")
    return t, a


# ---------------------------------------------------------------- T7
CUM_FEATS = ["prefire_err_median", "time_to_target_median", "xhair_vis_err_median", "prehit_err_median"]


def add_cumulative(df: pd.DataFrame) -> pd.DataFrame:
    """Round'da çoğu zaman eksik kalan nişangah ölçüleri için birikimli medyan: oyuncunun o maçta
    BU round'a kadar (dahil) gözlenen değerlerin medyanı. Gelecek round'u kullanmaz (nedensel)."""
    df = df.sort_values(KEY + ["round"]).copy()
    for f in CUM_FEATS:
        df[f"cum_{f}"] = df.groupby(KEY)[f].transform(lambda s: s.expanding().median())
    return df.sort_index()


def recovered_features(df, cols, params, lg):
    """Elenen nişangah feature'larını birikimli medyanla geri kazanmak dev CV'de işe yarıyor mu?
    Test seti zaten açıldığı için bu deney yalnız dev'de değerlendirilir (ana sonucu değiştirmez)."""
    dev = add_cumulative(df[df.split == "dev"]).reset_index(drop=True)
    cum = [f"cum_{f}" for f in CUM_FEATS]
    miss = {c: float(dev[c].isna().mean()) for c in cum}
    res = {}
    for name, cs in [("seçilen 10 feature", cols), ("+ 4 birikimli nişangah feature'ı", cols + cum)]:
        vals = []
        for rep in range(3):
            for tr, te in cv_splits(dev.label.to_numpy(), dev.match_id.to_numpy(), seed=config.SEED + rep):
                s, _ = fit_predict_scores(xgboost_model, dev.loc[tr, cs].to_numpy(), dev.loc[tr, "label"].to_numpy(),
                                          dev.loc[te, cs].to_numpy(), **params["XGBoost"])
                vals.append(player_eval(dev.loc[te].reset_index(drop=True), s, "mean")[0])
        v = pd.DataFrame(vals)
        res[name] = {"dengeli": v.balanced_auc.mean(), "dengeli_std": v.balanced_auc.std(), "capraz": v.cross_auc.mean(),
                     "mac_ici": v.within_auc.mean(), "kisayol": v.honest_match_type_auc.mean()}
    t = pd.DataFrame(res).T
    t.round(4).to_csv(M / "robust_cumulative_xhair.csv")
    lg.info(f"T7 Birikimli nişangah feature'ları (dev 3x5 gruplu CV, XGBoost). Round eksik oranları: "
            f"{ {k: round(v, 3) for k, v in miss.items()} }\n{t.round(3).to_string()}")
    return t


def run(lg):
    sel = json.loads((config.PROCESSED_DIR / "selected_features.json").read_text(encoding="utf-8"))
    params = json.loads((config.PROCESSED_DIR / "model_params.json").read_text(encoding="utf-8"))
    dec = json.loads((config.PROCESSED_DIR / "decision.json").read_text(encoding="utf-8"))
    cols = sel["selected_features"]
    df = load()
    t1 = pitfalls(df, cols, params, lg)
    t2 = paired_bootstrap(df, cols, params, dec["aggregator"], lg)
    feature_inventory(df, lg)
    quality_leak(lg)
    representativeness(df, lg)
    _, ab = match_dependence(df, cols, params, lg)
    t7 = recovered_features(df, cols, params, lg)
    record("robustness", {"pitfalls": t1.round(4).to_dict("records"), "vs_kd": t2.round(4).to_dict("records"),
                          "airborne_ablation": ab.round(4).to_dict(),
                          "cumulative_xhair": t7.round(4).to_dict()})
    remember("Adım 9 — Sağlamlık analizleri",
             "T1 tuzaklar: " + "; ".join(f"{r.duzen}: CV {r.cv_tahmini:.3f} → test {r.test_ayni_olcut:.3f}" for r in t1.itertuples())
             + " | T2 model−K/D: " + "; ".join(f"{r.model} {r.fark:+.3f} [{r.fark_ci_alt:+.3f}, {r.fark_ci_ust:+.3f}]"
                                              for r in t2.itertuples()))
