"""ADIM 11 — Dış doğrulama: hiç kullanılmamış YENİ maçlarda donmuş modelin tek seferlik ölçümü.

Neden: dokunulmamış test seti yalnız 29 maç ve örneklem ≤45 MB dosyalara (kısa maçlara) kayık.
Burada:
- Örneklemde OLMAYAN maçlardan seed'li yeni bir set seçilir; boyut sınırı 45 MB yerine EXTERNAL_MAX_MB.
  Böylece uzun maçlar da girer ve "kısa maç kayıklığı" doğrudan sınanır.
- Model, eşik, feature'lar, birleştirme ve kural yönleri dev'de donduruldu; burada hiçbir şey seçilmez.
- Sonuç boyut grubuna göre (≤45 MB / >45 MB) ayrıca raporlanır.
Ham veri yoksa: data/processed/external_round_features.csv.gz (repoda) üzerinden yalnız değerlendirme yapılır.
"""
import json
import random

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config
from .download import _fetch, _list_folder
from .logger import record, remember

EXT_DIR = config.RAW_DIR / "external"
EXT_FEATS = config.PROCESSED_DIR / "external_round_features.csv.gz"
EXT_MANIFEST = config.PROCESSED_DIR / "external_manifest.json"


def download(lg):
    if EXT_MANIFEST.exists():
        man = json.loads(EXT_MANIFEST.read_text(encoding="utf-8"))
    else:
        used = json.loads((config.PROCESSED_DIR / "sample_manifest.json").read_text(encoding="utf-8"))
        rng = random.Random(config.EXTERNAL_SEED)
        man = {"max_mb": config.EXTERNAL_MAX_MB, "seed": config.EXTERNAL_SEED, "matches": {}, "size_mb": {}}
        for folder in ("with_cheater_present", "no_cheater_present"):
            sizes = _list_folder(folder)
            ids = sorted({p.split("/")[-1].split(".")[0] for p in sizes if p.endswith(".parquet")}, key=int)
            mb = {i: sizes[f"{folder}/{i}.parquet"] / 2 ** 20 for i in ids}
            cand = [i for i in ids if i not in set(used[folder]) and mb[i] <= config.EXTERNAL_MAX_MB]
            rng.shuffle(cand)
            pick = sorted(cand[:config.EXTERNAL_N_PER_FOLDER], key=int)
            man["matches"][folder] = pick
            man["size_mb"][folder] = {i: round(mb[i], 1) for i in pick}
            lg.info(f"{folder}: kullanılmamış ve ≤{config.EXTERNAL_MAX_MB} MB aday {len(cand)}, seçilen {len(pick)} "
                    f"(>45 MB olan: {sum(mb[i] > config.MAX_PARQUET_MB for i in pick)})")
        EXT_MANIFEST.write_text(json.dumps(man, indent=1), encoding="utf-8")
    for folder, ids in man["matches"].items():
        for i in ids:
            for ext in ("parquet", "json"):
                _fetch(f"{folder}/{i}.{ext}", EXT_DIR / folder / f"{i}.{ext}")
        lg.info(f"{folder}: {len(ids)} maç hazır")
    return man


def extract(man, lg):
    from concurrent.futures import ProcessPoolExecutor
    from .round_features import _safe_extract, add_relative
    jobs = [(EXT_DIR / f / f"{m}.parquet", EXT_DIR / f / f"{m}.json", f, m)
            for f, ids in man["matches"].items() for m in ids]
    rows = []
    with ProcessPoolExecutor(max_workers=config.EXTERNAL_WORKERS) as ex:
        for job, r in zip(jobs, ex.map(_safe_extract, jobs)):
            if r is None:
                lg.warning(f"{job[2]}/{job[3]}: çıkarım hatası, atlandı")
                continue
            lg.info(f"{job[2]}/{job[3]}: {len(r)} oyuncu-round")
            rows.extend(r)
    out = add_relative(pd.DataFrame(rows))
    out.to_csv(EXT_FEATS, index=False)
    return out


def _views(pl):
    def auc(a, b):
        return roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]) if len(a) and len(b) else np.nan
    ch = pl[pl.label == 1].score.to_numpy()
    cl = pl[pl.match_has_cheater == 0].score.to_numpy()
    ho = pl[(pl.match_has_cheater == 1) & (pl.label == 0)].score.to_numpy()
    c, w = auc(ch, cl), auc(ch, ho)
    return {"capraz": c, "mac_ici": w, "dengeli": float(np.nanmean([c, w]))}


def _op(pl, thr):
    """Çalışma noktası: işaretlenen = skor ≥ eşik. FPR temiz-maç oyuncularında."""
    f = pl.score >= thr
    ch, cl = pl.label == 1, pl.match_has_cheater == 0
    return {"recall": float(f[ch].mean()), "fpr_temiz": float(f[cl].mean()),
            "precision_capraz": float((f & ch).sum() / max((f & (ch | cl)).sum(), 1))}


def evaluate(ext, lg):
    from .final_test import player_stats
    from .models.registry import MODELS
    from .pipeline_utils import KEY, aggregate, fit_predict_scores
    from .preprocess import apply_label_strategy, load
    P = config.PROCESSED_DIR
    sel = json.loads((P / "selected_features.json").read_text(encoding="utf-8"))
    params = json.loads((P / "model_params.json").read_text(encoding="utf-8"))
    dec = json.loads((P / "decision.json").read_text(encoding="utf-8"))
    ops = json.loads((P / "operating_points.json").read_text(encoding="utf-8")) if (P / "operating_points.json").exists() else {}
    man = json.loads(EXT_MANIFEST.read_text(encoding="utf-8"))
    cols, how = sel["selected_features"], dec["aggregator"]

    n0 = ext.match_id.nunique()
    ext = apply_label_strategy(ext, "all")      # aynı kalite + min round filtresi
    lg.info(f"Dış set: {n0} maç → filtre sonrası {ext.match_id.nunique()} maç, "
            f"{ext.groupby(KEY).ngroups} oyuncu-maç ({int(ext.groupby(KEY).label.first().sum())} hileci)")
    size = {f"{'wi' if f.startswith('with') else 'no'}_{i}": mb for f, d in man["size_mb"].items() for i, mb in d.items()}

    df = load()
    dev = df[(df.split == "dev") & df.train_ok].reset_index(drop=True)
    mh = ext.groupby(KEY)["match_has_cheater"].first().reset_index()
    scored = {}
    for m in MODELS:
        s, _ = fit_predict_scores(m, dev[cols].to_numpy(), dev.label.to_numpy(), ext[cols].to_numpy(), **params[m.NAME])
        scored[m.NAME] = aggregate(ext, s, how).merge(mh, on=KEY)
    psd, pse = player_stats(dev), player_stats(ext).merge(mh, on=KEY)
    sign = 1 if roc_auc_score(psd.label, psd.kd.fillna(0)) >= 0.5 else -1
    scored["Kural: K/D"] = pse[KEY + ["label", "match_has_cheater"]].assign(score=sign * pse.kd.fillna(0))

    rows = []
    for n, pl in scored.items():
        pl = pl.assign(mb=pl.match_id.map(size))
        r = {"yontem": n, **_views(pl), "n_oyuncu": len(pl)}
        for grp, sub in [("kisa_le45", pl[pl.mb <= config.MAX_PARQUET_MB]), ("uzun_gt45", pl[pl.mb > config.MAX_PARQUET_MB])]:
            v = _views(sub)
            r[f"dengeli_{grp}"] = v["dengeli"]
            r[f"n_mac_{grp}"] = sub.match_id.nunique()
        if n in dec["thresholds"]:
            r.update({f"maxF1_{k}": v for k, v in _op(pl, dec["thresholds"][n]).items()})
        if n in ops:
            r.update({f"fpr10_{k}": v for k, v in _op(pl, ops[n]).items()})
        rows.append(r)
    t = pd.DataFrame(rows)
    t.round(4).to_csv(config.METRICS_DIR / "external_results.csv", index=False)
    lg.info(f"DIŞ DOĞRULAMA (donmuş modeller, yeni maçlar):\n{t.round(3).to_string(index=False)}")

    # model − K/D farkı, maç düzeyi eşleştirilmiş bootstrap
    rng = np.random.RandomState(config.SEED)
    matches = ext.match_id.unique()
    by = {n: {mid: d for mid, d in pl.groupby("match_id")} for n, pl in scored.items()}
    boot = {n: [] for n in scored}
    for _ in range(config.BOOTSTRAP_N):
        pick = rng.choice(matches, len(matches), replace=True)
        for n in scored:
            boot[n].append(_views(pd.concat([by[n][mid] for mid in pick if mid in by[n]]))["dengeli"])
    base = np.array(boot["Kural: K/D"])
    diff = []
    for n in scored:
        if n == "Kural: K/D":
            continue
        d = np.array(boot[n]) - base
        diff.append({"model": n, "fark": float(np.nanmean(d)), "ci_alt": float(np.nanpercentile(d, 2.5)),
                     "ci_ust": float(np.nanpercentile(d, 97.5)), "p_model_daha_iyi": float(np.nanmean(d > 0))})
    diff = pd.DataFrame(diff)
    diff.round(4).to_csv(config.METRICS_DIR / "external_vs_kd.csv", index=False)
    lg.info(f"DIŞ DOĞRULAMA model − K/D (dengeli AUC, eşleştirilmiş bootstrap):\n{diff.round(3).to_string(index=False)}")
    record("external", {"results": t.round(4).to_dict("records"), "vs_kd": diff.round(4).to_dict("records")})
    remember("Adım 11 — Dış doğrulama",
             f"{ext.match_id.nunique()} yeni maç (≤{man['max_mb']} MB, seed {man['seed']}). Dengeli AUC: "
             + ", ".join(f"{r.yontem} {r.dengeli:.3f}" for r in t.itertuples())
             + " | model−K/D: " + "; ".join(f"{r.model} {r.fark:+.3f} [{r.ci_alt:+.3f}, {r.ci_ust:+.3f}]" for r in diff.itertuples()))
    return t, diff


def run(lg):
    if EXT_FEATS.exists():
        ext = pd.read_csv(EXT_FEATS)
        lg.info(f"Dış set özellikleri hazır: {EXT_FEATS.name} ({ext.match_id.nunique()} maç)")
    else:
        man = download(lg)
        ext = extract(man, lg)
    evaluate(ext, lg)
