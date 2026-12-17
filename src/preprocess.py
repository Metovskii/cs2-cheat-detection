"""ADIM 4 — Etiket stratejisi, temizlik ve normalizasyon (oyuncu-round verisi).

Feature eleme kararları (eksik oranı, yarı-sabitlik) YALNIZCA dev verisiyle verilir.
Modeller eğitilirken normalizasyon her fold'da train'e fit edilir (src/pipeline_utils.py);
buradaki normalize CSV keşif/görselleştirme ve ekip arkadaşlarının hızlı denemeleri içindir.
"""
import json

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import PowerTransformer

from . import config
from .logger import record, remember
from .round_features import add_relative, feature_list

META = ["match_id", "folder", "steamid", "round", "map", "avg_rank", "label", "match_has_cheater", "split",
        "train_ok", "eval_ok"]


def low_quality_matches(df: pd.DataFrame) -> list:
    """Atış olayları eksik loglanmış maçlar (lobi kill başına atış < eşik)."""
    g = df.groupby("match_id")[["shots", "kills"]].sum()
    spk = g["shots"] / g["kills"].clip(lower=1)
    return spk[spk < config.MIN_LOBBY_SHOTS_PER_KILL].index.tolist()


def apply_label_strategy(df: pd.DataFrame, strategy: str) -> pd.DataFrame:
    n_r = df.groupby("match_id")["round"].nunique()
    df = df[df["match_id"].isin(n_r[n_r >= config.MIN_ROUNDS].index)]
    df = df[~df["match_id"].isin(low_quality_matches(df))]
    if strategy == "clean_matches":
        # hileci maçlarında işaretlenmemiş oyuncuları çıkar (etiket kesinliği %55.6)
        return df[(df["label"] == 1) | (df["match_has_cheater"] == 0)].reset_index(drop=True)
    if strategy == "all":
        return df.reset_index(drop=True)
    raise ValueError(strategy)


def quasi_constant(df: pd.DataFrame, cols, thr=0.95):
    out = {}
    for c in cols:
        top = df[c].round(6).value_counts(normalize=True, dropna=True)
        if len(top) and top.iloc[0] > thr:
            out[c] = float(top.iloc[0])
    return out


def load(strategy=None, with_split=True) -> pd.DataFrame:
    """TÜM oyuncuları döndürür (MIN_ROUNDS filtresi sonrası) ve iki bayrak ekler:
    - train_ok: seçilen etiket stratejisine göre eğitimde kullanılabilir satır
    - eval_ok : birincil (çapraz) değerlendirme tanımı — hileci veya temiz-maç oyuncusu
    """
    df = pd.read_csv(config.PROCESSED_DIR / "player_round_features.csv.gz")
    if not any(c.startswith("rel_") for c in df.columns):
        df = add_relative(df)
    df = apply_label_strategy(df, "all")
    strat = strategy or config.design()["strategy"]
    df["eval_ok"] = (df["label"] == 1) | (df["match_has_cheater"] == 0)
    df["train_ok"] = df["eval_ok"] if strat == "clean_matches" else True
    if with_split:
        split = json.loads((config.PROCESSED_DIR / "split.json").read_text(encoding="utf-8"))
        test = set(split["test"])
        df["split"] = df["match_id"].map(lambda m: "test" if m in test else "dev")
    return df


def run(lg):
    raw = pd.read_csv(config.PROCESSED_DIR / "player_round_features.csv.gz")
    feats = feature_list()
    lg.info(f"Feature seti: {config.design()['feature_mode']} ({len(feats)} aday)")
    n_r = raw.groupby("match_id")["round"].nunique()
    short = n_r[n_r < config.MIN_ROUNDS].index.tolist()
    lg.info(f"Ham: {len(raw)} oyuncu-round; {config.MIN_ROUNDS} round'dan kısa maçlar çıkarıldı: {short}")
    lq = low_quality_matches(raw)
    lg.info(f"Veri kalitesi: lobi kill başına atış < {config.MIN_LOBBY_SHOTS_PER_KILL} olan {len(lq)} maç çıkarıldı "
            f"({sum(m.startswith('wi') for m in lq)} hileci maçı, {sum(m.startswith('no') for m in lq)} temiz): {lq}")
    dsg = config.design()
    lg.info(f"Tasarım: strateji={dsg['strategy']}, feature seti={dsg['feature_mode']}")
    data = load()
    dev = data[(data.split == "dev") & data.train_ok]
    for s in ("dev", "test"):
        d = data[(data.split == s) & data.train_ok]
        pm = d.groupby(["match_id", "steamid"])["label"].first()
        lg.info(f"[{s}] {len(d)} oyuncu-round ({int(d.label.sum())} pozitif), {len(pm)} oyuncu-maç "
                f"({int(pm.sum())} hileci), {d.match_id.nunique()} maç")

    miss = dev[feats].isna().mean()
    high_miss = miss[miss > 0.5].round(3).to_dict()
    qc = quasi_constant(dev, feats)
    drop = sorted(set(high_miss) | set(qc))
    keep = [c for c in feats if c not in drop]
    lg.info(f"Dev'de eksik oranı >%50 → atıldı: {high_miss}")
    lg.info(f"Dev'de yarı-sabit (tek değer >%95) → atıldı: {qc}")
    skew = dev[keep].skew().round(2)
    lg.info(f"|skew|>1 olan {int((skew.abs() > 1).sum())}/{len(keep)} feature → Yeo-Johnson + z-score")

    imp = SimpleImputer(strategy="median").fit(dev[keep])
    pt = PowerTransformer(method="yeo-johnson", standardize=True).fit(imp.transform(dev[keep]))
    norm = pd.concat([data[META].reset_index(drop=True),
                      pd.DataFrame(pt.transform(imp.transform(data[keep])), columns=keep)], axis=1)
    data.to_csv(config.PROCESSED_DIR / "dataset_clean.csv.gz", index=False)
    norm.to_csv(config.PROCESSED_DIR / "dataset_normalized.csv.gz", index=False)
    (config.PROCESSED_DIR / "preprocess_info.json").write_text(json.dumps({
        **config.design(), "kept_features": keep, "dropped_high_missing": high_miss,
        "dropped_quasi_constant": qc, "skewness": skew.to_dict(), "short_matches_removed": short,
        "normalization": "median imputation + Yeo-Johnson + z-score (dev'e fit)",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    record("preprocess", {"n": len(data), "kept": len(keep), "dropped": drop})
    remember("Faz 2 / Adım 4 — Temizlik ve normalizasyon",
             f"Tasarım {config.design()}; dev {len(dev)} / test {int((data.split == 'test').sum())} "
             f"oyuncu-round. Dev'e göre atılan: yüksek eksik {list(high_miss)}, yarı-sabit {list(qc)}. "
             f"Kalan {len(keep)} feature. Round düzeyinde kill'e bağlı oranlar çoğu round'da tanımsız "
             f"(oyuncu kill almamış) → eksiklik bilgisi sayı feature'larında (kills, gun_hits...) korunuyor.")
