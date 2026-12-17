"""ADIM 10 — Tüm sonuçları tek Markdown raporda topla (outputs/REPORT.md)."""
import json

import pandas as pd

from . import config
from .logger import record, remember
from .preprocess import load, low_quality_matches


def _table(df: pd.DataFrame, floatfmt="{:.3f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def export_demo(lg):
    """Demo dashboard için düz tablolar: outputs/demo/{players,rounds,models}.csv"""
    d = json.loads((config.ROOT / "outputs" / "demo_data.json").read_text(encoding="utf-8"))
    out = config.ROOT / "outputs" / "demo"
    out.mkdir(parents=True, exist_ok=True)
    labels = {"TP": "Hileci, yakalandı", "FN": "Hileci, kaçırıldı", "FP": "Dürüst, yanlış alarm",
              "TN": "Dürüst, temiz", "ETIKETSIZ_SUPHELI": "Etiketsiz, şüpheli", "ETIKETSIZ_TEMIZ": "Etiketsiz, temiz"}
    pr, rr = [], []
    for m in d["matches"]:
        mlabel = f"{m['map']} · {m['match_id']} · {'hileci var' if m['has_cheater'] else 'hilecisiz'}"
        for p in m["players"]:
            row = {"match": mlabel, "match_id": m["match_id"], "map": m["map"], "player": p["player"],
                   "vac_banned": p["label"], "score": p["score"], "flagged": p["flagged"],
                   "outcome": labels.get(p["type"], p["type"]), "rounds": len(p["rounds"]), **p["stats"]}
            for i, r in enumerate(p["reasons"][:3], 1):
                row[f"reason{i}"] = r["desc"]
                row[f"reason{i}_contrib"] = r["contrib"]
            pr.append(row)
            for rn, sc in p["rounds"].items():
                rr.append({"match": mlabel, "player": p["player"], "round": int(rn), "round_score": sc})
    pd.DataFrame(pr).to_csv(out / "players.csv", index=False)
    pd.DataFrame(rr).to_csv(out / "rounds.csv", index=False)
    t = pd.read_csv(config.METRICS_DIR / "test_results.csv")
    t = t[["yontem", "tur", "dengeli_auc", "roc_auc", "pr_auc", "mac_ici_auc", "f1", "precision", "recall", "fpr"]]
    t.columns = ["method", "kind", "balanced_auc", "cross_roc_auc", "cross_pr_auc", "within_auc", "f1", "precision",
                 "recall", "fpr"]
    t.round(4).to_csv(out / "models.csv", index=False)
    lg.info(f"Demo tabloları: outputs/demo/ ({len(pr)} oyuncu, {len(rr)} oyuncu-round), eşik={d['threshold']:.4f}")


def robustness_md() -> str:
    M = config.METRICS_DIR
    if not (M / "robust_pitfalls.csv").exists():
        return "## 6. Sağlamlık analizleri\n*(`--steps robustness` çalıştırılmadı)*"
    rd = lambda f: pd.read_csv(M / f)
    t1 = rd("robust_pitfalls.csv")
    t1 = t1[["duzen", "olcut", "cv_tahmini", "test_ayni_olcut", "iyimserlik", "test_mac_ici", "test_dengeli"]]
    t1.columns = ["Değerlendirme düzeni", "Ölçüt", "CV tahmini", "Test (aynı ölçüt)", "İyimserlik", "Test maç-içi", "Test dengeli"]
    t2 = rd("robust_vs_kd.csv")
    t2 = pd.DataFrame({"Model": t2.model, "Dengeli AUC": t2.dengeli_auc, "K/D kuralı": t2.kd_dengeli_auc,
                       "Fark": t2.fark, "%95 GA": [f"[{a:+.3f}, {b:+.3f}]" for a, b in zip(t2.fark_ci_alt, t2.fark_ci_ust)],
                       "P(model > K/D)": t2.p_model_daha_iyi})
    t3 = rd("robust_feature_inventory.csv")
    t3g = t3[t3.nisangah][["feature", "durum", "round_eksik", "round_auc", "oyuncu_eksik", "oyuncu_auc"]]
    t3g.columns = ["Feature", "Durum", "Round eksik", "Round AUC", "Oyuncu eksik", "Oyuncu AUC"]
    t3a = t3[["feature", "durum", "round_eksik", "round_auc"]]
    t3a.columns = ["Feature", "Durum", "Round eksik oranı", "Round AUC"]
    t4 = rd("robust_quality_threshold.csv")
    t4 = pd.DataFrame({"Eşik (atış/kill)": t4.esik, "Dev'den çıkan": [f"{a}/{b} (%{100 * a / b:.0f})" for a, b in zip(t4.dev_cikan, t4.dev_toplam)],
                       "Test'ten çıkan": [f"{a}/{b} (%{100 * a / b:.0f})" for a, b in zip(t4.test_cikan, t4.test_toplam)],
                       "Hileci maçı": t4.hileci_maci, "Temiz maç": t4.temiz_mac})
    t5 = rd("robust_sample.csv")
    t6 = rd("robust_match_icc.csv")
    t6 = t6[["feature", "mac_arasi_varyans_payi", "hileci", "hileci_maci_durust", "temiz_mac"]]
    t6.columns = ["Feature", "Maçlar arası varyans payı", "Hileci ort.", "Hileci maçında dürüst ort.", "Temiz maç ort."]
    ab = pd.read_csv(M / "robust_airborne_ablation.csv", index_col=0).reset_index().rename(columns={"index": "Feature seti"})
    t7 = pd.read_csv(M / "robust_cumulative_xhair.csv", index_col=0).reset_index().rename(columns={"index": "Feature seti"})
    best = t2.sort_values("Fark", ascending=False).iloc[0]
    return f"""## 6. Sağlamlık analizleri (`src/robustness.py`)
Sunumda zayıf görünebilecek her nokta için tekrar üretilebilir bir tablo. Test seti burada yalnız **raporlama** için
kullanılır; hiçbir seçim yapılmaz.

### 6.1 Yanlış değerlendirme düzenleri ne kadar iyimser? (XGBoost)
{_table(t1)}

İyimserlik = CV tahmini − aynı ölçütle test. Pilot v1 düzeni (yalnız temiz etiket + yalnız çapraz AUC) testte en çok
düşüyor; bu çalışmanın düzeninde CV ile test arasındaki fark en küçük.

### 6.2 Makine öğrenmesi K/D kuralından gerçekten iyi mi?
Test dengeli AUC, maç düzeyinde eşleştirilmiş bootstrap ({config.BOOTSTRAP_N} tekrar).
{_table(t2)}

Üç model de ortalamada K/D kuralının önünde (en büyük fark {best['Model']}: {best['Fark']:+.3f}), ama **%95 güven aralıkları
sıfırı içeriyor**: 29 maçlık test setiyle bu üstünlük istatistiksel olarak kanıtlanamıyor. Dev'deki 5×5 CV ile birlikte
okunmalı.

### 6.3 Nişangah feature'larına ne oldu?
{_table(t3g)}

Round düzeyinde görünürlük olayı çoğu round'da olmadığı için dört feature %50+ eksik ve elendi; oyuncu düzeyinde ise
eksik oranı %5–7 ve sinyal var. Bunları birikimli medyanla (o round'a kadarki gözlemler) geri kazanma denemesi, yalnız dev'de:
{_table(t7)}

Eklemek dev CV'yi düşürüyor: bilgi mevcut feature'larla örtüşüyor. Elemek doğru karardı.

<details><summary>Tüm aday feature'ların durumu</summary>

{_table(t3a)}
</details>

### 6.4 Kalite filtresi test setine bakılarak mı seçildi?
Sorun test hataları incelenirken fark edildi; bu yüzden filtrenin dev ve testi eşit etkilediğini ve eşiğe duyarlılığı
gösteriyoruz:
{_table(t4)}

Eşik 3'te dev maçlarının %20'si, test maçlarının %18'i çıkıyor; sorun dev'de de aynı oranda var. Filtre test skorlarını
artırmadı (bkz. 5. bölüm duyarlılık tablosu: filtreli sonuçlar biraz daha düşük).

### 6.5 Örneklem temsili mi?
{_table(t5)}

Hilecisiz klasörde 478 maçın yalnız 88'i dosya boyutu filtresinden geçiyor ve örneklemin medyan dosya boyutu tüm
klasörün yarısından küçük. Örneklem kısa maçlara kayık; sonuçlar tam veri setine genellenirken dikkatli olunmalı.

### 6.6 Hangi feature'lar maç koşullarına bağlı? "Havada süre" ne anlatıyor?
Dürüst oyuncularda varyansın maçlar arası payı (yüksek = feature maç koşullarından/kayıttan etkileniyor):
{_table(t6)}

`airborne_ratio` hilecilerde ~2 kat yüksek (bunny-hop scriptleri bilinen bir hile özelliği), ama varyansının %14'ü
maçlar arası. Çıkarıldığında:
{_table(ab)}

Etkisi küçük ve kısayol göstergesi değişmiyor: model sonucu bu feature'a dayanmıyor.
"""


def strengthen_md() -> str:
    M = config.METRICS_DIR
    if not (M / "robust_cv_vs_rules.csv").exists():
        return "*(`--steps strengthen` çalıştırılmadı)*"
    rd = lambda f: pd.read_csv(M / f)
    t8 = rd("robust_cv_vs_rules.csv")
    t8 = pd.DataFrame({"Model": t8.model, "Kural": t8.kural, "Model AUC": t8.model_auc, "Kural AUC": t8.kural_auc,
                       "Fark": t8.fark, "Modelin önde olduğu fold": t8.fold_model_ustun, "p (Holm)": t8.p_holm,
                       "Anlamlı": t8["anlamli_0.05"].map({True: "evet", False: "hayır"})})
    t9 = rd("robust_resplit.csv")
    t9 = t9[["bolme", "XGBoost", "RandomForest", "KNN", "IsolationForest", "Kural: K/D", "XGB_eksi_KD", "orijinal_dev_ile_ortak_test_mac"]]
    t9.columns = ["Bölme", "XGBoost", "RF", "KNN", "IF", "K/D kuralı", "XGB − K/D", "Testte orijinal dev maçı"]
    t10 = rd("robust_operating_point.csv")
    t10 = pd.DataFrame({"Yöntem": t10.yontem, "Dev recall": t10.dev_recall, "Dev FPR": t10.dev_fpr_temiz,
                        "Test recall": t10.test_recall, "Test FPR": t10.test_fpr_temiz,
                        "Test precision": t10.test_precision_capraz, "Testte işaretlenen": t10.test_n_isaretli})
    t11 = rd("robust_if_own_k.csv")
    t11.columns = ["Ayar", "k", "Dev 5×5 dengeli", "Dev std", "Test dengeli", "Test çapraz", "Test maç-içi"]
    kd = t8[t8.Kural == "Kural: K/D"]
    sup = kd[kd.Model != "IsolationForest"]
    return f"""### 6.7 Kurallar da 5×5 CV'de: dev'de model − kural farkı (`src/strengthen.py`, T8)
Test 29 maç olduğu için 6.2'deki fark belirsiz kaldı. Aynı soruyu model karşılaştırmasındaki **aynı 25 dev fold'unda**
sorduk; kuralın yönü her fold'un eğitim kısmında belirlendi. Nadeau-Bengio düzeltilmiş t-testi + Holm:
{_table(t8, "{:.4f}")}

Denetimli üç model K/D kuralını dev'de {sup['Fark'].min():+.3f} ile {sup['Fark'].max():+.3f} arası farkla ve **25 fold'un
tamamında** geçiyor; fark Holm düzeltmesinden sonra anlamlı. Isolation Forest ise kuralların gerisinde.
**Okuma:** model > K/D bulgusu dev'de güçlü; tek test setinde (6.2) aynı yönde ama aralık geniş.

### 6.8 Tek bir bölmeye mi bağlıyız? Tekrarlı dev/test bölmesi (T9)
146 maç, maç tipine göre tabakalı olarak 5 farklı seed'le yeniden %80/%20 bölündü. Feature'lar, hiperparametreler ve
birleştirme yöntemi **sabit** tutuldu (bunlar orijinal dev'de seçildiği için yeni test kümelerinin bir kısmı o seçimleri
görmüş maçlardan oluşuyor: sonuçlar orijinal testten biraz iyimser olabilir).
{_table(t9)}

Orijinal bölme 6 bölme içinde modeller için **en zor** olanı (XGBoost 0,870; diğerleri 0,872–0,943). Model − K/D farkı
bütün bölmelerde pozitif; ortalaması orijinal testteki farkın yaklaşık iki katı.

### 6.9 Önceden belirlenmiş triyaj çalışma noktası (T10)
Eşik, dev OOF skorlarında **temiz-maç oyuncularının %{config.TARGET_FPR * 100:.0f}'u** işaretlenecek şekilde seçildi
(`data/processed/operating_points.json`) ve testte bir kez uygulandı:
{_table(t10)}

Testte gerçekleşen yanlış alarm oranı hedefin üstünde (%13–21): eşikler maçlar arası farklara karşı kırılgan.
Triyaj için hileci yakalama ~%50, işaretlenenlerin yaklaşık yarısı hileci; K/D kuralı benzer FPR'de daha az hileci yakalıyor.

### 6.10 Isolation Forest'a adil k (T11)
k = {config_k()} denetimli modellerin ortalamasıyla seçilmişti. IF kendi k eğrisinden 1-SE kuralıyla seçince:
{_table(t11)}

IF kendi k'sıyla belirgin iyileşiyor, ama yine de denetimli modellerin ve K/D kuralının gerisinde. Sıralama değişmiyor.
"""


def config_k():
    return json.loads((config.PROCESSED_DIR / "selected_features.json").read_text(encoding="utf-8"))["k"]


def external_md() -> str:
    M = config.METRICS_DIR
    if not (M / "external_results.csv").exists():
        return "## 7. Dış doğrulama\n*(`--steps external` çalıştırılmadı)*"
    man = json.loads((config.PROCESSED_DIR / "external_manifest.json").read_text(encoding="utf-8"))
    t = pd.read_csv(M / "external_results.csv")
    t1 = t[["yontem", "dengeli", "capraz", "mac_ici", "dengeli_kisa_le45", "n_mac_kisa_le45", "dengeli_uzun_gt45", "n_mac_uzun_gt45"]].copy()
    t1.columns = ["Yöntem", "Dengeli AUC", "Çapraz", "Maç-içi", "Dengeli (≤45 MB)", "Maç (≤45)", "Dengeli (>45 MB)", "Maç (>45)"]
    cols = [c for c in t.columns if c.startswith("fpr10_")]
    t2 = t[["yontem"] + cols].dropna()
    t2.columns = ["Yöntem"] + [c.replace("fpr10_", "") for c in cols]
    d = pd.read_csv(M / "external_vs_kd.csv")
    d = pd.DataFrame({"Model": d.model, "Fark": d.fark, "%95 GA": [f"[{a:+.3f}, {b:+.3f}]" for a, b in zip(d.ci_alt, d.ci_ust)],
                      "P(model > K/D)": d.p_model_daha_iyi})
    feats = pd.read_csv(config.PROCESSED_DIR / "external_round_features.csv.gz", usecols=["match_id", "steamid", "label"])
    return f"""## 7. Dış doğrulama: hiç görülmemiş yeni maçlar (`src/external.py`)
Örneklemde **olmayan** maçlardan seed {man['seed']} ile {sum(len(v) for v in man['matches'].values())} yeni maç seçildi
(klasör başına {config.EXTERNAL_N_PER_FOLDER}); boyut sınırı 45 MB yerine **{man['max_mb']} MB**, böylece uzun maçlar da girdi
ve 6.5'teki örneklem kayıklığı doğrudan sınandı. Model, feature'lar, hiperparametreler, birleştirme ve eşikler dev'de
donduruldu; burada hiçbir şey seçilmedi. Aynı kalite ve minimum round filtresi uygulandı.
Filtre öncesi {feats.match_id.nunique()} maç.

{_table(t1)}

Model − K/D (dengeli AUC), maç düzeyi eşleştirilmiş bootstrap:
{_table(d)}

Önceden seçilmiş %10 FPR eşiği (6.9) dış sette:
{_table(t2)}

**Okuma.**
- Donmuş modeller hiç görmedikleri maçlarda dengeli AUC {t.set_index('yontem').loc['XGBoost', 'dengeli']:.3f} (XGBoost)
  veriyor; orijinal testten (0,870) düşük değil. Örneklem kayıklığı sonucu şişirmemiş.
- Model − K/D farkı burada **%95 aralığı sıfırı dışarıda bırakacak** kadar büyük. Tek testteki belirsizlik (6.2) ortadan kalkıyor.
- Uyarı: kullanılmamış kısa temiz maç kalmadığı için dış setteki temiz maçların hepsi uzun (>45 MB). "Uzun maç = temiz"
  kısayolunu dışlamak için ölçüt yalnız uzun maçlarda (hem hileci hem temiz maç var) da hesaplandı ("Dengeli (>45 MB)"):
  modeller orada da K/D'nin belirgin önünde. Maç-içi AUC (maç uzunluğundan bağımsız) da aynı yönde.
- Kısa grupta (≤45 MB) yalnız hileci maçları var; orada yalnız maç-içi AUC hesaplanabiliyor.
- Eşikler maçlar arası kayıyor: %10 hedefli eşik testte %17 FPR, dış sette ~%1 FPR verdi. Gerçek kullanımda eşik
  hedef kitleye göre yeniden ayarlanmalı.
"""


def run(lg):
    export_demo(lg)
    P, M = config.PROCESSED_DIR, config.METRICS_DIR
    raw = pd.read_csv(P / "player_round_features.csv.gz", usecols=["match_id", "steamid", "label", "match_has_cheater"])
    J = lambda f: json.loads((P / f).read_text(encoding="utf-8"))
    pre, sel, dec, params, split, dsg = (J("preprocess_info.json"), J("selected_features.json"), J("decision.json"),
                                         J("model_params.json"), J("split.json"), J("design.json"))
    uni = pd.read_csv(M / "feature_univariate.csv")
    diag = pd.read_csv(M / "shortcut_diagnostic.csv")
    grid = pd.read_csv(M / "design_grid.csv")
    comp = pd.read_csv(M / "compare_summary.csv", header=[0, 1], index_col=0)
    pairs = pd.read_csv(M / "compare_pairwise_tests.csv")
    test = pd.read_csv(M / "test_results.csv")
    ts = json.loads((M / "test_summary.json").read_text(encoding="utf-8"))
    pm = raw.groupby(["match_id", "steamid"]).first()
    rawr = pd.read_csv(P / "player_round_features.csv.gz", usecols=["match_id", "shots", "kills"])
    lq = low_quality_matches(rawr)
    kept = load(dsg["strategy"])
    kp = kept.groupby(["match_id", "steamid"]).first()
    n_dev, n_test = (kept.groupby("split").match_id.nunique().get(k, 0) for k in ("dev", "test"))

    # duyarlılık: filtresiz koşu (varsa)
    sens_f = config.ROOT / "outputs" / "sensitivity_no_quality_filter" / "metrics" / "test_results.csv"
    sens_md = "*(filtresiz koşu bulunamadı)*"
    if sens_f.exists():
        sn = pd.read_csv(sens_f).set_index("yontem")[["dengeli_auc", "roc_auc", "mac_ici_auc"]]
        cur = test.set_index("yontem")[["dengeli_auc", "roc_auc", "mac_ici_auc"]]
        j = cur.join(sn, rsuffix="_f").sort_values("dengeli_auc", ascending=False).reset_index()
        j = j[["yontem", "dengeli_auc", "dengeli_auc_f", "mac_ici_auc", "mac_ici_auc_f"]]
        j.columns = ["Yöntem", "Dengeli AUC (filtreli)", "Dengeli AUC (filtresiz)", "Maç-içi (filtreli)", "Maç-içi (filtresiz)"]
        sens_md = _table(j)

    # düşük yanlış alarm çalışma noktaları (en iyi model)
    from sklearn.metrics import roc_curve
    pp = pd.read_csv(M / "test_player_predictions.csv")
    e = pp[(pp.label == 1) | pp.match_id.str.startswith("no")]
    f_, t_, _ = roc_curve(e.label, e.score)
    op = "; ".join(f"FPR ≤ %{int(x * 100)} → recall **{t_[(f_ <= x).nonzero()[0][-1]]:.2f}**" for x in (0.05, 0.10, 0.20))

    g = grid.groupby(["strateji", "feature_seti"])[["balanced_auc", "cross_auc", "within_auc", "honest_match_type_auc"]].mean()
    g = g.reset_index()
    g.columns = ["Strateji", "Feature seti", "Dengeli AUC", "Çapraz AUC", "Maç-içi AUC", "Dürüstlerde maç-tipi AUC"]

    comp_t = pd.DataFrame({"Model": comp.index, **{
        lbl: [f"{a:.3f} ± {b:.3f}" for a, b in zip(comp[(c, "mean")], comp[(c, "std")])]
        for c, lbl in [("balanced_auc", "Dengeli AUC"), ("cross_auc", "Çapraz AUC"), ("within_auc", "Maç-içi AUC"),
                       ("cross_pr_auc", "Çapraz PR-AUC")]}})
    test_t = test.sort_values("dengeli_auc", ascending=False)[
        ["yontem", "dengeli_auc", "roc_auc", "pr_auc", "pr_auc_ci", "mac_ici_auc", "f1", "precision", "recall", "fpr"]].copy()
    test_t.columns = ["Yöntem", "Dengeli AUC", "Çapraz ROC-AUC", "Çapraz PR-AUC", "PR-AUC %95 CI", "Maç-içi AUC",
                      "F1", "Precision", "Recall", "FPR"]

    rob = robustness_md() + "\n" + strengthen_md()
    ext = external_md()
    md = f"""# CS2 Hile Tespiti — 4 Klasik Algoritma ile Oyuncu-Round Analizi

*`python run_pipeline.py` ile otomatik üretilir. Karar günlüğü: `memory/EPISODIC_MEMORY.md`, adım logları: `logs/`.*

## 1. Veri ve deney düzeni
- Kaynak: HuggingFace `{config.HF_REPO}` (CC-BY-4.0), toplam 795 maç.
- İndirilen örneklem: {raw.match_id.nunique()} maç (seed={config.SEED}), {len(raw):,} oyuncu-round, {len(pm)} oyuncu-maç,
  {int(pm.label.sum())} VAC banlı hileci.
- **Veri kalitesi filtresi:** lobi genelinde kill başına atış < {config.MIN_LOBBY_SHOTS_PER_KILL:g} olan {len(lq)} maç
  ({sum(m.startswith('wi') for m in lq)} hileci, {sum(m.startswith('no') for m in lq)} temiz) çıkarıldı: bu maçlarda `weapon_fire`
  olayları eksik loglanmış, isabet oranı yapay şişiyor (gerçekçi değer 6+). Ayrıca {config.MIN_ROUNDS} round'dan kısa maçlar çıkarıldı.
- **Analiz verisi:** {kept.match_id.nunique()} maç, **{len(kept):,} oyuncu-round**, {len(kp)} oyuncu-maç, {int(kp.label.sum())} hileci.
- Örnek birimi **oyuncu-round**; etiket oyuncu bazlı. Round skorları oyuncuya `{dec['aggregator']}` ile birleştirilir
  ({', '.join(config.AGGREGATORS)} arasından dev CV ile seçildi).
- **Dokunulmamış test seti:** {n_test} maç (maç düzeyinde %{int(config.TEST_FRACTION * 100)}); tüm kararlar
  {n_dev} dev maçında verildi.
- Normalizasyon: {pre['normalization']}; her CV fold'unda yalnız train'e fit.

### Değerlendirme: neden üç metrik?
Etiketler iki kaynaktan gelir ve ikisi de kusurludur: hilecisiz maçlar doğrulanmamıştır (~%97.2 temiz), hileci
maçlarında "temiz" etiketinin kesinliği yalnızca %55.6'dır. Bu yüzden her model held-out maçların tüm oyuncularında
iki açıdan ölçülür:
- **Çapraz AUC:** hileci vs hilecisiz maçtaki oyuncu (en temiz etiketler, ama maç bağlamı karışabilir)
- **Maç-içi AUC:** hileci vs aynı hileci maçındaki işaretlenmemiş oyuncu (bağlama kapalı; etiket gürültüsü → alt sınır)
- **Dengeli AUC** = ikisinin ortalaması → tüm seçimlerin ölçütü.

## 2. Kısayol öğrenme tuzağı ve deney tasarımı
Yanlış ölçülünce model iyimser görünüyor: pilot düzeni (yalnız temiz etiket + yalnız çapraz AUC) dev CV'de 0,856 vaat
edip testte 0,789 veriyor (bkz. 6.1; 45 maçlık ilk denemedeki daha büyük düşüş büyük örneklemde tekrarlanmadı). Sebebi: yalnız hilecisiz maçlardan negatif alınınca
(`clean_matches`) model "bu maçta hileci var mı?" sorusunu öğreniyor; hileci maçlarındaki dürüst oyuncular da
farklı davranıyor (hilecilerin kurbanı). Teşhis ve çözüm dev verisiyle yapıldı:

![kısayol](figures/shortcut_diagnostic.png)

{_table(g)}

**Seçilen tasarım: strateji `{dsg['strategy']}`, feature seti `{dsg['feature_mode']}`** (ölçüt: {dsg['criterion']}).
`rel_*` feature'ları = oyuncunun değeri − aynı round'daki tüm oyuncuların medyanı.

![tasarım](figures/design_grid.png)

## 3. Feature mühendisliği ve analizi
4 aile: nişan kinematiği, **nişangah–düşman açısı (yeni; pozisyon + bakış açısından geometrik hesap, doğrulama:
kill anında medyan 0.93°)**, çatışma sayıları, çatışma oranları; her biri ham + göreli.
- Dev'de atılan (>%50 eksik): {list(pre['dropped_high_missing']) or 'yok'}; yarı-sabit: {list(pre['dropped_quasi_constant']) or 'yok'}
- Gereksiz çiftler (|rho|>0.85): {len(sel['redundant_pairs'])}

### En ayırt edici 12 feature (round düzeyi, dev eğitim satırları)
{_table(uni.head(12)[['feature', 'auc', 'direction', 'aciklama']])}

![tek değişkenli](figures/feature_univariate_auc.png)

### Kaç feature?
**k = {sel['k']}** (en iyi k = {sel['best_k']}; kural: {sel['selection_rule']}).
Seçilenler: {', '.join(f'`{f}`' for f in sel['selected_features'])}

![k eğrisi](figures/feature_k_curve.png)

## 4. Dev'de model karşılaştırması (5x5 tekrarlı gruplu CV)
Hiperparametreler (küçük grid, iç CV): `{params}`

{_table(comp_t)}

İkili karşılaştırma — Nadeau-Bengio düzeltilmiş t-testi + Holm (dengeli AUC):

{_table(pairs[['A', 'B', 'fark_ort', 'p', 'p_holm', 'anlamli_0.05']], "{:.4f}")}

![karşılaştırma](figures/compare_models.png)

## 5. Dokunulmamış test seti
{_table(test_t)}

- En iyi model **{ts['best_model']}**; en iyi tek-istatistik kuralı **{ts['best_rule']}**.
- Hilecisiz maçlardaki dürüst oyuncularda yanlış alarm: **{ts['fpr_all']:.3f}**; en yüksek K/D'li %20'de: **{ts['fpr_top_kd']:.3f}**
  (skor–K/D korelasyonu r = {ts['kd_score_corr_clean']:.2f}).
- Hileci maçlarındaki **etiketsiz** {ts['n_unlabeled']} oyuncunun **%{100 * ts['unlabeled_flag_rate']:.1f}**'i işaretlendi.
- Düşük yanlış alarm çalışma noktaları ({ts['best_model']}, temiz-maç oyuncularına göre): {op}.
  → Otomatik ban için yetersiz; **inceleme kuyruğu (triyaj)** için uygun.

### Duyarlılık analizi: kalite filtresi sonucu değiştiriyor mu?
{sens_md}

Sıralama ve büyüklük korunuyor; ana sonuç filtreye bağlı değil.

![test ROC/PR](figures/test_roc_pr.png)

### Kaç round'da yakalarız?
![round](figures/test_rounds_to_detection.png)

### Açıklanabilirlik
![önem](figures/test_feature_importance.png)

Oyuncu bazında tahmin + XGBoost gerekçeleri: `outputs/metrics/test_player_predictions.csv`; demo: `outputs/demo_data.json`.

{rob}

{ext}

## 8. Kısıtlar
- Örneklem 200/795 maç; parquet ≤ {config.MAX_PARQUET_MB} MB filtresi daha kısa demoları seçer.
- Etiket gürültüsü (yukarıda). **Round etiketleri de gürültülü:** hilecinin her round'u pozitif sayıldı, ama hile her
  round'da açık olmayabilir (ör. yalnız kritik round'larda açılan hile). Oyuncu düzeyine birleştirme bunu kısmen telafi eder.
- **Aynı hesap birden fazla maçta olabilir:** veri setinde oyuncu kimlikleri maç başına anonim; aynı hileci hem dev'de hem
  testte yer alıyorsa ölçülemeyen bir sızıntı olur. Maç düzeyi bölme bunu engellemez, kontrol etmenin yolu yok.
- **CV tahminleri hafif iyimser:** feature sayısı, hiperparametreler ve birleştirme yöntemi tüm dev üzerinde seçildi
  (iç içe/nested CV yok); dev 5×5 CV skorları bu yüzden biraz şişik olabilir. Test ve dış doğrulama bundan etkilenmez.
- Maçlar arası çeşitlilik çok büyük; filtre sonrası da yanlış alarmlar birkaç temiz maçta kümeleniyor (maç düzeyi sapma).
- Model kısmen "iyi oynamayı" öğreniyor: temiz oyuncularda skor–K/D korelasyonu r = {ts['kd_score_corr_clean']:.2f}.
- `approximate_spotted_by` yaklaşık bir görüş bilgisidir.
- Isolation Forest denetimsizdir (yalnız negatif satırlara fit): diğer üçüyle aynı bilgiyle yarışmaz (kendi k'sıyla da: 6.10).
"""
    (config.ROOT / "outputs" / "REPORT.md").write_text(md, encoding="utf-8")
    lg.info("Rapor yazıldı: outputs/REPORT.md")
    record("report", {"path": "outputs/REPORT.md"})
    remember("Adım 9 — Rapor", "Tüm tablo ve grafikler outputs/REPORT.md içinde.")
