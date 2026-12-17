# CS2 Cheat Detection — 4 klasik algoritma, round bazlı analiz

[CS2CD](https://huggingface.co/datasets/CS2CD/CS2CD.Counter-Strike_2_Cheat_Detection) veri setinde
**KNN, Random Forest, XGBoost ve Isolation Forest** ile hile tespiti. Analiz birimi **oyuncu-round**,
karar birimi **oyuncu-maç** (round skorlarının ortalaması). Ağır/derin eğitim yok.

## Ana sonuç (v2, 188 maç örneklemi; veri kalitesi filtresi sonrası 146 maç)

Dokunulmamış test seti: 29 maç, 290 oyuncu, 53 VAC banlı hileci. Değerlendirme iki görünümlü:
- **çapraz AUC**: hileci vs hilecisiz maçtaki oyuncu
- **maç-içi AUC**: hileci vs aynı maçtaki işaretlenmemiş oyuncu
- **dengeli AUC**: ikisinin ortalaması (seçim ölçütü)

| Yöntem | Dengeli AUC | Çapraz ROC-AUC | Maç-içi AUC |
|---|---|---|---|
| XGBoost | **0.870** | 0.803 | 0.938 |
| KNN | **0.870** | 0.791 | 0.948 |
| Random Forest | 0.866 | 0.796 | 0.935 |
| Kural: K/D > eşik | 0.845 | 0.768 | 0.921 |
| Kural: isabet oranı > eşik | 0.829 | 0.766 | 0.892 |
| Isolation Forest (denetimsiz) | 0.793 | 0.740 | 0.847 |

- **5×5 gruplu CV:** XGB 0.896, RF 0.891, KNN 0.884, IF 0.747 (Friedman p<1e-11). Denetimli üçlü arasındaki fark anlamsız (düzeltilmiş t-testi + Holm); üçü de IF'den anlamlı iyi.
- **Feature sayısı:** veriyle seçildi. k=10, tekrarlı CV + 1-SE kuralı (`outputs/figures/feature_k_curve.png`).
- **Model, K/D kuralından gerçekten iyi mi?** Evet, ama orta büyüklükte bir farkla. Dev 5×5 CV'de aynı 25 fold'da denetimli modeller K/D kuralını +0,06–0,07 farkla 25/25 fold'da geçiyor (Holm p < 0,01). 6 farklı dev/test bölmesinde fark hep pozitif (+0,03 ile +0,10). Tek başına 29 maçlık test setinde fark +0,027 ve %95 aralık sıfırı içeriyor.
- **Dış doğrulama** (örneklemde olmayan 67 maç, uzun maçlar dahil, donmuş modeller): XGBoost 0,906, RF 0,912, KNN 0,907, K/D 0,798; model − K/D +0,108 [+0,058, +0,163]. Sonuç genelleniyor ve K/D'ye üstünlük burada anlamlı.
- **Triyaj çalışma noktası** (eşik dev'de %10 yanlış alarm hedefiyle önceden seçildi): testte XGBoost hilecilerin %53'ünü yakalıyor, işaretlenenlerin %52'si hileci; testte gerçekleşen yanlış alarm %17.
- **Kaç round yeter?** Kanıt büyük oranda 3 round'da birikiyor (AUC ~0.78), sonra plato.
- **Sınırlılık:** düşük yanlış alarmda recall zayıf. Temiz-maç FPR ≤%10'da recall 0.32. Sistem otomatik ban için değil, **inceleme kuyruğu** için uygun.

Ayrıntılar: [`outputs/REPORT.md`](outputs/REPORT.md). Karar günlüğü: [`memory/EPISODIC_MEMORY.md`](memory/EPISODIC_MEMORY.md).

## Yol boyunca öğrendiklerimiz (sunumun hikâyesi)

1. **Kısayol tuzağı.** Yanlış ölçülürse model hileciyi değil, "hileci olan maçı" öğreniyor: hilecinin rakipleri de anormal oynuyor (kurban oldukları için). Pilot düzeni (yalnız temiz etiket + yalnız çapraz AUC) CV'de 0,856 vaat edip testte 0,789 veriyor; bu çalışmanın düzeninde 0,894 → 0,870 (`outputs/metrics/robust_pitfalls.csv`).
   - *Çözüm:* değerlendirme held-out maçların tüm oyuncularında yapılıyor, çapraz ve maç-içi görünümlerle. Etiket stratejisi ve feature seti dev'de bu ölçütle seçiliyor (`src/design.py`).
2. **Veri kalitesi.** Maçların ~%25'inde lobi genelinde kill başına ~2 atış loglanmış (gerçekçi değer 6+). `weapon_fire` olayları eksik, isabet oranı yapay şişiyor.
   - *Çözüm:* lobi kill başına atış < 3 olan maçlar dev ve testten eşit şekilde çıkarıldı.
   - *Kontrol:* filtresiz sonuçlar duyarlılık analizi olarak `outputs/sensitivity_no_quality_filter/` altında; aynı sıralama, ±0.02.
3. **Feature envanteri.** Dört nişangah feature'ından ikisi (prefire, kilitlenme süresi) round'ların yarısından fazlasında eksik olduğu için elendi. Birikimli medyanla geri eklemek dev CV'yi düşürdü (0,895 → 0,874), yani elemek doğruydu.
4. **Etiket gürültüsü.** Veri kartına göre hileci maçlarındaki "hileci değil" etiketi yalnız %55.6 kesin ve hilecisiz maçlar doğrulanmamış. Bazı "yanlış alarmlar" muhtemelen yakalanmamış hileciler.

## Hızlı başlangıç

```bash
pip install -r requirements.txt
python run_pipeline.py                         # her şey (indirme ~3.8 GB, feature çıkarımı ~1-2 dk, toplam ~15 dk)
python run_pipeline.py --from design           # ham veri olmadan: repodaki player_round_features.csv.gz ile
python run_pipeline.py --steps compare final_test report   # sadece modelleri yeniden karşılaştır
```

`data/processed/player_round_features.csv.gz` repoda var. Ham veriyi indirmeden `--from design` ile başlanabilir.

## Boru hattı (orkestratör: `run_pipeline.py`)

```mermaid
flowchart LR
    subgraph V["Veri"]
        A1["1 · download<br/>örneklem"] --> A2["2 · split<br/>🔒 test kilidi"] --> A3["3 · round_features<br/>33 feature"]
    end
    subgraph Y["Yöntem (yalnız dev)"]
        B4["4 · design<br/>kısayol teşhisi"] --> B5["5 · preprocess<br/>kalite + normalizasyon"] --> B6["6 · analysis<br/>k = 10 (1-SE)"] --> B7["7 · compare<br/>5×5 CV + testler"]
    end
    subgraph D["Değerlendirme"]
        C8["8 · final_test<br/>🔓 test bir kez"] --> C9["9 · robustness<br/>sağlamlık"] --> C10["10 · strengthen<br/>ek kanıt"] --> C11["11 · external<br/>🔓 67 yeni maç"] --> C12["12 · report<br/>REPORT.md"]
    end
    A3 --> B4
    B7 --> C8
    classDef lock fill:#14181F,color:#F4F2EC,stroke:#14181F
    class A2,C8,C11 lock
```

Koyu kutular verinin kilitlendiği ve bir kez açıldığı yerler: test maçları 2. adımda ayrılıp yalnız 8. adımda açılır;
dış doğrulama maçları 11. adıma kadar hiç görülmez. Tüm seçimler (tasarım, feature sayısı, hiperparametreler, eşikler) 4–7. adımlarda yalnız dev verisiyle yapılır.

| Adım | Modül | Ne yapar |
|---|---|---|
| `download` | `src/download.py` | Seed'li örneklem: 100 hileci-içeren + ≤100 hilecisiz maç (parquet ≤45 MB) |
| `split` | `src/split.py` | Maç düzeyinde %80 dev / %20 **test** (test sona kadar dokunulmaz) |
| `round_features` | `src/round_features.py` | Tick + olaylardan oyuncu-round başına 33 feature. Nişangah–düşman açısı geometrisi dahil |
| `design` | `src/design.py` | Kısayol teşhisi; etiket stratejisi × feature seti (ham/göreli/ikisi) seçimi, yalnız dev'de |
| `preprocess` | `src/preprocess.py` | Kalite filtresi, eksik/sabit feature eleme, Yeo-Johnson + z-score (fold içinde fit) |
| `analysis` | `src/feature_analysis.py` | Tek değişkenli testler, korelasyon/gereksizlik, **k seçimi (tekrarlı CV + 1-SE)** |
| `compare` | `src/compare.py` | Hiperparametre ayarı, birleştirme yöntemi seçimi, 5×5 CV, Friedman + düzeltilmiş t-testi |
| `final_test` | `src/final_test.py` | Test seti: bootstrap GA, kural tabanları, round→tespit eğrisi, açıklanabilirlik, hata analizi, demo verisi |
| `robustness` | `src/robustness.py` | Sağlamlık tabloları: yanlış değerlendirme düzenleri, K/D'ye karşı bootstrap, feature envanteri, kalite filtresi sızıntı kontrolü, örneklem temsiliyeti, havada süre ablasyonu, nişangah feature'larını geri ekleme denemesi |
| `strengthen` | `src/strengthen.py` | Ek sağlamlaştırma: kurallar da 5×5 CV'de, tekrarlı dev/test bölmesi, önceden seçilmiş %10 FPR çalışma noktası, Isolation Forest'ın kendi k'sı |
| `external` | `src/external.py` | Dış doğrulama: örneklemde olmayan 70 yeni maç (≤120 MB, uzun maçlar dahil), donmuş modellerle tek seferlik ölçüm |
| `report` | `src/report.py` | `outputs/REPORT.md` ve demo tabloları (`outputs/demo/*.csv`) |

### Nişangah feature'ları

Bakış vektörü (pitch, yaw) ile göz konumundan (+64 birim) düşman kafasına açı hesaplanır. Doğrulama: kill anında medyan açı 0.93°. Görünürlük bilgisi `approximate_spotted_by` alanından gelir.

| Feature | Ne ölçer |
|---|---|
| `hidden_track_ratio` | Görünmeyen yakındaki (<1500 birim) düşmanı 10° içinde takip etme oranı. Duvar arkası takip, yani wallhack işareti |
| `xhair_hidden_err_median` | Görünmeyen düşmana medyan açı hatası |
| `prefire_err_median` | Düşman göründüğü anda nişangahın ona uzaklığı |
| `time_to_target_median` | Göründükten sonra 3° içine girme süresi |

## Kendi algoritman üzerinde çalışmak

Her algoritma `src/models/` altında ayrı dosyada (`knn.py`, `random_forest.py`, `xgboost_model.py`, `isolation_forest.py`):

```python
NAME = "KNN"; SUPERVISED = True
DEFAULT = dict(...)          # varsayılan hiperparametreler
PARAM_GRID = {...}           # iç CV'de denenecek küçük ızgara
def build(**kw): ...         # sklearn uyumlu model döndürür
```

Dosyanı değiştirdikten sonra `python run_pipeline.py --steps compare final_test report` çalıştır.
- Ön işleme (imputation + ölçekleme) `src/pipeline_utils.py`'de ortak ve fold içinde yapılır. Modeline ham feature'lar gelir, ayrıca ölçekleme ekleme.
- Yeni algoritma eklemek için dosyayı yaz ve `src/models/registry.py` listesine ekle.
- Isolation Forest yalnız temiz oyuncularla eğitilir, skoru `-score_samples` olarak alınır.

## Sunum hazırlığı
`docs/SORU_CEVAP.md`: hocanın sorabileceği 21 soru, kısa cevapları ve kanıtın olduğu rapor bölümü.

## Loglar ve episodik bellek (rapor yazımı için)

- `memory/EPISODIC_MEMORY.md`: ne yaptık, ne bulduk, neden. [KARAR] / [BULGU] / [SONUÇ] etiketli kronolojik günlük.
- `logs/run_*.log`: her çalıştırmanın adım adım, zaman damgalı logu.
- `logs/runs.jsonl`: makine-okunur adım kayıtları.
- `outputs/pilot_v1/`: ilk pilot (45 maç, oyuncu-maç birimi). Kısayol fark edilmeden önceki sonuçlar.

## Ayarlar

Hepsi `src/config.py` içinde:
- örneklem büyüklüğü ve seed
- test oranı
- fold ve tekrar sayıları
- denenecek k değerleri
- birleştirme yöntemleri
- kalite eşiği (`MIN_LOBBY_SHOTS_PER_KILL`)

## Veri lisansı

CS2CD: CC-BY-4.0, Loo & Lužkov. Kullanırken veri setine atıf yapın.
