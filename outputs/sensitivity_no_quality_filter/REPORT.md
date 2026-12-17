# CS2 Hile Tespiti — 4 Klasik Algoritma ile Oyuncu-Round Analizi

*`python run_pipeline.py` ile otomatik üretilir. Karar günlüğü: `memory/EPISODIC_MEMORY.md`, adım logları: `logs/`.*

## 1. Veri ve deney düzeni
- Kaynak: HuggingFace `CS2CD/CS2CD.Counter-Strike_2_Cheat_Detection` (CC-BY-4.0), toplam 795 maç.
- Örneklem: 187 maç (seed=42), **19,602 oyuncu-round**, 1864 oyuncu-maç,
  464 VAC banlı hileci.
- Örnek birimi **oyuncu-round**; etiket oyuncu bazlı. Round skorları oyuncuya `mean` ile birleştirilir
  (mean, median, p75, top3_mean, max arasından dev CV ile seçildi).
- **Dokunulmamış test seti:** 38 maç (maç düzeyinde %20); tüm kararlar
  150 dev maçında verildi.
- Normalizasyon: median imputation + Yeo-Johnson + z-score (dev'e fit); her CV fold'unda yalnız train'e fit.

### Değerlendirme: neden üç metrik?
Etiketler iki kaynaktan gelir ve ikisi de kusurludur: hilecisiz maçlar doğrulanmamıştır (~%97.2 temiz), hileci
maçlarında "temiz" etiketinin kesinliği yalnızca %55.6'dır. Bu yüzden her model held-out maçların tüm oyuncularında
iki açıdan ölçülür:
- **Çapraz AUC:** hileci vs hilecisiz maçtaki oyuncu (en temiz etiketler, ama maç bağlamı karışabilir)
- **Maç-içi AUC:** hileci vs aynı hileci maçındaki işaretlenmemiş oyuncu (bağlama kapalı; etiket gürültüsü → alt sınır)
- **Dengeli AUC** = ikisinin ortalaması → tüm seçimlerin ölçütü.

## 2. Kısayol öğrenme tuzağı ve deney tasarımı
45 maçlık ilk denemede dev CV ≈ 0.97 iken test ≈ 0.6 çıktı. Sebebi: yalnız hilecisiz maçlardan negatif alınınca
(`clean_matches`) model "bu maçta hileci var mı?" sorusunu öğreniyor; hileci maçlarındaki dürüst oyuncular da
farklı davranıyor (hilecilerin kurbanı). Teşhis ve çözüm dev verisiyle yapıldı:

![kısayol](figures/shortcut_diagnostic.png)

| Strateji | Feature seti | Dengeli AUC | Çapraz AUC | Maç-içi AUC | Dürüstlerde maç-tipi AUC |
|---|---|---|---|---|---|
| all | both | 0.894 | 0.860 | 0.929 | 0.531 |
| all | raw | 0.897 | 0.858 | 0.935 | 0.493 |
| all | relative | 0.895 | 0.861 | 0.929 | 0.505 |
| clean_matches | both | 0.881 | 0.867 | 0.894 | 0.602 |
| clean_matches | raw | 0.884 | 0.859 | 0.908 | 0.566 |
| clean_matches | relative | 0.878 | 0.865 | 0.891 | 0.595 |

**Seçilen tasarım: strateji `all`, feature seti `raw`** (ölçüt: dengeli AUC (çapraz+maç-içi)/2, dev 5-fold).
`rel_*` feature'ları = oyuncunun değeri − aynı round'daki tüm oyuncuların medyanı.

![tasarım](figures/design_grid.png)

## 3. Feature mühendisliği ve analizi
4 aile: nişan kinematiği, **nişangah–düşman açısı (yeni; pozisyon + bakış açısından geometrik hesap, doğrulama:
kill anında medyan 0.93°)**, çatışma sayıları, çatışma oranları; her biri ham + göreli.
- Dev'de atılan (>%50 eksik): ['xhair_vis_err_median', 'prefire_err_median', 'time_to_target_median', 'prehit_err_median', 'head_hit_ratio', 'reaction_time_median', 'kill_distance_mean', 'prekill_flick_mean']; yarı-sabit: yok
- Gereksiz çiftler (|rho|>0.85): 9

### En ayırt edici 12 feature (round düzeyi, dev eğitim satırları)
| feature | auc | direction | aciklama |
|---|---|---|---|
| accuracy | 0.668 | hilecide yüksek | İsabet / atış |
| airborne_ratio | 0.638 | hilecide yüksek | Havada geçen tick oranı |
| died | 0.363 | hilecide düşük | Round'da öldü mü (0/1) |
| survival_ratio | 0.635 | hilecide yüksek | Round'un canlı geçirilen oranı |
| hidden_track_ratio | 0.629 | hilecide yüksek | Görünmeyen düşman varken nişangahın ona <10° olduğu tick oranı |
| xhair_hidden_err_median | 0.373 | hilecide düşük | Görünmeyen (duvar arkası) düşmana nişangah açısı (medyan °) |
| unseen_first_hits | 0.624 | hilecide yüksek | Görmeden çatışma başlatan isabet |
| unspotted_kills | 0.622 | hilecide yüksek | Kurbanı görmeden kill |
| head_hits | 0.614 | hilecide yüksek | Kafa isabeti |
| hs_kills | 0.609 | hilecide yüksek | Headshot kill |
| kills | 0.594 | hilecide yüksek | Kill sayısı |
| wallbang_kills | 0.592 | hilecide yüksek | Duvar delerek kill |

![tek değişkenli](figures/feature_univariate_auc.png)

### Kaç feature?
**k = 12** (en iyi k = 16; kural: 1-SE kuralı, KNN/RF/XGB ort. dengeli AUC, 3x5 gruplu CV (dev)).
Seçilenler: `accuracy`, `airborne_ratio`, `hidden_track_ratio`, `survival_ratio`, `xhair_hidden_err_median`, `unspotted_kills`, `unseen_first_hits`, `shots`, `velocity_mean`, `hs_kills`, `damage`, `wallbang_kills`

![k eğrisi](figures/feature_k_curve.png)

## 4. Dev'de model karşılaştırması (5x5 tekrarlı gruplu CV)
Hiperparametreler (küçük grid, iç CV): `{'KNN': {'n_neighbors': 15, 'weights': 'distance'}, 'RandomForest': {'max_depth': 6, 'min_samples_leaf': 1}, 'XGBoost': {'learning_rate': 0.05, 'max_depth': 2}, 'IsolationForest': {}}`

| Model | Dengeli AUC | Çapraz AUC | Maç-içi AUC | Çapraz PR-AUC |
|---|---|---|---|---|
| IsolationForest | 0.765 ± 0.034 | 0.677 ± 0.043 | 0.853 ± 0.031 | 0.537 ± 0.045 |
| KNN | 0.889 ± 0.031 | 0.852 ± 0.043 | 0.925 ± 0.026 | 0.684 ± 0.077 |
| RandomForest | 0.894 ± 0.029 | 0.847 ± 0.043 | 0.941 ± 0.020 | 0.684 ± 0.073 |
| XGBoost | 0.893 ± 0.029 | 0.847 ± 0.044 | 0.940 ± 0.021 | 0.686 ± 0.077 |

İkili karşılaştırma — Nadeau-Bengio düzeltilmiş t-testi + Holm (dengeli AUC):

| A | B | fark_ort | p | p_holm | anlamli_0.05 |
|---|---|---|---|---|---|
| KNN | RandomForest | -0.0051 | 0.3039 | 0.9117 | False |
| KNN | XGBoost | -0.0044 | 0.4171 | 0.9117 | False |
| KNN | IsolationForest | 0.1240 | 0.0000 | 0.0001 | True |
| RandomForest | XGBoost | 0.0007 | 0.6884 | 0.9117 | False |
| RandomForest | IsolationForest | 0.1291 | 0.0000 | 0.0001 | True |
| XGBoost | IsolationForest | 0.1284 | 0.0000 | 0.0001 | True |

![karşılaştırma](figures/compare_models.png)

## 5. Dokunulmamış test seti
| Yöntem | Dengeli AUC | Çapraz ROC-AUC | Çapraz PR-AUC | PR-AUC %95 CI | Maç-içi AUC | F1 | Precision | Recall | FPR |
|---|---|---|---|---|---|---|---|---|---|
| KNN | 0.891 | 0.820 | 0.584 | [0.391, 0.800] | 0.961 | 0.683 | 0.576 | 0.840 | 0.312 |
| RandomForest | 0.882 | 0.815 | 0.597 | [0.412, 0.802] | 0.950 | 0.698 | 0.565 | 0.914 | 0.356 |
| XGBoost | 0.881 | 0.814 | 0.590 | [0.401, 0.792] | 0.948 | 0.682 | 0.554 | 0.889 | 0.362 |
| Kural: accuracy | 0.847 | 0.787 | 0.590 | [0.390, 0.791] | 0.907 | 0.630 | 0.563 | 0.716 | 0.281 |
| Kural: kd | 0.844 | 0.761 | 0.547 | [0.377, 0.734] | 0.927 | 0.598 | 0.534 | 0.679 | 0.300 |
| Kural: head_hit_ratio | 0.788 | 0.753 | 0.527 | [0.335, 0.723] | 0.824 | 0.609 | 0.570 | 0.654 | 0.250 |
| IsolationForest | 0.782 | 0.717 | 0.514 | [0.355, 0.696] | 0.847 | 0.618 | 0.567 | 0.679 | 0.263 |
| Kural: unspotted_kill_ratio | 0.766 | 0.700 | 0.450 | [0.278, 0.657] | 0.833 | 0.600 | 0.504 | 0.741 | 0.369 |
| Kural: hidden_track_ratio | 0.757 | 0.704 | 0.506 | [0.321, 0.725] | 0.810 | 0.592 | 0.504 | 0.716 | 0.356 |
| Kural: unseen_first_hit_ratio | 0.740 | 0.675 | 0.436 | [0.261, 0.649] | 0.805 | 0.564 | 0.446 | 0.765 | 0.481 |

- En iyi model **KNN**; en iyi tek-istatistik kuralı **Kural: accuracy**.
- Hilecisiz maçlardaki dürüst oyuncularda yanlış alarm: **0.312**; en yüksek K/D'li %20'de: **0.750**
  (skor–K/D korelasyonu r = 0.44).
- Hileci maçlarındaki **etiketsiz** 109 oyuncunun **%10.1**'i işaretlendi.

![test ROC/PR](figures/test_roc_pr.png)

### Kaç round'da yakalarız?
![round](figures/test_rounds_to_detection.png)

### Açıklanabilirlik
![önem](figures/test_feature_importance.png)

Oyuncu bazında tahmin + XGBoost gerekçeleri: `outputs/metrics/test_player_predictions.csv`; demo: `outputs/demo_data.json`.

## 6. Kısıtlar
- Örneklem 200/795 maç; parquet ≤ 45 MB filtresi daha kısa demoları seçer.
- Etiket gürültüsü (yukarıda); hilecinin her round'u pozitif sayıldı (hile her round'da görünmeyebilir).
- Maçlar arası çeşitlilik çok büyük (ör. round başına atış 6–180); bazı demolarda olay kaydı eksik olabilir.
- `approximate_spotted_by` yaklaşık bir görüş bilgisidir.
- Isolation Forest denetimsizdir (yalnız negatif satırlara fit): diğer üçüyle aynı bilgiyle yarışmaz.
