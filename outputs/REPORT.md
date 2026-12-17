# CS2 Hile Tespiti — 4 Klasik Algoritma ile Oyuncu-Round Analizi

*`python run_pipeline.py` ile otomatik üretilir. Karar günlüğü: `memory/EPISODIC_MEMORY.md`, adım logları: `logs/`.*

## 1. Veri ve deney düzeni
- Kaynak: HuggingFace `CS2CD/CS2CD.Counter-Strike_2_Cheat_Detection` (CC-BY-4.0), toplam 795 maç.
- İndirilen örneklem: 187 maç (seed=42), 19,602 oyuncu-round, 1864 oyuncu-maç,
  464 VAC banlı hileci.
- **Veri kalitesi filtresi:** lobi genelinde kill başına atış < 3 olan 37 maç
  (26 hileci, 11 temiz) çıkarıldı: bu maçlarda `weapon_fire`
  olayları eksik loglanmış, isabet oranı yapay şişiyor (gerçekçi değer 6+). Ayrıca 3 round'dan kısa maçlar çıkarıldı.
- **Analiz verisi:** 146 maç, **15,775 oyuncu-round**, 1458 oyuncu-maç, 303 hileci.
- Örnek birimi **oyuncu-round**; etiket oyuncu bazlı. Round skorları oyuncuya `mean` ile birleştirilir
  (mean, median, p75, top3_mean, max arasından dev CV ile seçildi).
- **Dokunulmamış test seti:** 29 maç (maç düzeyinde %20); tüm kararlar
  117 dev maçında verildi.
- Normalizasyon: median imputation + Yeo-Johnson + z-score (dev'e fit); her CV fold'unda yalnız train'e fit.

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

| Strateji | Feature seti | Dengeli AUC | Çapraz AUC | Maç-içi AUC | Dürüstlerde maç-tipi AUC |
|---|---|---|---|---|---|
| all | both | 0.893 | 0.862 | 0.924 | 0.522 |
| all | raw | 0.894 | 0.860 | 0.928 | 0.493 |
| all | relative | 0.889 | 0.859 | 0.919 | 0.491 |
| clean_matches | both | 0.874 | 0.861 | 0.887 | 0.600 |
| clean_matches | raw | 0.879 | 0.859 | 0.898 | 0.567 |
| clean_matches | relative | 0.873 | 0.862 | 0.884 | 0.598 |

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
| accuracy | 0.653 | hilecide yüksek | İsabet / atış |
| died | 0.350 | hilecide düşük | Round'da öldü mü (0/1) |
| survival_ratio | 0.647 | hilecide yüksek | Round'un canlı geçirilen oranı |
| unseen_first_hits | 0.619 | hilecide yüksek | Görmeden çatışma başlatan isabet |
| unspotted_kills | 0.618 | hilecide yüksek | Kurbanı görmeden kill |
| head_hits | 0.612 | hilecide yüksek | Kafa isabeti |
| hs_kills | 0.609 | hilecide yüksek | Headshot kill |
| hidden_track_ratio | 0.606 | hilecide yüksek | Görünmeyen düşman varken nişangahın ona <10° olduğu tick oranı |
| airborne_ratio | 0.604 | hilecide yüksek | Havada geçen tick oranı |
| xhair_hidden_err_median | 0.397 | hilecide düşük | Görünmeyen (duvar arkası) düşmana nişangah açısı (medyan °) |
| kills | 0.594 | hilecide yüksek | Kill sayısı |
| damage | 0.589 | hilecide yüksek | Verilen hasar |

![tek değişkenli](figures/feature_univariate_auc.png)

### Kaç feature?
**k = 10** (en iyi k = 12; kural: 1-SE kuralı, KNN/RF/XGB ort. dengeli AUC, 3x5 gruplu CV (dev)).
Seçilenler: `survival_ratio`, `accuracy`, `airborne_ratio`, `hidden_track_ratio`, `xhair_hidden_err_median`, `unspotted_kills`, `head_hits`, `damage`, `velocity_mean`, `shots`

![k eğrisi](figures/feature_k_curve.png)

## 4. Dev'de model karşılaştırması (5x5 tekrarlı gruplu CV)
Hiperparametreler (küçük grid, iç CV): `{'KNN': {'n_neighbors': 15, 'weights': 'distance'}, 'RandomForest': {'max_depth': 6, 'min_samples_leaf': 1}, 'XGBoost': {'learning_rate': 0.05, 'max_depth': 3}, 'IsolationForest': {}}`

| Model | Dengeli AUC | Çapraz AUC | Maç-içi AUC | Çapraz PR-AUC |
|---|---|---|---|---|
| IsolationForest | 0.747 ± 0.030 | 0.682 ± 0.041 | 0.812 ± 0.024 | 0.493 ± 0.049 |
| KNN | 0.884 ± 0.025 | 0.850 ± 0.032 | 0.917 ± 0.025 | 0.645 ± 0.057 |
| RandomForest | 0.891 ± 0.020 | 0.851 ± 0.029 | 0.931 ± 0.019 | 0.643 ± 0.056 |
| XGBoost | 0.896 ± 0.018 | 0.859 ± 0.030 | 0.933 ± 0.018 | 0.652 ± 0.058 |

İkili karşılaştırma — Nadeau-Bengio düzeltilmiş t-testi + Holm (dengeli AUC):

| A | B | fark_ort | p | p_holm | anlamli_0.05 |
|---|---|---|---|---|---|
| KNN | RandomForest | -0.0070 | 0.2788 | 0.3509 | False |
| KNN | XGBoost | -0.0126 | 0.0512 | 0.1535 | False |
| KNN | IsolationForest | 0.1365 | 0.0000 | 0.0000 | True |
| RandomForest | XGBoost | -0.0056 | 0.1754 | 0.3509 | False |
| RandomForest | IsolationForest | 0.1435 | 0.0000 | 0.0000 | True |
| XGBoost | IsolationForest | 0.1491 | 0.0000 | 0.0000 | True |

![karşılaştırma](figures/compare_models.png)

## 5. Dokunulmamış test seti
| Yöntem | Dengeli AUC | Çapraz ROC-AUC | Çapraz PR-AUC | PR-AUC %95 CI | Maç-içi AUC | F1 | Precision | Recall | FPR |
|---|---|---|---|---|---|---|---|---|---|
| XGBoost | 0.870 | 0.803 | 0.466 | [0.282, 0.714] | 0.938 | 0.597 | 0.455 | 0.868 | 0.367 |
| KNN | 0.870 | 0.791 | 0.454 | [0.269, 0.713] | 0.948 | 0.573 | 0.433 | 0.849 | 0.393 |
| RandomForest | 0.866 | 0.796 | 0.463 | [0.279, 0.714] | 0.935 | 0.609 | 0.469 | 0.868 | 0.347 |
| Kural: kd | 0.845 | 0.768 | 0.468 | [0.292, 0.679] | 0.921 | 0.560 | 0.486 | 0.660 | 0.247 |
| Kural: accuracy | 0.829 | 0.766 | 0.482 | [0.276, 0.726] | 0.892 | 0.548 | 0.479 | 0.642 | 0.247 |
| IsolationForest | 0.793 | 0.740 | 0.429 | [0.263, 0.638] | 0.847 | 0.551 | 0.447 | 0.717 | 0.313 |
| Kural: head_hit_ratio | 0.781 | 0.741 | 0.436 | [0.241, 0.666] | 0.822 | 0.500 | 0.460 | 0.547 | 0.227 |
| Kural: unspotted_kill_ratio | 0.773 | 0.711 | 0.378 | [0.218, 0.577] | 0.834 | 0.542 | 0.429 | 0.736 | 0.347 |
| Kural: unseen_first_hit_ratio | 0.752 | 0.683 | 0.360 | [0.197, 0.587] | 0.820 | 0.500 | 0.374 | 0.755 | 0.447 |
| Kural: hidden_track_ratio | 0.722 | 0.673 | 0.377 | [0.217, 0.618] | 0.770 | 0.500 | 0.402 | 0.660 | 0.347 |

- En iyi model **XGBoost**; en iyi tek-istatistik kuralı **Kural: kd**.
- Hilecisiz maçlardaki dürüst oyuncularda yanlış alarm: **0.367**; en yüksek K/D'li %20'de: **0.800**
  (skor–K/D korelasyonu r = 0.60).
- Hileci maçlarındaki **etiketsiz** 87 oyuncunun **%18.4**'i işaretlendi.
- Düşük yanlış alarm çalışma noktaları (XGBoost, temiz-maç oyuncularına göre): FPR ≤ %5 → recall **0.08**; FPR ≤ %10 → recall **0.32**; FPR ≤ %20 → recall **0.55**.
  → Otomatik ban için yetersiz; **inceleme kuyruğu (triyaj)** için uygun.

### Duyarlılık analizi: kalite filtresi sonucu değiştiriyor mu?
| Yöntem | Dengeli AUC (filtreli) | Dengeli AUC (filtresiz) | Maç-içi (filtreli) | Maç-içi (filtresiz) |
|---|---|---|---|---|
| XGBoost | 0.870 | 0.881 | 0.938 | 0.948 |
| KNN | 0.870 | 0.891 | 0.948 | 0.961 |
| RandomForest | 0.866 | 0.882 | 0.935 | 0.950 |
| Kural: kd | 0.845 | 0.844 | 0.921 | 0.927 |
| Kural: accuracy | 0.829 | 0.847 | 0.892 | 0.907 |
| IsolationForest | 0.793 | 0.782 | 0.847 | 0.847 |
| Kural: head_hit_ratio | 0.781 | 0.788 | 0.822 | 0.824 |
| Kural: unspotted_kill_ratio | 0.773 | 0.766 | 0.834 | 0.833 |
| Kural: unseen_first_hit_ratio | 0.752 | 0.740 | 0.820 | 0.805 |
| Kural: hidden_track_ratio | 0.722 | 0.757 | 0.770 | 0.810 |

Sıralama ve büyüklük korunuyor; ana sonuç filtreye bağlı değil.

![test ROC/PR](figures/test_roc_pr.png)

### Kaç round'da yakalarız?
![round](figures/test_rounds_to_detection.png)

### Açıklanabilirlik
![önem](figures/test_feature_importance.png)

Oyuncu bazında tahmin + XGBoost gerekçeleri: `outputs/metrics/test_player_predictions.csv`; demo: `outputs/demo_data.json`.

## 6. Sağlamlık analizleri (`src/robustness.py`)
Sunumda zayıf görünebilecek her nokta için tekrar üretilebilir bir tablo. Test seti burada yalnız **raporlama** için
kullanılır; hiçbir seçim yapılmaz.

### 6.1 Yanlış değerlendirme düzenleri ne kadar iyimser? (XGBoost)
| Değerlendirme düzeni | Ölçüt | CV tahmini | Test (aynı ölçüt) | İyimserlik | Test maç-içi | Test dengeli |
|---|---|---|---|---|---|---|
| Rastgele round bölme (aynı oyuncu iki tarafta) | round ROC-AUC | 0.798 | 0.764 | 0.034 | 0.938 | 0.871 |
| Maç gruplu, yalnız temiz etiket, yalnız çapraz AUC (pilot v1) | çapraz AUC | 0.856 | 0.789 | 0.067 | 0.902 | 0.846 |
| Maç gruplu, tüm oyuncular, dengeli AUC (bu çalışma) | dengeli AUC | 0.893 | 0.871 | 0.023 | 0.938 | 0.871 |

İyimserlik = CV tahmini − aynı ölçütle test. Pilot v1 düzeni (yalnız temiz etiket + yalnız çapraz AUC) testte en çok
düşüyor; bu çalışmanın düzeninde CV ile test arasındaki fark en küçük.

### 6.2 Makine öğrenmesi K/D kuralından gerçekten iyi mi?
Test dengeli AUC, maç düzeyinde eşleştirilmiş bootstrap (1000 tekrar).
| Model | Dengeli AUC | K/D kuralı | Fark | %95 GA | P(model > K/D) |
|---|---|---|---|---|---|
| KNN | 0.870 | 0.845 | 0.026 | [-0.020, +0.073] | 0.871 |
| RandomForest | 0.866 | 0.845 | 0.022 | [-0.021, +0.063] | 0.865 |
| XGBoost | 0.871 | 0.845 | 0.028 | [-0.021, +0.074] | 0.883 |

Üç model de ortalamada K/D kuralının önünde (en büyük fark XGBoost: +0.028), ama **%95 güven aralıkları
sıfırı içeriyor**: 29 maçlık test setiyle bu üstünlük istatistiksel olarak kanıtlanamıyor. Dev'deki 5×5 CV ile birlikte
okunmalı.

### 6.3 Nişangah feature'larına ne oldu?
| Feature | Durum | Round eksik | Round AUC | Oyuncu eksik | Oyuncu AUC |
|---|---|---|---|---|---|
| xhair_vis_err_median | elendi: eksik > %50 | 0.509 | nan | 0.044 | 0.400 |
| xhair_hidden_err_median | seçildi (sıra 5) | 0.094 | 0.398 | 0.003 | 0.276 |
| hidden_track_ratio | seçildi (sıra 4) | 0.105 | 0.606 | 0.003 | 0.728 |
| prefire_err_median | elendi: eksik > %50 | 0.509 | nan | 0.044 | 0.378 |
| time_to_target_median | elendi: eksik > %50 | 0.574 | nan | 0.068 | 0.383 |
| prehit_err_median | elendi: eksik > %50 | 0.545 | nan | 0.060 | 0.503 |

Round düzeyinde görünürlük olayı çoğu round'da olmadığı için dört feature %50+ eksik ve elendi; oyuncu düzeyinde ise
eksik oranı %5–7 ve sinyal var. Bunları birikimli medyanla (o round'a kadarki gözlemler) geri kazanma denemesi, yalnız dev'de:
| Feature seti | dengeli | dengeli_std | capraz | mac_ici | kisayol |
|---|---|---|---|---|---|
| seçilen 10 feature | 0.895 | 0.031 | 0.858 | 0.931 | 0.512 |
| + 4 birikimli nişangah feature'ı | 0.874 | 0.039 | 0.841 | 0.908 | 0.477 |

Eklemek dev CV'yi düşürüyor: bilgi mevcut feature'larla örtüşüyor. Elemek doğru karardı.

<details><summary>Tüm aday feature'ların durumu</summary>

| Feature | Durum | Round eksik oranı | Round AUC |
|---|---|---|---|
| aim_speed_mean | seçilmedi (sıra 14) | 0.000 | 0.466 |
| aim_speed_p95 | elendi: gereksiz (aim_speed_mean ile ρ=0.95) | 0.000 | 0.455 |
| aim_speed_p99 | seçilmedi (sıra 12) | 0.000 | 0.440 |
| aim_accel_p95 | elendi: gereksiz (aim_speed_mean ile ρ=0.86) | 0.000 | 0.484 |
| snap_rate | seçilmedi (sıra 16) | 0.070 | 0.460 |
| aim_still_ratio | seçilmedi (sıra 15) | 0.000 | 0.525 |
| velocity_mean | seçildi (sıra 9) | 0.000 | 0.576 |
| airborne_ratio | seçildi (sıra 3) | 0.000 | 0.604 |
| mouse_active_ratio | seçilmedi (sıra 17) | 0.000 | 0.492 |
| aim_no_mouse_ratio | seçilmedi (sıra 18) | 0.000 | 0.505 |
| survival_ratio | seçildi (sıra 1) | 0.000 | 0.647 |
| xhair_vis_err_median | elendi: eksik > %50 | 0.509 | nan |
| xhair_hidden_err_median | seçildi (sıra 5) | 0.094 | 0.398 |
| hidden_track_ratio | seçildi (sıra 4) | 0.105 | 0.606 |
| prefire_err_median | elendi: eksik > %50 | 0.509 | nan |
| time_to_target_median | elendi: eksik > %50 | 0.574 | nan |
| prehit_err_median | elendi: eksik > %50 | 0.545 | nan |
| kills | elendi: diğer | 0.000 | 0.594 |
| hs_kills | elendi: diğer | 0.000 | 0.609 |
| unspotted_kills | seçildi (sıra 6) | 0.000 | 0.618 |
| wallbang_kills | seçilmedi (sıra 13) | 0.000 | 0.575 |
| died | elendi: gereksiz (survival_ratio ile ρ=-0.92) | 0.000 | 0.350 |
| damage | seçildi (sıra 8) | 0.000 | 0.589 |
| shots | seçildi (sıra 10) | 0.000 | 0.451 |
| gun_hits | elendi: gereksiz (damage ile ρ=0.91) | 0.000 | 0.540 |
| head_hits | seçildi (sıra 7) | 0.000 | 0.612 |
| first_hits | elendi: gereksiz (damage ile ρ=0.93) | 0.000 | 0.569 |
| unseen_first_hits | seçilmedi (sıra 11) | 0.000 | 0.619 |
| accuracy | seçildi (sıra 2) | 0.384 | 0.653 |
| head_hit_ratio | elendi: eksik > %50 | 0.545 | nan |
| reaction_time_median | elendi: eksik > %50 | 0.733 | nan |
| kill_distance_mean | elendi: eksik > %50 | 0.675 | nan |
| prekill_flick_mean | elendi: eksik > %50 | 0.675 | nan |
</details>

### 6.4 Kalite filtresi test setine bakılarak mı seçildi?
Sorun test hataları incelenirken fark edildi; bu yüzden filtrenin dev ve testi eşit etkilediğini ve eşiğe duyarlılığı
gösteriyoruz:
| Eşik (atış/kill) | Dev'den çıkan | Test'ten çıkan | Hileci maçı | Temiz maç |
|---|---|---|---|---|
| 2.000 | 4/149 (%3) | 2/38 (%5) | 3 | 3 |
| 2.500 | 24/149 (%16) | 3/38 (%8) | 19 | 8 |
| 3.000 | 30/149 (%20) | 7/38 (%18) | 26 | 11 |
| 3.500 | 36/149 (%24) | 8/38 (%21) | 28 | 16 |
| 4.000 | 41/149 (%28) | 9/38 (%24) | 34 | 16 |

Eşik 3'te dev maçlarının %20'si, test maçlarının %18'i çıkıyor; sorun dev'de de aynı oranda var. Filtre test skorlarını
artırmadı (bkz. 5. bölüm duyarlılık tablosu: filtreli sonuçlar biraz daha düşük).

### 6.5 Örneklem temsili mi?
| klasor | toplam | boyut_filtresi | medyan_mb_tum | medyan_mb_ornek | indirilen | analizde | analizde_test | medyan_round |
|---|---|---|---|---|---|---|---|---|
| with_cheater_present | 317 | 174 | 41.550 | 29.290 | 100 | 72 | 14 | 13.000 |
| no_cheater_present | 478 | 88 | 72.030 | 29.640 | 88 | 74 | 15 | 13.000 |

Hilecisiz klasörde 478 maçın yalnız 88'i dosya boyutu filtresinden geçiyor ve örneklemin medyan dosya boyutu tüm
klasörün yarısından küçük. Örneklem kısa maçlara kayık; sonuçlar tam veri setine genellenirken dikkatli olunmalı.

### 6.6 Hangi feature'lar maç koşullarına bağlı? "Havada süre" ne anlatıyor?
Dürüst oyuncularda varyansın maçlar arası payı (yüksek = feature maç koşullarından/kayıttan etkileniyor):
| Feature | Maçlar arası varyans payı | Hileci ort. | Hileci maçında dürüst ort. | Temiz maç ort. |
|---|---|---|---|---|
| velocity_mean | 0.160 | 151.318 | 121.626 | 143.977 |
| accuracy | 0.150 | 0.597 | 0.202 | 0.348 |
| airborne_ratio | 0.142 | 0.182 | 0.085 | 0.100 |
| shots | 0.140 | 3.139 | 4.897 | 7.135 |
| xhair_hidden_err_median | 0.083 | 24.247 | 36.216 | 29.155 |
| hidden_track_ratio | 0.079 | 0.352 | 0.235 | 0.271 |
| damage | 0.072 | 153.721 | 34.655 | 90.944 |
| unspotted_kills | 0.069 | 0.577 | 0.055 | 0.234 |
| survival_ratio | 0.064 | 0.880 | 0.755 | 0.769 |
| head_hits | 0.049 | 0.808 | 0.158 | 0.408 |

`airborne_ratio` hilecilerde ~2 kat yüksek (bunny-hop scriptleri bilinen bir hile özelliği), ama varyansının %14'ü
maçlar arası. Çıkarıldığında:
| Feature seti | dengeli | capraz | mac_ici | kisayol |
|---|---|---|---|---|
| tüm 10 feature | 0.893 | 0.857 | 0.930 | 0.510 |
| airborne_ratio olmadan | 0.886 | 0.850 | 0.923 | 0.491 |

Etkisi küçük ve kısayol göstergesi değişmiyor: model sonucu bu feature'a dayanmıyor.

### 6.7 Kurallar da 5×5 CV'de: dev'de model − kural farkı (`src/strengthen.py`, T8)
Test 29 maç olduğu için 6.2'deki fark belirsiz kaldı. Aynı soruyu model karşılaştırmasındaki **aynı 25 dev fold'unda**
sorduk; kuralın yönü her fold'un eğitim kısmında belirlendi. Nadeau-Bengio düzeltilmiş t-testi + Holm:
| Model | Kural | Model AUC | Kural AUC | Fark | Modelin önde olduğu fold | p (Holm) | Anlamlı |
|---|---|---|---|---|---|---|---|
| XGBoost | Kural: K/D | 0.8961 | 0.8249 | 0.0712 | 1.0000 | 0.0006 | evet |
| XGBoost | Kural: isabet | 0.8961 | 0.8172 | 0.0789 | 1.0000 | 0.0000 | evet |
| RandomForest | Kural: K/D | 0.8905 | 0.8249 | 0.0657 | 1.0000 | 0.0004 | evet |
| RandomForest | Kural: isabet | 0.8905 | 0.8172 | 0.0733 | 1.0000 | 0.0000 | evet |
| KNN | Kural: K/D | 0.8835 | 0.8249 | 0.0586 | 1.0000 | 0.0076 | evet |
| KNN | Kural: isabet | 0.8835 | 0.8172 | 0.0663 | 1.0000 | 0.0006 | evet |
| IsolationForest | Kural: K/D | 0.7470 | 0.8249 | -0.0779 | 0.0800 | 0.0079 | evet |
| IsolationForest | Kural: isabet | 0.7470 | 0.8172 | -0.0702 | 0.0400 | 0.0079 | evet |

Denetimli üç model K/D kuralını dev'de +0.059 ile +0.071 arası farkla ve **25 fold'un
tamamında** geçiyor; fark Holm düzeltmesinden sonra anlamlı. Isolation Forest ise kuralların gerisinde.
**Okuma:** model > K/D bulgusu dev'de güçlü; tek test setinde (6.2) aynı yönde ama aralık geniş.

### 6.8 Tek bir bölmeye mi bağlıyız? Tekrarlı dev/test bölmesi (T9)
146 maç, maç tipine göre tabakalı olarak 5 farklı seed'le yeniden %80/%20 bölündü. Feature'lar, hiperparametreler ve
birleştirme yöntemi **sabit** tutuldu (bunlar orijinal dev'de seçildiği için yeni test kümelerinin bir kısmı o seçimleri
görmüş maçlardan oluşuyor: sonuçlar orijinal testten biraz iyimser olabilir).
| Bölme | XGBoost | RF | KNN | IF | K/D kuralı | XGB − K/D | Testte orijinal dev maçı |
|---|---|---|---|---|---|---|---|
| orijinal | 0.871 | 0.866 | 0.870 | 0.793 | 0.845 | 0.026 | 0.000 |
| seed 1 | 0.914 | 0.907 | 0.911 | 0.705 | 0.849 | 0.066 | 23.000 |
| seed 2 | 0.872 | 0.865 | 0.871 | 0.773 | 0.830 | 0.042 | 22.000 |
| seed 3 | 0.943 | 0.939 | 0.941 | 0.738 | 0.860 | 0.083 | 26.000 |
| seed 4 | 0.908 | 0.904 | 0.891 | 0.677 | 0.834 | 0.074 | 23.000 |
| seed 5 | 0.905 | 0.890 | 0.886 | 0.733 | 0.807 | 0.098 | 22.000 |
| ort | 0.902 | 0.895 | 0.895 | 0.737 | 0.837 | 0.065 | 19.333 |
| std | 0.028 | 0.028 | 0.027 | 0.043 | 0.018 | 0.027 | 9.585 |
| min | 0.871 | 0.865 | 0.870 | 0.677 | 0.807 | 0.026 | 0.000 |
| max | 0.943 | 0.939 | 0.941 | 0.793 | 0.860 | 0.098 | 26.000 |

Orijinal bölme 6 bölme içinde modeller için **en zor** olanı (XGBoost 0,870; diğerleri 0,872–0,943). Model − K/D farkı
bütün bölmelerde pozitif; ortalaması orijinal testteki farkın yaklaşık iki katı.

### 6.9 Önceden belirlenmiş triyaj çalışma noktası (T10)
Eşik, dev OOF skorlarında **temiz-maç oyuncularının %10'u** işaretlenecek şekilde seçildi
(`data/processed/operating_points.json`) ve testte bir kez uygulandı:
| Yöntem | Dev recall | Dev FPR | Test recall | Test FPR | Test precision | Testte işaretlenen |
|---|---|---|---|---|---|---|
| KNN | 0.512 | 0.100 | 0.547 | 0.207 | 0.483 | 60 |
| RandomForest | 0.456 | 0.100 | 0.509 | 0.180 | 0.500 | 55 |
| XGBoost | 0.476 | 0.100 | 0.528 | 0.173 | 0.518 | 54 |
| IsolationForest | 0.300 | 0.100 | 0.396 | 0.127 | 0.525 | 42 |
| Kural: K/D | 0.472 | 0.111 | 0.472 | 0.173 | 0.490 | 52 |

Testte gerçekleşen yanlış alarm oranı hedefin üstünde (%13–21): eşikler maçlar arası farklara karşı kırılgan.
Triyaj için hileci yakalama ~%50, işaretlenenlerin yaklaşık yarısı hileci; K/D kuralı benzer FPR'de daha az hileci yakalıyor.

### 6.10 Isolation Forest'a adil k (T11)
k = 10 denetimli modellerin ortalamasıyla seçilmişti. IF kendi k eğrisinden 1-SE kuralıyla seçince:
| Ayar | k | Dev 5×5 dengeli | Dev std | Test dengeli | Test çapraz | Test maç-içi |
|---|---|---|---|---|---|---|
| k=10 (ortak) | 10 | 0.747 | 0.029 | 0.793 | 0.740 | 0.847 |
| k=17 (IF'nin kendi 1-SE seçimi) | 17 | 0.788 | 0.018 | 0.837 | 0.781 | 0.893 |

IF kendi k'sıyla belirgin iyileşiyor, ama yine de denetimli modellerin ve K/D kuralının gerisinde. Sıralama değişmiyor.


## 7. Dış doğrulama: hiç görülmemiş yeni maçlar (`src/external.py`)
Örneklemde **olmayan** maçlardan seed 2026 ile 70 yeni maç seçildi
(klasör başına 35); boyut sınırı 45 MB yerine **120 MB**, böylece uzun maçlar da girdi
ve 6.5'teki örneklem kayıklığı doğrudan sınandı. Model, feature'lar, hiperparametreler, birleştirme ve eşikler dev'de
donduruldu; burada hiçbir şey seçilmedi. Aynı kalite ve minimum round filtresi uygulandı.
Filtre öncesi 70 maç.

| Yöntem | Dengeli AUC | Çapraz | Maç-içi | Dengeli (≤45 MB) | Maç (≤45) | Dengeli (>45 MB) | Maç (>45) |
|---|---|---|---|---|---|---|---|
| KNN | 0.907 | 0.933 | 0.882 | 0.863 | 10 | 0.902 | 57 |
| RandomForest | 0.912 | 0.931 | 0.892 | 0.873 | 10 | 0.904 | 57 |
| XGBoost | 0.906 | 0.935 | 0.877 | 0.864 | 10 | 0.901 | 57 |
| IsolationForest | 0.813 | 0.780 | 0.847 | 0.865 | 10 | 0.847 | 57 |
| Kural: K/D | 0.798 | 0.752 | 0.843 | 0.890 | 10 | 0.792 | 57 |

Model − K/D (dengeli AUC), maç düzeyi eşleştirilmiş bootstrap:
| Model | Fark | %95 GA | P(model > K/D) |
|---|---|---|---|
| KNN | 0.110 | [+0.063, +0.162] | 1.000 |
| RandomForest | 0.114 | [+0.063, +0.166] | 1.000 |
| XGBoost | 0.108 | [+0.058, +0.163] | 1.000 |
| IsolationForest | 0.016 | [-0.059, +0.092] | 0.668 |

Önceden seçilmiş %10 FPR eşiği (6.9) dış sette:
| Yöntem | recall | fpr_temiz | precision_capraz |
|---|---|---|---|
| KNN | 0.311 | 0.006 | 0.941 |
| RandomForest | 0.291 | 0.009 | 0.909 |
| XGBoost | 0.282 | 0.014 | 0.853 |
| IsolationForest | 0.272 | 0.026 | 0.757 |
| Kural: K/D | 0.252 | 0.017 | 0.812 |

**Okuma.**
- Donmuş modeller hiç görmedikleri maçlarda dengeli AUC 0.906 (XGBoost)
  veriyor; orijinal testten (0,870) düşük değil. Örneklem kayıklığı sonucu şişirmemiş.
- Model − K/D farkı burada **%95 aralığı sıfırı dışarıda bırakacak** kadar büyük. Tek testteki belirsizlik (6.2) ortadan kalkıyor.
- Uyarı: kullanılmamış kısa temiz maç kalmadığı için dış setteki temiz maçların hepsi uzun (>45 MB). "Uzun maç = temiz"
  kısayolunu dışlamak için ölçüt yalnız uzun maçlarda (hem hileci hem temiz maç var) da hesaplandı ("Dengeli (>45 MB)"):
  modeller orada da K/D'nin belirgin önünde. Maç-içi AUC (maç uzunluğundan bağımsız) da aynı yönde.
- Kısa grupta (≤45 MB) yalnız hileci maçları var; orada yalnız maç-içi AUC hesaplanabiliyor.
- Eşikler maçlar arası kayıyor: %10 hedefli eşik testte %17 FPR, dış sette ~%1 FPR verdi. Gerçek kullanımda eşik
  hedef kitleye göre yeniden ayarlanmalı.


## 8. Kısıtlar
- Örneklem 200/795 maç; parquet ≤ 45 MB filtresi daha kısa demoları seçer.
- Etiket gürültüsü (yukarıda). **Round etiketleri de gürültülü:** hilecinin her round'u pozitif sayıldı, ama hile her
  round'da açık olmayabilir (ör. yalnız kritik round'larda açılan hile). Oyuncu düzeyine birleştirme bunu kısmen telafi eder.
- **Aynı hesap birden fazla maçta olabilir:** veri setinde oyuncu kimlikleri maç başına anonim; aynı hileci hem dev'de hem
  testte yer alıyorsa ölçülemeyen bir sızıntı olur. Maç düzeyi bölme bunu engellemez, kontrol etmenin yolu yok.
- **CV tahminleri hafif iyimser:** feature sayısı, hiperparametreler ve birleştirme yöntemi tüm dev üzerinde seçildi
  (iç içe/nested CV yok); dev 5×5 CV skorları bu yüzden biraz şişik olabilir. Test ve dış doğrulama bundan etkilenmez.
- Maçlar arası çeşitlilik çok büyük; filtre sonrası da yanlış alarmlar birkaç temiz maçta kümeleniyor (maç düzeyi sapma).
- Model kısmen "iyi oynamayı" öğreniyor: temiz oyuncularda skor–K/D korelasyonu r = 0.60.
- `approximate_spotted_by` yaklaşık bir görüş bilgisidir.
- Isolation Forest denetimsizdir (yalnız negatif satırlara fit): diğer üçüyle aynı bilgiyle yarışmaz (kendi k'sıyla da: 6.10).
