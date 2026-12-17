# CS2 Hile Tespiti — Pilot Rapor (otomatik üretildi)

## 1. Veri
- Kaynak: HuggingFace `CS2CD/CS2CD.Counter-Strike_2_Cheat_Detection` (CC-BY-4.0), 795 maç (317 hileci içeren, 478 hilecisiz).
- Pilot örneklem: 45 maç (seed=42), 446 oyuncu-maç örneği, 121 hileci etiketi.
- Örnek birimi: **bir oyuncunun bir maçtaki davranışı**. Etiket: maç JSON'undaki `cheaters` listesi (VAC banlı).
- Birincil etiket stratejisi: `clean_matches` → 259 örnek (120 pozitif, %46.3).
- Not: veri kartına göre hileci maçlarındaki "temiz" etiketinin kesinliği yalnızca %55.6; bu yüzden birincil
  deneyde negatifler hilecisiz maçlardan alındı, diğer strateji duyarlılık analizi olarak raporlandı.

## 2. Ön işleme
- Eksik oranı >%50 → atıldı: yok
- Yarı-sabit (tek değer >%95) → atıldı: yok
- Normalizasyon: median imputation + Yeo-Johnson + z-score (her CV fold'unda sadece train'e fit).

## 3. Feature analizi
- 31 aday feature; 21 tanesi Mann-Whitney (BH düzeltmeli) p<0.05.
- Tek başına en güçlü feature: `head_hit_ratio` (AUC=0.845, hilecide yüksek).
- Gereksiz çiftler (|rho|>0.85): [['aim_speed_mean', 'aim_speed_p95', 0.966], ['aim_speed_mean', 'aim_speed_p99', 0.887], ['aim_accel_p95', 'aim_accel_mean', 0.957], ['kills_per_round', 'adr', 0.946]]
- **Seçilen feature sayısı: k=8** (en iyi k=8; kural: 1-SE kuralı, KNN/RF/XGB ort. PR-AUC, 3x5 gruplu CV).
- Seçilen feature'lar: `head_hit_ratio`, `deaths_per_round`, `accuracy`, `reaction_unspotted_hit_ratio`, `kd_ratio`, `unspotted_kill_ratio`, `airborne_ratio`, `hs_kill_ratio`

![k eğrisi](figures/feature_k_curve.png)
![tek değişkenli](figures/feature_univariate_auc.png)

### İlk 15 feature (tek değişkenli)
| feature | auc | direction | p_adj_BH | mutual_info |
|---|---|---|---|---|
| head_hit_ratio | 0.845 | hilecide yüksek | 0.000 | 0.162 |
| reaction_unspotted_hit_ratio | 0.820 | hilecide yüksek | 0.000 | 0.165 |
| accuracy | 0.803 | hilecide yüksek | 0.000 | 0.167 |
| deaths_per_round | 0.203 | hilecide düşük | 0.000 | 0.192 |
| unspotted_kill_ratio | 0.794 | hilecide yüksek | 0.000 | 0.160 |
| kd_ratio | 0.787 | hilecide yüksek | 0.000 | 0.186 |
| hs_kill_ratio | 0.707 | hilecide yüksek | 0.000 | 0.088 |
| wallbang_kill_ratio | 0.707 | hilecide yüksek | 0.000 | 0.040 |
| airborne_ratio | 0.688 | hilecide yüksek | 0.000 | 0.118 |
| reaction_time_median | 0.341 | hilecide düşük | 0.000 | 0.098 |
| adr | 0.654 | hilecide yüksek | 0.000 | 0.054 |
| aim_speed_p99 | 0.354 | hilecide düşük | 0.000 | 0.008 |
| aim_still_ratio | 0.639 | hilecide yüksek | 0.000 | 0.000 |
| kills_per_round | 0.638 | hilecide yüksek | 0.000 | 0.082 |
| kill_distance_mean | 0.635 | hilecide yüksek | 0.000 | 0.038 |

## 4. Model sonuçları (gruplu 5-fold CV, grup = maç)
### Birincil: `clean_matches`
| Model | ROC-AUC | ± | PR-AUC | ± | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| XGBoost | 0.885 | 0.056 | 0.865 | 0.067 | 0.772 | 0.761 | 0.757 |
| RandomForest | 0.883 | 0.054 | 0.851 | 0.072 | 0.784 | 0.810 | 0.790 |
| KNN | 0.881 | 0.059 | 0.845 | 0.083 | 0.812 | 0.793 | 0.799 |
| IsolationForest | 0.855 | 0.049 | 0.826 | 0.038 | 0.730 | 0.775 | 0.748 |

![ROC/PR](figures/roc_pr_clean_matches.png)

### Duyarlılık: diğer strateji
`all`

| Model | ROC-AUC | ± | PR-AUC | ± | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| XGBoost | 0.930 | 0.035 | 0.842 | 0.122 | 0.766 | 0.788 | 0.762 |
| RandomForest | 0.926 | 0.036 | 0.836 | 0.127 | 0.777 | 0.837 | 0.796 |
| KNN | 0.911 | 0.039 | 0.804 | 0.155 | 0.796 | 0.690 | 0.727 |
| IsolationForest | 0.867 | 0.032 | 0.741 | 0.063 | 0.658 | 0.748 | 0.691 |

![ROC/PR](figures/roc_pr_all.png)

![önemler](figures/model_feature_importance.png)

## 5. Kısıtlar
- Pilot örneklem küçük; güven aralıkları geniş (± sütunu fold'lar arası std).
- Etiket gürültüsü: VAC banı yalnızca yakalanan hilecileri kapsar; hilecisiz maç etiketleri doğrulanmamış (~%97.2 temiz).
- `approximate_spotted_by` yaklaşık bir görüş bilgisidir; görüş tabanlı feature'lar bu yaklaşıklığı taşır.
- Isolation Forest denetimsizdir; denetimli modellerle aynı koşulda kıyaslanırken bu not edilmelidir.
