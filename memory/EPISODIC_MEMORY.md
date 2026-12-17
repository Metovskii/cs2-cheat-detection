# Episodik Bellek — CS2 Hile Tespiti Projesi

Bu dosya projenin "ne yaptık, ne bulduk, neden böyle karar verdik" günlüğüdür.
Kayıtlar kronolojiktir. `run_pipeline.py` her adımın sonunda buraya otomatik kayıt ekler;
el ile alınan kararlar da `[KARAR]` / `[BULGU]` etiketleriyle buraya yazılır.
Makine-okunur adım kayıtları: `logs/runs.jsonl`; ayrıntılı loglar: `logs/run_*.log`.

---

### [2026-12-17 12:40] [KARAR] Proje kapsamı
Amaç: CS2CD veri setinin, 4 klasik algoritmayla (KNN, Random Forest, XGBoost, Isolation Forest)
oyuncu bazında hile tespiti için uygun olup olmadığını küçük bir örneklemle denemek.
Derin öğrenme / ağır hiperparametre araması kapsam dışı.

### [2026-12-17 12:44] [BULGU] Veri yapısı
- Her maç = 1 parquet (tick verisi: her tick'te 10 oyuncu satırı, 222 kolon) + 1 JSON (olaylar + meta).
- Etiket JSON'daki `cheaters` listesinde, oyuncu bazında (anonim steamid: Player_1..10).
- Tick'ler ardışık (64 tick/sn). Örnek maç (#100) 25 159 tick, 251 590 satır, ~19 MB.
- Tüm veri ~25 GB (795 maç). Pilot için ~45 maç yeterli.
- `usercmd_mouse_dx/dy` değerleri ±8176 civarında kırpılıyor; örnek maçta hileci oyuncunun
  tick'lerinin %99.99'unda mouse girdisi ≠ 0 (diğerlerinde ~%30). Gerçek sinyal mi, kayıt
  artefaktı mı belirsiz → feature olarak eklendi ama yorumda dikkat edilecek.

### [2026-12-17 12:45] [KARAR] Örnek birimi ve etiket stratejisi
- Örnek birimi: oyuncu-maç (her maçtan ~10 örnek). Tick'ler bu birime özetlenir.
- Veri kartı: hileci içeren maçlarda "temiz" etiketinin kesinliği yalnızca %55.6
  (yani işaretlenmemiş oyuncuların bir kısmı aslında hileci olabilir). Bu yüzden:
  * Birincil: pozitif = VAC banlı oyuncu; negatif = yalnızca hilecisiz maçlardaki oyuncular.
  * Duyarlılık: tüm işaretlenmemiş oyuncular negatif (gürültülü etiket).
- CV: StratifiedGroupKFold, grup = maç → aynı maçtan oyuncular train/test'e bölünmez.

### [2026-12-17 12:48] [BULGU] Tek maç testi (#100)
Hileci oyuncu (Player_9): kill'lerin %95'i kurban onu görmeden, %80'i duvar delerek,
isabet oranı %95, medyan reaksiyon 0.05 sn, K/D 20. Diğer oyuncularda bu değerler çok
daha düşük. Feature'lar sinyal taşıyor; en azından bariz (rage) hileciler için.

### [2026-12-17 12:55] (run 20261217_125135) Adım 1 — Örneklem indirildi

Seed=42; 30 hileci-içeren maç + 15 hilecisiz maç (parquet <= 45 MB). Liste: data/raw/sample_manifest.json. Tam veri 795 maç; bu bir pilot çalışma.

### [2026-12-17 12:56] (run 20261217_125554) Adım 2 — Feature çıkarımı

446 oyuncu-maç örneği (121 hileci etiketi) ve 31 aday feature üretildi (nişan kinematiği, kill-öncesi nişan, görüş/duvar, performans, hareket/girdi). Çıktı: data/processed/player_match_features.csv, sözlük: feature_dictionary.csv. Oyuncu-maç örnekleri 2000 canlı tick'ten azsa atıldı.

### [2026-12-17 12:56] (run 20261217_125554) Adım 3 — Temizlik ve normalizasyon

Negatif stratejisi: clean_matches → 269 örnek (121 pozitif). Atılan feature'lar: yüksek eksik [], yarı-sabit []. Kalan 31 feature. Birçok feature ağır kuyruklu (|skew|>1: 22 adet) olduğu için düz z-score yerine Yeo-Johnson + standardizasyon seçildi; KNN gibi mesafe tabanlı yöntemler için kritik. Eğitimde ölçekleme her fold'da yalnız train'e fit ediliyor (sızıntı yok).

### [2026-12-17 12:57] (run 20261217_125554) Adım 4 — Feature analizi ve k seçimi

19/31 feature istatistiksel olarak anlamlı (Mann-Whitney, BH p<0.05). En ayırt edici ilk 8 (AUC): head_hit_ratio=0.84; reaction_unspotted_hit_ratio=0.81; accuracy=0.80; kd_ratio=0.80; unspotted_kill_ratio=0.79; deaths_per_round=0.24; airborne_ratio=0.70; wallbang_kill_ratio=0.70. Gereksiz (|rho|>0.85) çiftler: 5. k eğrisi: en iyi k=8, 1-SE kuralıyla seçilen k=5 → ['head_hit_ratio', 'accuracy', 'kd_ratio', 'reaction_unspotted_hit_ratio', 'unspotted_kill_ratio']. Sıralama her fold'da yalnız train verisiyle yapıldı (seçim yanlılığı yok). Grafikler: outputs/figures/feature_*.png

### [2026-12-17 12:58] [BULGU] Örneklem yapısı ve karıştırıcı kontrolü
- 45 maç → 446 oyuncu-maç örneği, 121 hileci etiketi. Hileci maçlarında ortalama 4.0 hileci
  (medyan 4.5, max 7): hileciler çoğunlukla parti hâlinde.
- avg_rank dağılımı iki klasörde benzer (Silver–Master Guardian + Premier puanları) → belirgin rank karıştırıcısı yok.
- Hilecisiz maç demoları daha kısa (medyan 7 round vs 13). Round başına normalize edilmiş
  feature'lar kullanıldığı için etkisi sınırlı, ama raporda kısıt olarak yazılmalı.
- 1 round'luk demolar var (wi_291, no_455) → [KARAR] MIN_ROUNDS=3 filtresi eklendi.

### [2026-12-17 12:58] [BULGU] İlk analiz koşusu (tek 5-fold)
- 19/31 feature anlamlı. En güçlüler sonuç/görüş tabanlı: head_hit_ratio (AUC .84),
  reaction_unspotted_hit_ratio (.81), accuracy (.80), kd_ratio (.80), unspotted_kill_ratio (.79).
- Ham nişan kinematiği (açısal hız/ivme, snap, kill-öncesi flick) tek başına ZAYIF (AUC≈.45–.56).
  Yorum: tick başına açısal hız özetleri, ortalamada insan oyuncudan ayırt edilemiyor;
  hile daha çok "görmeden isabet / aşırı isabet" olarak görünür.
- k eğrisi düz ve gürültülü (SE≈0.05) → [KARAR] k seçimi 3x5 tekrarlı gruplu CV'ye çevrildi.

### [2026-12-17 12:58] (run 20261217_125830) Adım 3 — Temizlik ve normalizasyon

Negatif stratejisi: clean_matches → 259 örnek (120 pozitif). <3 round maçlar çıkarıldı: ['wi_291', 'no_455']. Atılan feature'lar: yüksek eksik [], yarı-sabit []. Kalan 31 feature. Birçok feature ağır kuyruklu (|skew|>1: 21 adet) olduğu için düz z-score yerine Yeo-Johnson + standardizasyon seçildi; KNN gibi mesafe tabanlı yöntemler için kritik. Eğitimde ölçekleme her fold'da yalnız train'e fit ediliyor (sızıntı yok).

### [2026-12-17 13:01] (run 20261217_125830) Adım 4 — Feature analizi ve k seçimi

21/31 feature istatistiksel olarak anlamlı (Mann-Whitney, BH p<0.05). En ayırt edici ilk 8 (AUC): head_hit_ratio=0.85; reaction_unspotted_hit_ratio=0.82; accuracy=0.80; deaths_per_round=0.20; unspotted_kill_ratio=0.79; kd_ratio=0.79; hs_kill_ratio=0.71; wallbang_kill_ratio=0.71. Gereksiz (|rho|>0.85) çiftler: 4. k eğrisi: en iyi k=8, 1-SE kuralıyla seçilen k=8 → ['head_hit_ratio', 'deaths_per_round', 'accuracy', 'reaction_unspotted_hit_ratio', 'kd_ratio', 'unspotted_kill_ratio', 'airborne_ratio', 'hs_kill_ratio']. Sıralama her fold'da yalnız train verisiyle yapıldı (seçim yanlılığı yok). Grafikler: outputs/figures/feature_*.png

### [2026-12-17 13:04] (run 20261217_130145) Adım 5 — 4 model eğitimi ve değerlendirme

Gruplu 5-fold CV, k=8 feature (fold içi seçim), denetimli modellerde küçük iç grid search. Birincil strateji (clean_matches) PR-AUC / ROC-AUC: IsolationForest: 0.826 / 0.855; KNN: 0.845 / 0.881; RandomForest: 0.851 / 0.883; XGBoost: 0.865 / 0.885. Duyarlılık (diğer strateji) PR-AUC: all: IsolationForest=0.741, KNN=0.804, RandomForest=0.836, XGBoost=0.842. Detay: outputs/metrics/cv_summary.csv, outputs/figures/roc_pr_*.png

### [2026-12-17 13:04] (run 20261217_130145) Adım 6 — Rapor

Tüm metrik ve grafikler outputs/PILOT_REPORT.md içinde toplandı.

### [2026-12-17 13:01] [HATA→DÜZELTME] Windows kodlama sorunu
`Path.write_text` Windows'ta varsayılan cp1254 ile yazdığı için Türkçe karakterli JSON
UTF-8 olarak okunamadı. Tüm `write_text` çağrılarına `encoding="utf-8"` eklendi.

### [2026-12-17 13:05] [SONUÇ] Pilot değerlendirmesi: veri seti projeye uygun mu?
**Evet, uygun.** Gerekçeler:
1. 4 algoritmanın hepsi rastgele tabanın (PR-AUC 0.46) çok üstünde. Birincil strateji
   (clean_matches, 259 örnek, 43 maç), 5-fold gruplu CV, ortalama PR-AUC / ROC-AUC:
   XGBoost .865/.885 · RandomForest .851/.883 · KNN .845/.881 · IsolationForest .826/.855.
   Modeller arası farklar fold std'si (~.05–.08) içinde: pilot boyutunda "kazanan" iddia edilemez.
2. Isolation Forest hiç hileci görmeden (yalnızca temiz oyunculara fit) .855 ROC-AUC aldı →
   denetimsiz yaklaşım da bu veride anlamlı; rapor için iyi bir karşılaştırma ekseni.
3. Feature sayısı veriyle seçildi: 3x5 tekrarlı gruplu CV + 1-SE kuralı → **k=8**
   (en iyi k da 8). k>8'de ağaç modelleri düz kalıyor, KNN ve IsolationForest belirgin
   düşüyor (boyut laneti) → mesafe/izolasyon tabanlı yöntemler için feature seçimi kritik.
4. Seçilen 8 feature: head_hit_ratio, deaths_per_round, accuracy, reaction_unspotted_hit_ratio,
   kd_ratio, unspotted_kill_ratio, airborne_ratio, hs_kill_ratio. İlk 7'si 15 fold'un
   12–15'inde seçildi (kararlı).
5. Duyarlılık (all: işaretlenmemiş herkes negatif, 428 örnek): ROC-AUC .87–.93, PR-AUC .74–.84.
   ROC-AUC yükseliyor (kolay negatifler eklendi), PR-AUC ve IF düşüyor: etiket gürültüsü
   beklendiği gibi zararlı, birincil stratejinin seçimi destekleniyor.

Dikkat edilmesi gerekenler (rapora "Kısıtlar" olarak):
- Pilot: 45/795 maç. Tam veride sonuçlar değişebilir; std'ler geniş.
- En güçlü sinyaller "sonuç" istatistikleri (isabet, kafa isabeti, K/D). Bunlar çok iyi
  oynayan dürüst oyuncularda da yüksek olur → yüksek rank maçlarda yanlış pozitif riski.
- Ham nişan kinematiği feature'ları zayıf çıktı; daha ince aim feature'ları (ör. hedefe
  açısal mesafe) ileride denenebilir ama 4 klasik algoritma kapsamı için gerekli değil.
- Hilecisiz maç demoları daha kısa (medyan 7 vs 13 round).
- "deaths_per_round" en önemli feature'lardan; hilecilerin az ölmesi beklenen bir davranış,
  ama maç uzunluğu farkıyla kısmen karışmış olabilir: tam veride kontrol edilmeli.

---
## FAZ 2 — Round bazlı araştırma ve sunum hazırlığı

### [2026-12-17 13:20] [KARAR] Faz 2 planı
Hocaya sunulacak üç soruya cevap verecek şekilde genişletme:
"45 maç az mı?", "ML basit bir kuraldan iyi mi?", "iyi oynayan dürüst oyuncuyu da yakalar mı?"
1. Analiz birimi **oyuncu-round**'a çevrildi (kullanıcı isteği). Etiket oyuncu bazlı olduğundan
   round skorları oyuncu-maç düzeyinde birleştirilip (aggregation) ayrıca değerlendirilecek.
2. Örneklem 100 hileci-içeren + 100 hilecisiz maça büyütüldü (aynı seed → ilk 45 maç korunur).
3. Maç düzeyinde %20 dokunulmamış test seti; tüm kararlar geliştirme setinde.
4. Basit kural tabanları (tek feature eşikleri) ile kıyas.
5. Tekrarlı CV + düzeltilmiş t-testi ile modeller arası istatistiksel karşılaştırma; testte bootstrap CI.
6. Yeni feature ailesi: nişangahın düşmana açısal uzaklığı (görünen / görünmeyen düşman).
7. Hata analizi, açıklanabilirlik (XGBoost katkı değerleri), demo dashboard, sunum dosyası.
Round sınırı: round_freeze_end tick'i → total_rounds_played'in arttığı tick (aksiyon fazı).

### [2026-12-17 13:45] [BULGU] Deneme koşusu (45 maç) — CV ile test arasında büyük kopukluk
Faz 2 kodu önce eski 45 maçla geçici klasörde denendi (episodik bellek kirlenmesin diye).
- Dev 5-fold gruplu CV oyuncu PR-AUC ≈ 0.97, ama 9 maçlık testte modeller 0.56–0.64;
  basit "K/D > eşik" kuralı testte 0.84. Temiz test oyuncularının %80+'ı yanlış alarm.
- Teşhis 1 — **kısayol öğrenme / bağlam karışması**: clean_matches stratejisinde tüm pozitifler
  hileci maçlarından, tüm negatifler temiz maçlardan. Hileci maçlarındaki DÜRÜST oyuncular da
  temiz maç oyuncularından farklı (daha az hasar/isabet/atış — hilecilerin kurbanı oluyorlar).
  Yani ham feature'lar "bu maçta hileci var mı" bilgisini taşıyor; model bunu öğrenebilir.
- Teşhis 2 — **maçlar arası çok büyük çeşitlilik**: round başına toplam atış 6–180 arası.
  Hileci maçlarında düşük olması gerçek etki olabilir (tek atışla öldürme) ama bazı temiz
  maçlarda da çok düşük; olay kaydı eksikliği mi oyun tarzı mı ayırt edilemiyor.
  Örnekte dev temiz maçlarda medyan 7 atış/round, 3 temiz test maçında 1 → küçük test seti
  bu çeşitliliği temsil edemiyor (test PR-AUC bootstrap CI [0.25, 0.91]).
- [KARAR] (test sonuçlarını büyük veride GÖRMEDEN, gerekçeye dayanarak):
  1. Göreli feature'lar eklendi: rel_x = x − (aynı maç+round'daki tüm oyuncuların medyanı).
     Varsayılan FEATURE_MODE = "relative"; ham/göreli/ikisi ablasyonla raporlanacak.
  2. Bağlamdan bağımsız ek test metriği: **maç-içi AUC** (aynı hileci maçında etiketli hileci
     vs işaretlenmemiş oyuncu). Etiket gürültüsü yüzünden alt sınırdır ama kısayola kapalıdır.
  3. Kısayol teşhisi: her feature için "maç-tipi AUC" (dürüst oyuncular, hileci maçı vs temiz maç)
     ve "maç-içi AUC" birlikte raporlanacak (src/ablation.py).
- Hesaplama doğrulaması: kill anında katil nişangahının kurbana medyan uzaklığı 0.93° (pitch
  aşağı pozitif, göz yüksekliği 64 birim) → nişangah feature'ları geometrik olarak doğru.

### [2026-12-17 13:42] (run 20261217_132940) Adım 1 — Örneklem indirildi

Seed=42; 100 hileci-içeren maç + 88 hilecisiz maç (parquet <= 45 MB). Liste: data/raw/sample_manifest.json. Tam veri 795 maç; bu bir pilot çalışma.

### [2026-12-17 13:48] (run 20261217_134838) Faz 2 / Adım 2 — Dokunulmamış test ayrımı

Maç düzeyinde, klasöre göre tabakalı %20 test: 150 dev / 38 test maçı (data/processed/split.json). Test maçları final değerlendirmeye kadar hiçbir kararda kullanılmadı.

### [2026-12-17 13:49] (run 20261217_134838) Faz 2 / Adım 3 — Round bazlı feature çıkarımı

187 maçtan 19602 oyuncu-round örneği (1864 oyuncu-maç, 464 hileci) ve 33 aday feature. Yeni aile: nişangah–düşman açısı (görünmeyen düşman takibi <10°, prefire hatası, hedefe varma süresi <3°). Round = freeze bitişi → total_rounds_played artışı; <5 sn round ve <3 sn canlı kalınan oyuncu-round'lar atıldı. Çıktı: data/processed/player_round_features.csv.gz

### [2026-12-17 13:52] [BULGU] Büyük örneklem ve değerlendirme düzeni değişikliği
- Boyut filtresi (parquet ≤45 MB) sonrası hilecisiz klasörde yalnız 88 maç uygun çıktı → 100 + 88 = 188 maç;
  no_455'te hiç round yok → 187 maç, 19 602 oyuncu-round, 1 864 oyuncu-maç, 464 VAC banlı hileci.
- [KARAR] Deneme koşusunda `clean_matches` ile eğitilen modeller, maç-içi ayrımda (hileci vs aynı maçtaki
  işaretlenmemiş oyuncu) basit K/D kuralından belirgin kötüydü (0.69–0.79 vs 0.94): model eğitimde hiç
  "hileci maçındaki dürüst oyuncu" görmüyor. Bu yüzden:
  * Değerlendirme her zaman held-out maçların TÜM oyuncularında, iki görünümle: çapraz AUC (hileci vs
    temiz-maç oyuncusu) + maç-içi AUC; seçim ölçütü dengeli AUC = ortalamaları.
  * Etiket stratejisi × feature seti (ham/göreli/ikisi) dev'de bu ölçütle seçiliyor (src/design.py).
- [BULGU] Deneme verisinde "hilecisiz" no_241 maçında model iki oyuncuyu işaretledi; istatistikleri tipik
  hile profili (biri K/D 6.5, kill'lerin %85'i görülmeden, görünmeyen düşmanı %63 takip). Veri kartı
  hilecisiz maçların doğrulanmadığını söylüyor → bazı "yanlış alarmlar" muhtemelen yakalanmamış hileci.
  Büyük koşunun test setinde bu tür vakalar ayrıca incelenecek (vaka çalışması).

### [2026-12-17 13:51] (run 20261217_134838) Faz 2 / Adım 4 — Deney tasarımı seçimi (dev)

Kısayol teşhisi medyan |AUC−0.5| — bağlam: ham 0.076 / göreli 0.056; sinyal: ham 0.153 / göreli 0.130. Izgara (dengeli / çapraz / maç-içi / dürüstlerde maç-tipi AUC): all+both: 0.894/0.860/0.929/0.531; all+raw: 0.897/0.858/0.935/0.493; all+relative: 0.895/0.861/0.929/0.505; clean_matches+both: 0.881/0.867/0.894/0.602; clean_matches+raw: 0.884/0.859/0.908/0.566; clean_matches+relative: 0.878/0.865/0.891/0.595. SEÇİLEN: all + raw. Grafik: outputs/figures/design_grid.png, shortcut_diagnostic.png

### [2026-12-17 13:51] (run 20261217_134838) Faz 2 / Adım 4 — Temizlik ve normalizasyon

Tasarım {'strategy': 'all', 'feature_mode': 'raw', 'criterion': 'dengeli AUC (çapraz+maç-içi)/2, dev 5-fold'}; dev 15281 / test 4178 oyuncu-round. Dev'e göre atılan: yüksek eksik ['xhair_vis_err_median', 'prefire_err_median', 'time_to_target_median', 'prehit_err_median', 'head_hit_ratio', 'reaction_time_median', 'kill_distance_mean', 'prekill_flick_mean'], yarı-sabit []. Kalan 25 feature. Round düzeyinde kill'e bağlı oranlar çoğu round'da tanımsız (oyuncu kill almamış) → eksiklik bilgisi sayı feature'larında (kills, gun_hits...) korunuyor.

### [2026-12-17 13:57] (run 20261217_134838) Faz 2 / Adım 5 — Feature analizi ve k seçimi (round düzeyi)

En ayırt edici 10 (round AUC): accuracy=0.67; airborne_ratio=0.64; died=0.36; survival_ratio=0.63; hidden_track_ratio=0.63; xhair_hidden_err_median=0.37; unseen_first_hits=0.62; unspotted_kills=0.62; head_hits=0.61; hs_kills=0.61. Gereksiz çift: 9. k eğrisi (dengeli AUC): en iyi k=16, 1-SE ile k=12 → ['accuracy', 'airborne_ratio', 'hidden_track_ratio', 'survival_ratio', 'xhair_hidden_err_median', 'unspotted_kills', 'unseen_first_hits', 'shots', 'velocity_mean', 'hs_kills', 'damage', 'wallbang_kills']. Kararlılık: accuracy=15/15, airborne_ratio=15/15, hidden_track_ratio=13/15, survival_ratio=15/15, xhair_hidden_err_median=15/15, unspotted_kills=15/15, unseen_first_hits=15/15, shots=15/15, velocity_mean=15/15, hs_kills=4/15, damage=15/15, wallbang_kills=14/15

### [2026-12-17 13:59] (run 20261217_134838) Faz 2 / Adım 6 — Tuning ve istatistiksel karşılaştırma (dev, 5x5 CV)

Parametreler: {'KNN': {'n_neighbors': 15, 'weights': 'distance'}, 'RandomForest': {'max_depth': 6, 'min_samples_leaf': 1}, 'XGBoost': {'learning_rate': 0.05, 'max_depth': 2}, 'IsolationForest': {}}. Birleştirme: mean (adaylar ['mean', 'median', 'p75', 'top3_mean', 'max']). Dengeli AUC ort±std (çapraz / maç-içi): KNN 0.889±0.031 (0.852 / 0.925); RandomForest 0.894±0.029 (0.847 / 0.941); XGBoost 0.893±0.029 (0.847 / 0.940); IsolationForest 0.765±0.034 (0.677 / 0.853). Friedman p=8.81e-11. Holm sonrası anlamlı farklar: KNN-IsolationForest (+0.124); RandomForest-IsolationForest (+0.129); XGBoost-IsolationForest (+0.128). Düzeltilmiş t-testi kullanıldı çünkü CV fold'ları ortak eğitim verisi paylaşır.

### [2026-12-17 14:00] (run 20261217_134838) Faz 2 / Adım 7 — Dokunulmamış test sonuçları

Oyuncu düzeyi TEST (çapraz ROC-AUC / PR-AUC / F1, PR-AUC %95 CI, maç-içi AUC, dengeli): KNN 0.820/0.584/0.683 [0.391, 0.800] maç-içi 0.961 dengeli 0.891; RandomForest 0.815/0.597/0.698 [0.412, 0.802] maç-içi 0.950 dengeli 0.882; XGBoost 0.814/0.590/0.682 [0.401, 0.792] maç-içi 0.948 dengeli 0.881; IsolationForest 0.717/0.514/0.618 [0.355, 0.696] maç-içi 0.847 dengeli 0.782. En iyi kural (Kural: accuracy): 0.787/0.590/0.630, maç-içi 0.907, dengeli 0.847. Dürüst oyuncularda FPR 0.312; en yüksek K/D'li %20'de 0.750. Hileci maçlarındaki etiketsiz oyuncuların %10.1'i işaretlendi. En önemli feature'lar (XGB katkı): survival_ratio, airborne_ratio, shots, unseen_first_hits, hidden_track_ratio. Hata analizi: outputs/metrics/test_player_predictions.csv

### [2026-12-17 14:01] (run 20261217_140127) Adım 9 — Rapor

Tüm tablo ve grafikler outputs/REPORT.md içinde.

### [2026-12-17 14:02] [SONUÇ] v2 tam koşu — veri kalitesi filtresi YOK (arşiv: outputs/sensitivity_no_quality_filter/)
- Tasarım (dev, RF+XGB ort. dengeli AUC): all+raw 0.897 > all+relative 0.895 > all+both 0.894 >> clean_matches (0.878–0.884).
  `all` stratejisinde dürüstlerde maç-tipi AUC ≈ 0.49 (kısayol yok), clean_matches'te 0.57–0.60 (kısayol var).
- k: 1-SE kuralı → k=12 (en iyi k=16, 0.893; eşik 0.889). Gereksizlik sonrası 16–18 aday kaldı.
  Seçilenler: accuracy, airborne_ratio, hidden_track_ratio, survival_ratio, xhair_hidden_err_median,
  unspotted_kills, unseen_first_hits, shots, velocity_mean, hs_kills, damage, wallbang_kills.
- Birleştirme: mean (denetimli ort. 0.892). 5×5 CV dengeli AUC: RF 0.894, XGB 0.893, KNN 0.889, IF 0.765.
  Friedman p=9e-11; RF/XGB/KNN arası fark anlamsız (Holm p=0.91); üçü de IF'den anlamlı iyi (p<1e-4).
- TEST (35 maç, 350 oyuncu, 81 hileci): dengeli AUC KNN 0.891, RF 0.882, XGB 0.881 > en iyi kural
  (accuracy) 0.847, K/D 0.844 > IF 0.782. Maç-içi AUC KNN 0.961 (K/D kuralı 0.927).
  Ama temiz maçlarda FPR %31; yanlış alarmlar birkaç temiz maçta yığılı (no_67, 68, 77, 78, 80: neredeyse herkes işaretli).
- Round→tespit (RF): 1 round AUC 0.74, 3 round 0.80, sonra plato (~0.81).
- [BULGU] Veri kalitesi: maçların ~%25'inde lobi genelinde kill başına ~2 atış var (medyan 6.4, gerçek CS'de 6+).
  weapon_fire olayları eksik loglanmış → isabet oranı 0.8–1.0'a şişiyor, dürüst oyuncu hileci gibi görünüyor.
  Sorun iki sınıfta da var (lobi isabeti > 0.5 olan 47 maçın 28'i hileci, 19'u temiz).
- [KARAR] Alan bilgisine dayalı kalite filtresi: lobi kill başına atış < 3 olan maçlar dev ve testten eşit şekilde çıkarılıyor
  (config.MIN_LOBBY_SHOTS_PER_KILL). Eşik test sonucuna göre ayarlanmadı, fiziksel makullükten seçildi.
  Filtresiz sonuçlar duyarlılık analizi olarak raporda kalacak.

### [2026-12-17 14:03] (run 20261217_140132) Faz 2 / Adım 4 — Deney tasarımı seçimi (dev)

Kısayol teşhisi medyan |AUC−0.5| — bağlam: ham 0.066 / göreli 0.046; sinyal: ham 0.129 / göreli 0.126. Izgara (dengeli / çapraz / maç-içi / dürüstlerde maç-tipi AUC): all+both: 0.893/0.862/0.924/0.522; all+raw: 0.894/0.860/0.928/0.493; all+relative: 0.889/0.859/0.919/0.491; clean_matches+both: 0.874/0.861/0.887/0.600; clean_matches+raw: 0.879/0.859/0.898/0.567; clean_matches+relative: 0.873/0.862/0.884/0.598. SEÇİLEN: all + raw. Grafik: outputs/figures/design_grid.png, shortcut_diagnostic.png

### [2026-12-17 14:03] (run 20261217_140132) Faz 2 / Adım 4 — Temizlik ve normalizasyon

Tasarım {'strategy': 'all', 'feature_mode': 'raw', 'criterion': 'dengeli AUC (çapraz+maç-içi)/2, dev 5-fold'}; dev 12382 / test 3393 oyuncu-round. Dev'e göre atılan: yüksek eksik ['xhair_vis_err_median', 'prefire_err_median', 'time_to_target_median', 'prehit_err_median', 'head_hit_ratio', 'reaction_time_median', 'kill_distance_mean', 'prekill_flick_mean'], yarı-sabit []. Kalan 25 feature. Round düzeyinde kill'e bağlı oranlar çoğu round'da tanımsız (oyuncu kill almamış) → eksiklik bilgisi sayı feature'larında (kills, gun_hits...) korunuyor.

### [2026-12-17 14:08] (run 20261217_140132) Faz 2 / Adım 5 — Feature analizi ve k seçimi (round düzeyi)

En ayırt edici 10 (round AUC): accuracy=0.65; died=0.35; survival_ratio=0.65; unseen_first_hits=0.62; unspotted_kills=0.62; head_hits=0.61; hs_kills=0.61; hidden_track_ratio=0.61; airborne_ratio=0.60; xhair_hidden_err_median=0.40. Gereksiz çift: 9. k eğrisi (dengeli AUC): en iyi k=12, 1-SE ile k=10 → ['survival_ratio', 'accuracy', 'airborne_ratio', 'hidden_track_ratio', 'xhair_hidden_err_median', 'unspotted_kills', 'head_hits', 'damage', 'velocity_mean', 'shots']. Kararlılık: survival_ratio=14/15, accuracy=15/15, airborne_ratio=15/15, hidden_track_ratio=15/15, xhair_hidden_err_median=15/15, unspotted_kills=15/15, head_hits=7/15, damage=15/15, velocity_mean=10/15, shots=12/15

### [2026-12-17 14:09] (run 20261217_140132) Faz 2 / Adım 6 — Tuning ve istatistiksel karşılaştırma (dev, 5x5 CV)

Parametreler: {'KNN': {'n_neighbors': 15, 'weights': 'distance'}, 'RandomForest': {'max_depth': 6, 'min_samples_leaf': 1}, 'XGBoost': {'learning_rate': 0.05, 'max_depth': 3}, 'IsolationForest': {}}. Birleştirme: mean (adaylar ['mean', 'median', 'p75', 'top3_mean', 'max']). Dengeli AUC ort±std (çapraz / maç-içi): KNN 0.884±0.025 (0.850 / 0.917); RandomForest 0.891±0.020 (0.851 / 0.931); XGBoost 0.896±0.018 (0.859 / 0.933); IsolationForest 0.747±0.030 (0.682 / 0.812). Friedman p=8.56e-12. Holm sonrası anlamlı farklar: KNN-IsolationForest (+0.137); RandomForest-IsolationForest (+0.144); XGBoost-IsolationForest (+0.149). Düzeltilmiş t-testi kullanıldı çünkü CV fold'ları ortak eğitim verisi paylaşır.

### [2026-12-17 14:10] (run 20261217_140132) Faz 2 / Adım 7 — Dokunulmamış test sonuçları

Oyuncu düzeyi TEST (çapraz ROC-AUC / PR-AUC / F1, PR-AUC %95 CI, maç-içi AUC, dengeli): XGBoost 0.803/0.466/0.597 [0.282, 0.714] maç-içi 0.938 dengeli 0.870; KNN 0.791/0.454/0.573 [0.269, 0.713] maç-içi 0.948 dengeli 0.870; RandomForest 0.796/0.463/0.609 [0.279, 0.714] maç-içi 0.935 dengeli 0.866; IsolationForest 0.740/0.429/0.551 [0.263, 0.638] maç-içi 0.847 dengeli 0.793. En iyi kural (Kural: kd): 0.768/0.468/0.560, maç-içi 0.921, dengeli 0.845. Dürüst oyuncularda FPR 0.367; en yüksek K/D'li %20'de 0.800. Hileci maçlarındaki etiketsiz oyuncuların %18.4'i işaretlendi. En önemli feature'lar (XGB katkı): survival_ratio, shots, airborne_ratio, head_hits, hidden_track_ratio. Hata analizi: outputs/metrics/test_player_predictions.csv

### [2026-12-17 14:10] (run 20261217_140132) Adım 9 — Rapor

Tüm tablo ve grafikler outputs/REPORT.md içinde.

### [2026-12-17 14:12] [SONUÇ] v2 ANA SONUÇ — veri kalitesi filtresiyle (outputs/)
- Filtre 37 maçı çıkardı (26 hileci, 11 temiz) → dev 117 maç / 1168 oyuncu (250 hileci), test 29 maç / 290 oyuncu (53 hileci).
- Tasarım yine all+raw (0.894); k=10 (1-SE; en iyi k=12, 0.892): survival_ratio, accuracy, airborne_ratio,
  hidden_track_ratio, xhair_hidden_err_median, unspotted_kills, head_hits, damage, velocity_mean, shots.
- 5×5 CV dengeli AUC: XGB 0.896, RF 0.891, KNN 0.884, IF 0.747. Friedman p=9e-12; denetimli üçlü arası fark anlamsız
  (Holm p≥0.15), üçü de IF'den anlamlı iyi.
- TEST dengeli AUC: XGB 0.870, KNN 0.870, RF 0.866 > K/D kuralı 0.845 > accuracy kuralı 0.829 > IF 0.793.
  Maç-içi AUC: KNN 0.948, XGB 0.938, RF 0.935, K/D 0.921.
- [BULGU] Duyarlılık: filtreli/filtresiz sonuçlar aynı sıralama ve ±0.02 içinde → sonuç filtreye sağlam.
- [BULGU] Sınırlılık: max-F1 eşiğinde temiz-maç FPR %37; FPR ≤%5'te recall yalnız 0.08, ≤%10'da 0.32, ≤%20'de 0.55.
  Yanlış alarmlar maç düzeyinde kümeli (no_329, no_101, no_68, no_70, no_77, no_78, no_80, no_97: her birinde 5–6 oyuncu).
  Temizlerde skor–K/D korelasyonu r=0.60 → model kısmen "iyi oynuyor"u öğreniyor; en yüksek K/D'li %20 dürüstte FPR %80.
  Sonuç: sistem otomatik ban için değil, inceleme kuyruğu (triyaj) için uygun.
- Round→tespit: 1 round AUC ~0.67–0.74, 3 round ~0.78, sonra plato → kanıt 3 round'da büyük oranda birikmiş.
- Hileci maçlarında işaretlenmemiş 87 oyuncunun %18'i işaretlendi (temiz FPR %37'den düşük, ama veri kartına göre bu grupta
  gerçek hileci de var).

### [2026-12-17 14:12] (run 20261217_141223) Adım 9 — Rapor

Tüm tablo ve grafikler outputs/REPORT.md içinde.

### [2026-12-17 14:20] [KARAR] Sunum materyalleri
- README v2'ye göre yeniden yazıldı; rapor (outputs/REPORT.md) kalite filtresi, duyarlılık tablosu ve düşük-FPR çalışma noktalarıyla güncellendi.
- Demo dashboard (claude.ai artifact, özel): test setindeki 29 maç, her oyuncu için skor, sonuç türü, round round ısı haritası,
  model vs kural karşılaştırması. Veri: outputs/demo/{players,rounds,models}.csv (report adımı üretiyor).
- Sunum (claude.ai Slides artifact, 15 slayt, .pptx indirilebilir). Hikâye: soru → veri ve etiket gürültüsü → boru hattı →
  nişangah feature'ları → tuzak 1 (kısayol) → iki açılı değerlendirme → tuzak 2 (veri kalitesi) → k seçimi → dev CV →
  test vs kurallar → kaç round → açıklanabilirlik → sınırlılıklar → sonuç. Konuşmacı notları her slaytta.

### [2026-12-17 15:04] (run 20261217_150349) Adım 9 — Sağlamlık analizleri

T1 tuzaklar: Rastgele round bölme (aynı oyuncu iki tarafta): CV 0.798 → test 0.764; Maç gruplu, yalnız temiz etiket, yalnız çapraz AUC (pilot v1): CV 0.856 → test 0.789; Maç gruplu, tüm oyuncular, dengeli AUC (bu çalışma): CV 0.894 → test 0.870 | T2 model−K/D: KNN +0.026 [-0.020, +0.073]; RandomForest +0.022 [-0.021, +0.063]; XGBoost +0.027 [-0.021, +0.074]

### [2026-12-17 15:05] (run 20261217_150555) Adım 9 — Rapor

Tüm tablo ve grafikler outputs/REPORT.md içinde.

### [2026-12-17 15:10] [BULGU] Sağlamlık analizleri (src/robustness.py, yeni adım `robustness`)
- T1 Değerlendirme tuzakları (XGBoost, CV tahmini → aynı ölçütle test):
  rastgele round bölme 0.798 → 0.764 (round AUC); pilot v1 düzeni (temiz etiket + çapraz AUC) 0.856 → 0.789;
  bu çalışma 0.894 → 0.870. İlk küçük denemedeki "CV 0.97 → test 0.6" büyük örneklemde TEKRARLANMADI;
  sunumdan çıkarıldı, yerine tekrar üretilebilir rakamlar kondu.
- T2 [ÖNEMLİ] Model − K/D kuralı, test dengeli AUC, maç düzeyi eşleştirilmiş bootstrap (1000):
  XGB +0.027 [−0.021, +0.074], KNN +0.026 [−0.020, +0.073], RF +0.022 [−0.021, +0.063]; P(model>K/D) ≈ 0.87–0.88.
  → Testte ML'in K/D'ye üstünlüğü istatistiksel olarak kanıtlanamıyor. Sunum ve dashboard ifadeleri yumuşatıldı.
- T3 Nişangah feature'ları: prefire/time_to_target/xhair_vis/prehit round düzeyinde %51–57 eksik (elendi);
  oyuncu düzeyinde %5–7 eksik, AUC 0.38–0.40 (ters yön). T7: birikimli medyanla geri ekleme dev 3×5 CV'de
  0.895 → 0.874 (zarar) → elemek doğru; bilgi mevcut feature'larla örtüşüyor.
- T4 Kalite filtresi sızıntı kontrolü: eşik 3'te dev maçlarının %20'si, testin %18'i çıkıyor; eşik 2–4 arası benzer.
- T5 Örneklem: hilecisiz klasörde 478 maçın 88'i ≤45 MB; örneklem medyan dosya 29.6 MB, tümü 72 MB → kısa maçlara kayık.
- T6 Dürüstlerde varyansın maçlar arası payı: velocity 0.16, accuracy 0.15, airborne 0.14, shots 0.14, diğerleri <0.09.
  airborne_ratio hilecide 0.18 vs dürüst 0.085–0.10 (bunny-hop scriptleriyle uyumlu). Ablasyon: 0.894 → 0.887,
  kısayol göstergesi değişmiyor.
- [KARAR] Sunum güncellendi: tuzak (tekrar üretilebilir rakamlar), nişangah (kullanılan/elenen açıkça),
  kalite (sızıntı kontrolü), test (temkinli başlık + bootstrap), açıklanabilirlik (ablasyon), sınırlılıklar
  (örneklem kartı), yeni "Dürüstlük kontrolleri" slaytı (16 slayt). REPORT.md'ye 6. bölüm eklendi.
- sample_manifest.json artık data/processed/ altında da tutuluyor (repo temiz klonda T5 için).

### [2026-12-17 15:17] [SONUÇ] Temiz klon testi geçti
- Yalnız repoya girecek dosyalar (git checkout-index) boş klasöre çıkarıldı, ham veri olmadan
  `python run_pipeline.py --from design` çalıştırıldı: hata yok, ~9.5 dk. Tasarım, k=10, test sonuçları ve
  bootstrap tablosu ana koşuyla birebir aynı → sonuçlar tekrar üretilebilir.

### [2026-12-17 15:55] (run 20261217_155343) Adım 10 — Ek sağlamlaştırma (T8–T11)

T8 dev 5x5 CV model−K/D: XGBoost +0.071 (Holm p=0.000602); RandomForest +0.066 (Holm p=0.000434); KNN +0.059 (Holm p=0.00757); IsolationForest -0.078 (Holm p=0.00791) | T9 5 ek bölme, XGB−K/D ort +0.065 | T10 test @%10 FPR: KNN recall 0.55 FPR 0.21; RandomForest recall 0.51 FPR 0.18; XGBoost recall 0.53 FPR 0.17; IsolationForest recall 0.40 FPR 0.13; Kural: K/D recall 0.47 FPR 0.17 | T11 IF: k=10 (ortak) dev 0.747 test 0.793; k=17 (IF'nin kendi 1-SE seçimi) dev 0.788 test 0.837

### [2026-12-17 15:55] (run 20261217_155552) Adım 9 — Rapor

Tüm tablo ve grafikler outputs/REPORT.md içinde.

### [2026-12-17 15:55] [SONUÇ] Ek sağlamlaştırma (src/strengthen.py, yeni adım `strengthen`)
- T8 Kurallar aynı 25 dev fold'unda (yön her fold'un eğitiminde): K/D 0.825, isabet 0.817.
  Model − K/D: XGB +0.071, RF +0.066, KNN +0.059; 25/25 fold'da model önde; Holm p ≤ 0.008 → ANLAMLI.
  IF − K/D = −0.078 (IF kuralların gerisinde, anlamlı). → Testteki belirsizliği (T2) dev kanıtı tamamlıyor.
- T9 5 ek seed'le dev/test yeniden bölme (seçimler sabit; yeni testlerin ~22–26 maçı orijinal dev'den → hafif iyimser):
  XGB 0.870 (orijinal, en düşük) … 0.943; ort 0.902 ± 0.028. XGB − K/D her bölmede pozitif: +0.026 … +0.098, ort +0.065.
- T10 Çalışma noktası dev OOF'ta temiz-maç FPR %10 hedefiyle (data/processed/operating_points.json):
  test XGB recall 0.53, FPR 0.17, precision 0.52; K/D recall 0.47, FPR 0.17. Test FPR hedefin üstünde → eşik kayması (kısıt).
- T11 IF kendi k eğrisinden 1-SE → k=17: dev 0.747 → 0.788, test 0.793 → 0.837; yine K/D'nin gerisinde.
- [KARAR] Rapor §6.7–6.10, §7 (dış doğrulama), §8 kısıtlar (aynı hesap sızıntısı, nested CV yok, round etiket gürültüsü).
  Sunuma `triyaj` slaytı eklendi; cvkarsilastirma/test/kontroller/sinirlar güncellendi. docs/SORU_CEVAP.md (20 soru) yazıldı.
- [BULGU] Dış set seçimi: hilecisiz klasörde kullanılmamış ≤45 MB maç kalmamış → dış setteki 35 temiz maçın hepsi >45 MB
  (uzun maç). ≤45 MB alt grubunda yalnız hileci maçları var (yalnız maç-içi AUC hesaplanabilir).

### [2026-12-17 16:06] (run 20261217_160602) Adım 11 — Dış doğrulama

67 yeni maç (≤120 MB, seed 2026). Dengeli AUC: KNN 0.907, RandomForest 0.912, XGBoost 0.906, IsolationForest 0.813, Kural: K/D 0.798 | model−K/D: KNN +0.110 [+0.063, +0.162]; RandomForest +0.114 [+0.063, +0.166]; XGBoost +0.108 [+0.058, +0.162]; IsolationForest +0.016 [-0.059, +0.092]

### [2026-12-17 16:06] (run 20261217_160602) Adım 9 — Rapor

Tüm tablo ve grafikler outputs/REPORT.md içinde.

### [2026-12-17 16:07] (run 20261217_160657) Adım 9 — Rapor

Tüm tablo ve grafikler outputs/REPORT.md içinde.

### [2026-12-17 16:07] [SONUÇ] Dış doğrulama (src/external.py, adım `external`)
- 70 kullanılmamış maç (seed 2026, ≤120 MB; hileci maçlarının 23/35'i ve temiz maçların 35/35'i >45 MB) → filtre sonrası
  67 maç, 670 oyuncu, 103 hileci. Hiçbir seçim yapılmadı.
- Dengeli AUC: RF 0.912, KNN 0.907, XGB 0.906, IF 0.813, K/D 0.798. Model − K/D: XGB +0.108 [+0.058, +0.163],
  P=1.00 → ANLAMLI. Yalnız uzun maçlarda: modeller ~0.90, K/D 0.79 (uzunluk kısayolu değil).
  10 kısa hileci maçında (yalnız maç-içi) K/D 0.890 > modeller ~0.87 (küçük grup).
- %10 FPR eşiği dış sette FPR ~0.01, recall ~0.28–0.31, precision 0.85–0.94 → eşik maçlar arası kayıyor (test 0.17).
- [KARAR] Rapor §7, sunuma `dis` slaytı (18 slayt), kontroller/sinirlar/sonuc/README/SORU_CEVAP güncellendi.
  external_round_features.csv.gz + external_manifest.json data/processed'ta (repoda; ham veri olmadan değerlendirme çalışır).

### [2026-12-17 16:15] [KARAR] GitHub
- Kullanıcı özel repoyu kendisi açtı: https://github.com/Metovskii/cs2-cheat-detection. İlk commit c806ac3 push edildi
  (153 dosya, ~19 MB; ham veri hariç). Yazar: Metovskii + GitHub noreply e-postası (repo-yerel git ayarı).
  Sunumun son slaytına repo linki eklendi.
