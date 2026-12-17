# Sunum için olası sorular ve kısa cevaplar

Her cevabın yanında kanıtın olduğu yer var: rapor bölümü (`outputs/REPORT.md`), tablo (`outputs/metrics/…`) veya slayt.
Rakamlar `python run_pipeline.py` ile yeniden üretilir.

## Veri ve etiketler

**1. Neden bu veri seti? Etiketler güvenilir mi?**
CS2CD, VAC banı ile etiketlenmiş 795 maçlık açık bir veri seti (CC-BY-4.0). Etiketler kusurlu ve biz bunu ölçüme dahil
ettik: hilecisiz maçlar ~%97 temiz, ama hileci maçlarında "temiz" etiketinin kesinliği yalnız %55,6. Bu yüzden iki açılı
değerlendirme kullanıyoruz (çapraz + maç-içi). → Rapor §1, slayt *veri*.

**2. Neden 795 maçın hepsi değil de 146 maç?**
Proje kapsamı bir pilot: dosya başına ≤45 MB sınırıyla 200 maç indirildi, kalite ve minimum round filtresinden sonra 146
kaldı. Bu sınırın örneklemi kısa maçlara kaydırdığını ölçtük (§6.5). Ardından hiç kullanılmamış ve uzun maçlar da
içeren 70 yeni maçla dış doğrulama yaptık: filtre sonrası 67 maçta XGBoost 0,906, yani sonuç genelleniyor (§7).

**3. Bazı maçları neden çıkardınız? Test sonucunu iyileştirmek için mi?**
Hayır. 37 maçta `weapon_fire` olayları eksik loglanmış; kill başına ~2 atış görünüyor (gerçekçi değer 6+), bu da isabeti
yapay olarak şişiriyor. Sorunu test hatalarına bakarken fark ettik, bunu saklamıyoruz. Ama sorun dev'de de aynı oranda
(dev %20, test %18) ve filtre test skorunu artırmadı, biraz düşürdü. → §5 duyarlılık, §6.4, slayt *kalite*.

**4. Aynı hileci hem eğitimde hem testte olabilir mi?**
Olabilir ve bunu kontrol edemiyoruz: oyuncu kimlikleri maç başına anonim. Maç düzeyinde bölme aynı maçın sızmasını
engelliyor, aynı hesabın sızmasını engellemiyor. Kısıtlar arasında açıkça yazılı. → §8.

## Yöntem

**5. Neden round düzeyi? Neden oyuncu düzeyi değil?**
Round'lar daha fazla örnek veriyor (≈23 bin satır) ve "kaç round'da yakalarız?" sorusunu cevaplamayı sağlıyor. Karar
oyuncu düzeyinde veriliyor: round skorları ortalamayla birleştiriliyor (dev CV ile seçildi). → §1, slayt *round*.

**6. Feature sayısını nasıl seçtiniz? Göz kararı mı?**
Hayır. Gereksiz çiftler (|ρ| > 0,85) elendi, kalan feature'lar sıralandı, k = 3…17 için 3×5 gruplu CV yapıldı ve 1-SE
kuralıyla en küçük yeterli k = 10 seçildi (en iyi k = 12). → §3, slayt *kfeature*.

**7. Kısayol öğrenme nedir, nasıl fark ettiniz?**
Hilecinin rakipleri de anormal istatistik üretiyor (kurban oldukları için). Yalnız temiz maçlardan negatif alınırsa model
"bu maçta hileci var mı?" sorusunu öğreniyor. Bunu "dürüst oyuncunun maç tipi tahmin edilebiliyor mu?" göstergesiyle
ölçtük (0,5 = kısayol yok). Pilot düzeni CV'de 0,856 vaat edip testte 0,789 veriyor; bizim düzende 0,894 → 0,870.
→ §2, §6.1, slayt *tuzak*.

**8. Neden normal 5-fold CV değil de gruplu CV?**
Aynı maçın round'ları hem eğitimde hem testte olursa sızıntı olur. Rastgele round bölmesi CV'de 0,798 vaat edip testte
0,764 veriyor. Tüm bölmeler maç düzeyinde (StratifiedGroupKFold). → §6.1.

**9. Hiperparametreleri ve feature'ları dev'in tamamında seçtiniz; CV skorları şişik değil mi?**
Biraz şişik olabilir; iç içe (nested) CV yapmadık ve bunu kısıt olarak yazdık. Ama test ve dış doğrulama seti bu
seçimlerden hiç etkilenmedi. Test sonucu (0,870) dev CV'nin (0,896) çok altında değil. → §8.

**10. Isolation Forest'a haksızlık etmediniz mi? k'yı denetimli modeller seçti.**
Bunu test ettik: IF kendi k eğrisinden 1-SE ile k = 17 seçince dev 0,747 → 0,788, test 0,793 → 0,837. İyileşiyor ama
sıralama değişmiyor. Denetimsiz model etiket görmediği için geride kalması beklenen bir sonuç. → §6.10.

## Sonuçlar

**11. En iyi model hangisi?**
Tek bir kazanan yok. XGBoost, RF ve KNN dev'de istatistiksel olarak eşdeğer (Holm p ≥ 0,15); testte üçü de 0,87 civarında.
Doğru cümle: "denetimli üç model eşdeğer, denetimsiz model geride". → §4, slayt *cvkarsilastirma*.

**12. Basit bir K/D kuralı yetmez mi? Makine öğrenmesine gerek var mı?**
Üç kanıt var:
- Testte modeller K/D kuralının +0,027 önünde, ama 29 maçla %95 aralık sıfırı içeriyor. Tek başına kanıt değil.
- Dev'de aynı 25 fold'da kurallar da ölçüldü: modeller K/D'yi +0,06 ile +0,07 farkla, 25 fold'un hepsinde geçiyor;
  Holm sonrası anlamlı (§6.7).
- 6 farklı dev/test bölmesinde fark hep pozitif (+0,03 ile +0,10); bizim bölme modeller için en zoru (§6.8).

- Hiç görülmemiş 67 maçlık dış doğrulamada fark +0,108, %95 aralık [+0,058, +0,163]: sıfırı içermiyor (§7).

Sonuç: model > K/D bulgusu dört ayrı kanıtla tutarlı.

**13. Gerçekte kullanılabilir mi? Ban sistemi olur mu?**
Ban sistemi olmaz. %5 yanlış alarmda hilecilerin yalnız %8'i yakalanıyor. Önerimiz bir **inceleme kuyruğu**: eşik dev'de
%10 yanlış alarm hedefiyle önceden seçildi; testte hilecilerin ~%53'ü yakalandı ve işaretlenenlerin ~%52'si hileci çıktı.
Testte yanlış alarm %17'ye çıktı, dış sette ise %1'e indi: eşikler maçlar arası farklara karşı kırılgan, kullanımda yeniden kalibre edilmeli. → §6.9, slayt *triyaj*, *sinirlar*.

**14. Kaç round yeter?**
Tek round'la dengeli AUC ~0,73, üç round'la ~0,79; sekizden sonra eğri düzleşiyor (~0,80). → slayt *round*.

**15. Model neye bakıyor? İyi oynayan dürüst oyuncuyu hileci sanmıyor mu?**
En büyük katkılar hayatta kalma oranı, atış sayısı, havada geçen süre ve kafaya isabet. Evet, kısmen "iyi oynamayı" da
öğreniyor: dürüstlerde skor–K/D korelasyonu r = 0,60; K/D'si en yüksek %20'nin çoğu işaretleniyor. Bu, beceri ile hile
arasındaki doğal karışıklık ve en önemli sınırlılığımız. → §5, slayt *aciklama*, *sinirlar*.

**16. "Havada geçen süre" neden bu kadar önemli? Bir kayıt hatası olmasın?**
Hilecilerde ortalama ~2 kat yüksek (0,18 vs 0,09–0,10). Bu, bunny-hop (otomatik zıplama) scriptleriyle uyumlu. Varyansının
yalnız %14'ü maçlar arası, yani bir kayıt artefaktı gibi davranmıyor. Çıkarıldığında dev CV 0,894 → 0,887; sonuç bu
feature'a dayanmıyor. → §6.6.

**17. Nişangah feature'larınızın yarısı elenmiş. Boşuna mı uğraştınız?**
İkisi modelde: gizli takip oranı (sıra 4) ve gizli düşmana açı hatası (sıra 5). Prefire ve kilitlenme süresi round'ların
%50'den fazlasında hesaplanamıyor (o round'da düşman görünür olmamış). Birikimli medyanla geri eklemeyi denedik; dev
CV 0,895 → 0,874 düştü. Bilgi diğer feature'larla örtüşüyor; elemek doğru karardı. → §6.3, slayt *nisangah*.

**18. Hilecinin her round'u pozitif mi? Hile her round açık olmayabilir.**
Doğru, bu round etiketlerine gürültü katıyor. Oyuncu düzeyinde ortalamayla birleştirme bunu kısmen telafi ediyor.
Daha iyi bir çözüm çoklu örnek öğrenme (multiple instance learning) olurdu; kapsam dışında bıraktık. → §8.

## Tekrar üretilebilirlik

**19. Sonuçları nasıl doğrulayabilirim?**
`python run_pipeline.py --from design` ham veri olmadan çalışır; repodaki işlenmiş veriden tüm tabloları üretir. Temiz bir
klonda denendi: tasarım, k, test ve bootstrap tabloları birebir aynı çıktı. Her adımın kararı
`memory/EPISODIC_MEMORY.md`'de, logları `logs/`'ta.

**20. Dış doğrulamadaki temiz maçların hepsi uzun; model "uzun maç = temiz" öğrenmiş olmasın?**
Kullanılmamış kısa temiz maç kalmadığı için böyle oldu. Bu yüzden ölçütü yalnız uzun maçlarda (hem hileci hem temiz maç var)
ayrıca hesapladık: modeller 0,90, K/D 0,79. Maç-içi AUC da (uzunluktan bağımsız) aynı yönde. → §7, slayt *dis*.

**21. Test setine kaç kez baktınız?**
Model ve eşik seçimi için hiç. Final değerlendirmede bir kez. Sağlamlık analizlerinde test yalnız raporlama için
kullanıldı. Bir istisnayı açıkça söylüyoruz: kalite sorununu test hatalarına bakarken fark ettik (soru 3).
