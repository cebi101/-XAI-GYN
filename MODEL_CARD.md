# Model Kartı: XAI-GYN (EfficientNet-B0 / ResNet50 + U-Net)

Bu belge, XAI-GYN projesinde eğitilen modellerin ne için yapıldığını, nasıl eğitildiğini, ne kadar başarılı olduğunu ve sınırlılıklarını özetler.

## 1. Model ayrıntıları

| | Sınıflandırıcı | Segmentasyon |
|---|---|---|
| Mimari | EfficientNet-B0 (varsayılan) ve ResNet50 | U-Net (taban 32 kanal, bilinear yukarı örnekleme, 4,3 M parametre) |
| Ön eğitim | ImageNet-1K (transfer öğrenme, tüm katmanlar ince ayar) | Yok (sıfırdan) |
| Girdi | 224×224 RGB, CLAHE (LAB-L) + ImageNet normalizasyonu | 128×128 RGB |
| Çıktı | 2 sınıf softmax: benign / malign | 3 sınıf: arka plan / sitoplazma / çekirdek |
| Dosya | `models/checkpoints/efficientnet_best.pth`, `resnet50_best.pth` (float16) | `models/checkpoints/unet_best.pth` |
| Açıklanabilirlik | Grad-CAM (son evrişim bloğu), LIME, SHAP, karşı-olgusal analiz | N/C oranı, Grad-CAM çekirdek odağı |

## 2. Kullanım amacı

- **Hedef:** Tek hücre Pap smear görüntülerinde anormal (displazi / karsinom) hücre şüphesini işaretlemek ve kararın görüntünün hangi bölgesine dayandığını göstermek. Kullanım, araştırma ve eğitim bağlamında "ikinci görüş" niteliğindedir.
- **Hedef kitle:** Öğrenciler, araştırmacılar, yapay zekâ ile sitoloji konusunda çalışan geliştiriciler.
- **Kapsam dışı:** Klinik tanı, tarama kararı, tam lam (whole-slide) görüntüleri, kolposkopi / ultrason / laparoskopi görüntüleri, eğitim verisinden farklı boyama ya da mikroskop koşulları.

## 3. Eğitim verisi

- `veri setleri/celler_150200`: 1.061 tek hücre görüntüsü, 13 hücre sınıfı.
  - Normal hücreler **benign** sayıldı: 256 görüntü.
  - Displazi ve karsinom hücreleri **malign** sayıldı: 805 görüntü.
- **Etiket:** Dosya adındaki hücre sınıfı kodundan alındı.
- **Bölme:** Lam gruplu ve sınıf oranı korunarak yapıldı. Test seti 221 görüntü, eğitim+doğrulama seti 840 görüntü ve 5 kat.
- **Sınıf dengesizliği:** Ağırlıklı çapraz entropi kaybı ile ele alındı.
- **Segmentasyon maskeleri:** Uzman çizimi değil. Klasik görüntü işlemeyle (koyuluk + boya rengi + çok seviyeli Otsu + biçim kuralı) otomatik üretildi.

## 4. Başarım

Ayrıntılı tablolar ve güven aralıkları için [`sonuclar/OZET.md`](sonuclar/OZET.md) dosyasına bakın.

<!-- METRIKLER -->
**Ayrı test seti** (221 görüntü: 52 benign, 169 malign; eşik 0,5; parantez içinde bootstrap %95 güven aralığı):

| Model | Doğruluk | AUC-ROC | Duyarlılık | Özgüllük | [[TN, FP], [FN, TP]] |
|---|---|---|---|---|---|
| EfficientNet-B0 | 0,982 (0,964–0,995) | 0,996 (0,991–1,000) | 0,994 (0,982–1,000) | 0,942 (0,868–1,000) | [[49, 3], [1, 168]] |
| ResNet50 | 0,977 (0,955–0,995) | 0,996 (0,990–1,000) | 0,976 (0,952–0,994) | 0,981 (0,934–1,000) | [[51, 1], [4, 165]] |

**5 katlı çapraz doğrulama** (ortalama ± std):

| Model | Doğruluk | AUC-ROC | Duyarlılık | Özgüllük |
|---|---|---|---|---|
| EfficientNet-B0 | 0,974 ± 0,016 | 0,998 ± 0,003 | 0,970 ± 0,019 | 0,986 ± 0,013 |
| ResNet50 | 0,984 ± 0,009 | 0,999 ± 0,001 | 0,992 ± 0,011 | 0,953 ± 0,053 |

**En zor alt sınıflar (test):**
- Silindirik (CYL) hücreler: EfficientNet-B0 11 hücrenin 3'üne yanlış alarm verdi.
- Hafif displazi (DM_LET): İki model de aynı hücreyi kaçırdı.

**U-Net:** Test Dice çekirdek 0,885, hücre 0,941 (otomatik maskelere göre). N/C oranı ile benign/malign ayırma AUC 0,895.
<!-- /METRIKLER -->

## 5. Sınırlılıklar ve yanlılık

- **Tek veri kaynağı:** Model başka bir merkezin görüntülerinde denenmedi (dış doğrulama yok). Boyama, mikroskop ve kamera farkları başarımı düşürebilir (domain shift).
- **Kırpma boyutu kısayolu:** Bu veri setinde anormal hücreler daha küçük karelere kırpılmış. Görüntü alanı tek başına test setinde benign/malign ayırımında AUC 0,83 veriyor. Benign ve malign görüntülerin benzer boyutta olduğu alt kümede bu kural şans düzeyine iniyor (AUC 0,56). Model ise orada da AUC 0,987 veriyor. Yani başarı boyut ipucuyla açıklanmıyor, ama boyutun hiç katkısı olmadığı da kanıtlanmış değil.
- **Kontrast bağımlılığı:** Karşı-olgusal analizde kontrast güçlü biçimde azaltılınca malign tahminlerin tamamı benign'e döndü. Soluk boyanmış ya da düşük kontrastlı preparatlarda malign hücreler kaçırılabilir.
- **İkili etiket:** 13 alt sınıf iki gruba indirildi. Örneğin hafif displazi (LET) ile karsinom (CIS) aynı "malign" etiketini taşıyor. Hafif displazi en zor alt sınıflardan biri.
- **Segmentasyon:** Dice skorları otomatik maskelere göre ölçüldü, uzman maskesine göre değil.
- **XAI:** Isı haritaları korelasyona dayanır, tıbbi nedenselliği göstermez. LIME ve SHAP örneklemeye dayalı olduğu için sonuçları örnek sayısına göre biraz değişebilir.

## 6. Etik ve düzenleyici kapsam

Bu yazılım hiçbir sağlık otoritesince (TİTCK, FDA, CE vb.) onaylanmamıştır ve tıbbi cihaz değildir. Yazılım "olduğu gibi" sunulur. Verilen bir karar, uzman sitopatolog değerlendirmesinin yerine geçmez.
