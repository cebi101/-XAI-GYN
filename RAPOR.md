# XAI-GYN: Açıklanabilir Yapay Zekâ ile Servikal Hücre Görüntülerinde Benign / Malign Sınıflandırma

**Dönem Projesi Raporu**

| | |
|---|---|
| Öğrenci | Şeyma Nur ÇEBİ |
| Bölüm | Yazılım Mühendisliği, İstanbul Arel Üniversitesi |
| Ders | Mühendisler için Bilgisayar Programlama |
| Dönem | 2026–2027 Güz |
| Proje deposu | github.com/cebi101/-XAI-GYN |

> Proje araştırma ve eğitim amaçlıdır; klinik tanı aracı değildir.

---

## Özet

Bu projede tek hücre Pap smear görüntülerini iyi huylu (benign) ve kötü huylu (malign) olarak sınıflandıran ve kararını görsel olarak açıklayan bir sistem geliştirildi. 13 hücre sınıfından oluşan 1.061 görüntülük veri seti, hücre sınıfına göre etiketlendi. Aynı lamdan gelen hücrelerin eğitim ve test arasında bölünmemesi için lam gruplu bölme yapıldı. ImageNet ile önceden eğitilmiş EfficientNet-B0 ve ResNet50 modelleri transfer öğrenmeyle eğitildi. Modeller 5 katlı çapraz doğrulamayla seçildi ve eğitimde hiç kullanılmamış ayrı bir test setinde bir kez ölçüldü.

Modelin kararları Grad-CAM, LIME ve SHAP ile açıklandı. Bu üç yöntem silme/ekleme testleri, çekirdek odağı ve süre açısından sayısal olarak karşılaştırıldı. Karşı-olgusal analizde görüntüye kademeli bulanıklık, parlaklık ve kontrast değişikliği uygulanarak kararın hangi koşulda değiştiği ölçüldü. U-Net ile hücre ve çekirdek sınırları çizildi ve çekirdek alanının hücre alanına oranı (N/C) hesaplandı. Sistem Flask REST API ve web arayüzüyle sunuldu: görüntü yükleme, risk skoru, ısı haritası ve PDF rapor. Kod pytest ile test edildi ve Docker ile paketlendi.

**Sonuçlar:**
- **Test seti:** Eğitimde hiç kullanılmamış 221 görüntülük test setinde EfficientNet-B0 AUC 0,996, doğruluk %98,2, duyarlılık %99,4 ve özgüllük %94,2 elde etti. ResNet50'nin sonuçları istatistiksel olarak ayırt edilemeyecek kadar yakındı (AUC 0,996).
- **Kırpma boyutu:** Veri setindeki görüntü boyutu ipucunun bu başarıyı açıklamadığı ayrıca gösterildi.
- **XAI yöntemleri:** Grad-CAM, LIME ile benzer sadakatte, çok daha hızlı ve çekirdeğe en çok odaklanan yöntem oldu.
- **Karşı-olgusal analiz:** Modelin düşük kontrastlı görüntülerde malign hücreleri kaçırabileceği ortaya çıktı.

---

## 1. Giriş

Rahim ağzı (serviks) kanseri, erken evrede yakalandığında büyük ölçüde tedavi edilebilir. Erken tanıda en yaygın yöntem Pap smear taramasıdır. Bu yöntemde mikroskop altındaki hücreler uzmanlar tarafından tek tek incelenir. Süreç zaman alır ve değerlendirmeler kişiden kişiye değişebilir.

Derin öğrenme modelleri bu görüntüleri yüksek doğrulukla sınıflandırabilir, ancak kararlarını nasıl verdikleri çoğu zaman görülemez ("kara kutu" sorunu). Sağlık gibi hatanın bedelinin yüksek olduğu alanlarda yalnızca "malign" demek yetmez; modelin görüntünün hangi bölgesine baktığı ve kararının ne kadar kırılgan olduğu da bilinmelidir. Açıklanabilir yapay zekâ (XAI) yöntemleri bu soruya cevap arar.

## 2. Amaç ve Kapsam

Projenin amaçları şunlardır:

1. Servikal hücre görüntülerini benign / malign olarak sınıflandıran bir model geliştirmek ve iki mimariyi (EfficientNet-B0, ResNet50) karşılaştırmak.
2. Modelin kararını Grad-CAM, LIME ve SHAP ile görünür hâle getirmek ve bu yöntemleri sayısal ölçütlerle karşılaştırmak.
3. Karşı-olgusal analizle kararın bulanıklık, parlaklık ve kontrast değişikliklerine karşı ne kadar dayanıklı olduğunu ölçmek.
4. U-Net ile hücre ve çekirdek sınırlarını çizmek.
5. Bunları bir web uygulamasıyla sunmak ve yazılımı test edilmiş, sürüm kontrollü ve paketlenmiş hâle getirmek.

Taahhüt belgesindeki her maddenin nasıl karşılandığı [Bölüm 8](#8-taahhüt-maddelerinin-karşılanması)'de tablo olarak verilmiştir.

## 3. Veri Seti

### 3.1 İçerik

Veri seti `veri setleri/celler_150200/` klasöründeki **1.061** tek hücre görüntüsünden oluşur. Her görüntü bir hücreyi ortalayacak şekilde kırpılmıştır. Hücre sınıfı dosya adının başındaki koddan okunur (ör. `CIS01001.JPG` → CIS).

<!-- VERI_KAYNAGI: Veri setinin nereden alındığı (kurum / yayın / bağlantı) ve kullanım izni buraya yazılmalı. Repoda bu bilgi yok. -->

| Grup | Hücre sınıfı (kod: adet) | Etiket | Toplam |
|---|---|---|---|
| Normal | SUPER: 52, INTER: 50, PARA: 50, CYL: 50, META_: 54 | benign | 256 |
| Displazi | LET: 100, MOD: 100, SVAR: 106, DM_LET: 57, DM_MOD: 53, DM_SVAER: 47 | malign | 463 |
| Karsinom | CIS: 225, AIS: 117 | malign | 342 |
| **Toplam** | | | **1.061** (256 benign / 805 malign) |

Veri dengesizdir: her 4 görüntüden yaklaşık 3'ü malign. Bu nedenle eğitimde sınıf ağırlıklandırması kullanıldı ve değerlendirmede doğruluğun yanında duyarlılık, özgüllük ve dengeli doğruluk da raporlandı.

### 3.2 Etiketleme

Etiket dosya adındaki hücre sınıfından alınır: normal sınıflar benign, displazi ve karsinom sınıfları malign (`src/dataset.py`, `CELL_CLASSES`).

Projenin önceki sürümünde etiket, `celler_150200-1.txt` dosyasındaki TRUE/FALSE sütunundan alınıyordu. İnceleme sırasında bu sütunun benign/malign bilgisi **olmadığı** görüldü: normal CYL ve SUPER hücrelerinin tamamı bu sütunda TRUE, bazı karsinom hücreleri ise FALSE görünüyordu. Ayrıca txt dosyasındaki 47 DM_SVAER adı dosya adlarıyla eşleşmediği için bu görüntüler veri setine hiç girmiyordu. Her iki sorun da düzeltildi; 1.061 görüntünün hepsi doğru etiketle kullanılıyor ve bunu doğrulayan birim testleri yazıldı (`tests/test_dataset.py`).

### 3.3 Eğitim / doğrulama / test ayrımı

Dosya adındaki numara, hücrenin hangi lamdan (preparattan) geldiğini gösterir (ör. `CIS01001` ve `CIS01002` aynı lamdandır). Aynı lamdan gelen hücreler birbirine çok benzediği için bunlar eğitim ve test arasında bölünürse test başarısı olduğundan yüksek çıkar. Bu "veri sızıntısını" önlemek için **lam gruplu, sınıf oranını koruyan** bölme (`StratifiedGroupKFold`) kullanıldı:

- Görüntülerin yaklaşık %20'si (**221** görüntü: 52 benign / 169 malign, 164 lam) ayrı **test seti** olarak ayrıldı. Test seti yalnızca en sonda, bir kez kullanıldı.
- Kalan **840** görüntü (204 benign / 636 malign) **5 kata** bölündü. Her katta bir kat doğrulama, dördü eğitim için kullanıldı.
- Bölme sabit bir tohumla (`seed=42`) üretilip `data/splits.csv` dosyasına kaydedildi. Hiçbir lamın iki tarafta birden olmadığı her çalıştırmada kod tarafından kontrol edilir.

## 4. Yöntem

### 4.1 Ön işleme ve veri artırma

Tüm görüntüler 224×224 boyutuna getirildi. Ardından **CLAHE** (kontrast sınırlı uyarlamalı histogram eşitleme) uygulandı. CLAHE, görüntüyü küçük karelere bölüp her birinde kontrastı ayrı ayrı artırır; böylece çekirdek ve sitoplazma sınırları belirginleşir. Renk bozulmasın diye yalnızca LAB renk uzayının parlaklık (L) kanalına uygulandı (kırpma sınırı 2,0, 8×8 kare).

Eğitimde aşırı öğrenmeyi azaltmak için Albumentations kütüphanesiyle şu veri artırma adımları rastgele uygulandı: yatay/dikey çevirme, 90° döndürme, küçük kaydırma-ölçekleme-döndürme (±%5, %90–110, ±20°), renk oynaması (parlaklık, kontrast ve doygunluk ±%15), hafif Gauss bulanıklığı ve gürültü. Doğrulama, test ve web tahmininde yalnızca Resize → CLAHE → normalizasyon uygulanır. Eğitim ile tahminin **aynı** ön işlemi kullandığı, checkpoint içine yazılan `use_clahe` bilgisiyle garanti altına alındı (`src/preprocess.py`).

### 4.2 Sınıflandırma modelleri

| | EfficientNet-B0 | ResNet50 |
|---|---|---|
| Parametre sayısı | ~4,0 M | ~23,5 M |
| Ön eğitim | ImageNet | ImageNet |
| Sınıflandırıcı başı | Dropout(0,3) + Linear(1280→2) | Dropout(0,3) + Linear(2048→2) |
| Öğrenme oranı | 3·10⁻⁴ | 1·10⁻⁴ |

Her iki modelde de **transfer öğrenme** kullanıldı: ImageNet'te öğrenilmiş ağırlıklarla başlanıp tüm ağ bu veri setinde ince ayarlandı (fine-tuning). Ortak eğitim ayarları:

- **Kayıp:** Ağırlıklı çapraz entropi. Sınıf ağırlıkları eğitim kümesindeki sınıf sıklığıyla ters orantılıdır; bu sayede az olan benign sınıftaki hatalar daha çok cezalandırılır.
- **Eniyileyici:** AdamW (ağırlık sönümü 10⁻⁴). Öğrenme oranı kosinüs eğrisiyle azaltıldı (CosineAnnealingLR).
- **Erken durdurma:** En fazla 30 epoch. Doğrulama AUC'si 8 epoch boyunca iyileşmezse eğitim durdurulur ve en iyi epoch'un ağırlıkları kullanılır.
- **Donanım:** Apple M3 (PyTorch MPS), batch boyutu 32.

### 4.3 Değerlendirme protokolü

1. **Çapraz doğrulama (model seçimi):** Her model 5 katın her birinde ayrı ayrı eğitildi. Doğrulama metriklerinin ortalaması ve standart sapması raporlandı. Katlarda en iyi sonucun alındığı epoch'ların ortancası, son modelin epoch sayısı olarak seçildi.
2. **Karar eşiği:** Varsayılan eşik 0,5'tir. Ek olarak katlardaki tahminlerden (out-of-fold) duyarlılık + özgüllük − 1 değerini en büyük yapan **Youden eşiği** hesaplandı. Bu eşik test verisine bakılmadan belirlendi.
3. **Son model ve test:** Model 840 görüntünün tamamıyla seçilen epoch sayısı kadar yeniden eğitildi ve 221 görüntülük test setinde **bir kez** değerlendirildi.
4. **Metrikler:** Doğruluk (accuracy), F1 skoru, AUC-ROC, duyarlılık (malign yakalama oranı), özgüllük (benign'i doğru tanıma oranı), dengeli doğruluk ve karmaşıklık matrisi. Test metrikleri için 1.000 tekrarlı bootstrap ile %95 güven aralıkları hesaplandı.
5. **Model karşılaştırması:** İki modelin aynı test görüntülerindeki hataları McNemar testiyle, AUC farkı ise bootstrap ile karşılaştırıldı (`src/rapor.py`).

### 4.4 Açıklanabilirlik (XAI)

| Yöntem | Nasıl çalışır | Uygulama |
|---|---|---|
| **Grad-CAM** | Son evrişim katmanının aktivasyonlarını, hedef sınıfın bu aktivasyonlara göre gradyanıyla ağırlıklandırır. Sonuç, modelin baktığı bölgeleri gösteren kaba bir ısı haritasıdır. | `src/xai/gradcam.py`. Hook'larla elle yazıldı; hook'lar her kullanımdan sonra kaldırılır. |
| **LIME** | Görüntüyü süperpiksellere (SLIC ile ~60 benzer renkli bölge) böler, rastgele bölgeleri kapatıp modelin tepkisini ölçer ve bu tepkiye basit bir doğrusal model uydurur. | `src/xai/lime_explain.py`, 500 örnek. |
| **SHAP** | Her pikselin tahmine katkısını oyun teorisindeki Shapley değerleriyle tahmin eder. Gradyan tabanlı yaklaşım (GradientExplainer) kullanıldı; referans olarak gerçek hücre görüntüleri alındı. | `src/xai/shap_explain.py`, 50 örnek. |

**Karşı-olgusal analiz** (`src/xai/counterfactual.py`): "Görüntü şöyle olsaydı karar değişir miydi?" sorusunu sorar. Görüntüye beş değişiklik, her biri 11 kademede (0 = değişiklik yok, 1 = en güçlü) uygulandı:

| Değişiklik | En güçlü kademede |
|---|---|
| Bulanıklık | Gauss σ = kısa kenarın %5'i |
| Parlaklık artışı / azalışı | Piksel değerlerine ±100 |
| Kontrast azalışı | Kontrast %10'a iner |
| Kontrast artışı | Kontrast 2 katına çıkar |

Her kademede malign olasılığı yeniden hesaplandı. Kararın değiştiği en küçük kademe "karşı-olgusal eşik" olarak kaydedildi. Değişiklik kararı hiç değiştirmiyorsa karar o değişikliğe karşı dayanıklı sayıldı.

**XAI yöntemlerinin karşılaştırılması** (`src/xai/karsilastirma.py`): Üç yöntem tüm test setinde, referans olarak eklenen rastgele bir haritayla birlikte şu ölçütlerle karşılaştırıldı:

- **Silme AUC (düşük = iyi):** Haritanın en önemli dediği pikseller %5'lik adımlarla bulanık karşılıklarıyla değiştirilir. Tahmin edilen sınıfın olasılığı ne kadar hızlı düşerse harita modele o kadar "sadıktır".
- **Ekleme AUC (yüksek = iyi):** Bunun tersi; bulanık görüntüye en önemli pikseller sırayla geri eklenir.
- **Çekirdek odağı:** Haritanın en yoğun %20'lik kısmının ne kadarının hücre çekirdeğine düştüğü. Bu oran çekirdeğin görüntüdeki alan payına bölünerek **kaldıraç** elde edildi: 1 şans düzeyidir, 1'den büyük değer haritanın çekirdeğe şanstan fazla odaklandığını gösterir. Sitopatolojide malignite bulgularının çoğu çekirdekte olduğu için bu ölçüt anlamlıdır.
- **Yöntemler arası uyum:** Harita çiftleri arasında Spearman korelasyonu ve en yoğun %20 bölgelerin örtüşmesi (IoU).
- **Süre:** Görüntü başına saniye.

### 4.5 Segmentasyon (U-Net)

Veri setinde elle çizilmiş hücre/çekirdek maskesi **yoktur**. Bu nedenle iki aşamalı bir yol izlendi:

1. **Otomatik (sözde) maske üretimi** (`src/segmentation.py`): Çekirdek, Pap boyasında hem koyu hem de mavi-mor tonludur. Bu iki özellik birleştirildi (renk ağırlığı 0,7), çok seviyeli Otsu eşiklemesiyle hücre ve çekirdek bölgeleri ayrıldı. Görüntü merkezine yakın, yeterince dolgun (solidity) bileşen çekirdek olarak seçildi. Üretilen maskeler 60 rastgele görüntüde gözle kontrol edildi (`sonuclar/segmentasyon/otomatik_maske_kontrol_60_ornek.jpg`); bunların 4–5'inde belirgin hata görüldü.
2. **U-Net eğitimi:** 3 sınıflı (arka plan, sitoplazma, çekirdek) bir U-Net (32 temel kanal, 128×128 giriş) bu maskelerle 40 epoch eğitildi. Kayıp olarak çapraz entropi + Dice kaybı kullanıldı. Sınıflandırmayla aynı eğitim/test ayrımı kullanıldı.

U-Net çıktısından **N/C oranı** (çekirdek alanı / hücre alanı) hesaplandı. Yüksek N/C oranı sitopatolojide bilinen bir malignite bulgusudur; bu nedenle oran hem web arayüzünde gösterildi hem de tek başına ne kadar ayırt edici olduğu ölçüldü.

### 4.6 Yazılım mimarisi

Kod, her biri tek bir işten sorumlu modüllere ayrıldı:

```text
src/dataset.py       → etiketleme, lam gruplu bölme, PapSmearDataset (torch Dataset)
src/preprocess.py    → CLAHE, veri artırma akışları
src/model.py         → XAIGynModel (EfficientNet-B0 / ResNet50), checkpoint kaydet/yükle
src/train.py         → çapraz doğrulama, son model, test değerlendirmesi
src/evaluate.py      → metrikler, bootstrap güven aralığı, grafikler
src/segmentation.py  → sözde maske, U-Net eğitimi, N/C oranı
src/models/unet.py   → UNet mimarisi
src/xai/             → GradCAM sınıfı, LIME, SHAP, karşı-olgusal analiz, karşılaştırma
src/rapor.py         → model karşılaştırması, boyut analizi, sonuç özeti
web/app.py           → Flask REST API (ModelService sınıfı modelleri bir kez yükler)
web/pdf_generator.py → ReportLab ile Türkçe karakter destekli PDF rapor
```

**Nesne yönelimli yapı:** Başlıca sınıflar `PapSmearDataset` (PyTorch `Dataset` alt sınıfı), `XAIGynModel` ve `UNet` (`nn.Module` alt sınıfları), `GradCAM` (bağlam yöneticisi olarak kullanılabilir, hook'ları kendisi temizler), `ModelService` (web uygulamasında modelleri bir kez, iş parçacığı güvenli biçimde yükler) ve PDF'i sayfalara bölerek yazan `_Writer`'dır.

**Hata yönetimi:** API eksik dosya, desteklenmeyen uzantı, bozuk görüntü, çok küçük görüntü ve 32 MB'tan büyük dosya için anlamlı hata mesajları ve doğru HTTP kodları (400, 413) döndürür. Checkpoint yüklemesi katı (strict) yapılır; uyumsuz bir ağırlık dosyası sessizce yüklenmez, hata verir. Model ağırlığı bulunamazsa arayüz bunu kullanıcıya açık bir uyarıyla gösterir.

**REST API:**

| Uç nokta | Yöntem | Açıklama |
|---|---|---|
| `/` | GET | Web arayüzü |
| `/health` | GET | Sunucu, sınıflandırma modelleri ve U-Net durumu |
| `/model_info` | GET | Çapraz doğrulama ve test metrikleri |
| `/predict` | POST | Görüntü + XAI yöntemi + model seçimi → sınıf, risk skoru, ısı haritası, segmentasyon, karşı-olgusal grafik |
| `/generate_pdf` | POST | `/predict` sonucunu PDF rapora çevirir |

**Test, sürüm kontrolü ve paketleme:**

- `tests/` klasöründe pytest ile yazılmış **104** birim ve uçtan uca test bulunur (projenin önceki sürümünde 27). Testler etiketlemeyi, lam sızıntısı olmadığını, ön işlemeyi, model ve checkpoint'leri, metrik hesaplarını, XAI çıktılarının biçimini, karşı-olgusal analizi, segmentasyonu ve API'nin hem doğru hem hatalı isteklere verdiği cevapları kapsar. `tests/test_tekrarlanabilirlik.py`, eğitilmiş modellerin raporlanan test olasılıklarını aynen ürettiğini denetler.
- Testlerin hepsi geliştirme bilgisayarında (macOS, Apple M3), Docker konteynerinde ve GitHub Actions'ta (Ubuntu) geçti. GitHub Actions her pull request'te testleri çalıştırır, Docker imajını derler ve `/health` uç noktasını kontrol eder (`.github/workflows/testler.yml`).
- Geliştirme Git ile yapıldı. Değişiklikler ayrı bir dalda, konusuna göre ayrılmış commit'lerle tutuldu ve GitHub'a pull request olarak gönderildi.
- `Dockerfile`, Python 3.11 tabanlı, yalnızca CPU sürümü PyTorch içeren ve root olmayan kullanıcıyla çalışan bir imaj üretir. Kütüphane sürümleri eğitim ortamına sabitlenmiştir (Bölüm 5.9). Uygulama gunicorn ile sunulur; `/health` uç noktası Docker sağlık kontrolü için kullanılır.

## 5. Bulgular

Tüm sayılar `python -m src.rapor` ile üretilen [`sonuclar/OZET.md`](sonuclar/OZET.md) dosyasından alınmıştır.

### 5.1 Çapraz doğrulama

| Model | Doğruluk | Dengeli doğruluk | AUC-ROC | F1 (malign) | Duyarlılık | Özgüllük |
|---|---|---|---|---|---|---|
| EfficientNet-B0 | 0,974 ± 0,016 | 0,978 ± 0,014 | 0,998 ± 0,003 | 0,982 ± 0,011 | 0,970 ± 0,019 | 0,986 ± 0,013 |
| ResNet50 | 0,984 ± 0,009 | 0,973 ± 0,024 | 0,999 ± 0,001 | 0,989 ± 0,006 | 0,992 ± 0,011 | 0,953 ± 0,053 |

![Çapraz doğrulama](sonuclar/capraz_dogrulama/cv_karsilastirma.png)

Her iki model de tüm katlarda yüksek ve tutarlı sonuç verdi. En iyi epoch'lar EfficientNet-B0'da 19, 1, 4, 29, 4 (son model 4 epoch), ResNet50'de 8, 8, 16, 24, 13 (son model 13 epoch) oldu. EfficientNet-B0'da doğrulama AUC'si ilk epoch'larda zaten 0,99'un üzerine çıktığı için en iyi epoch katlar arasında çok değişti. Bu, önceden eğitilmiş ağın görevi hızla öğrendiğini gösterir.

### 5.2 Ayrı test seti (221 görüntü, eşik 0,5)

| Model | Doğruluk | Dengeli doğruluk | AUC-ROC | F1 (malign) | Duyarlılık | Özgüllük | [[TN, FP], [FN, TP]] |
|---|---|---|---|---|---|---|---|
| EfficientNet-B0 | 0,982 | 0,968 | 0,996 | 0,988 | **0,994** | 0,942 | [[49, 3], [1, 168]] |
| ResNet50 | 0,977 | 0,979 | 0,996 | 0,985 | 0,976 | **0,981** | [[51, 1], [4, 165]] |

%95 güven aralıkları (bootstrap):

| Model | Doğruluk | AUC-ROC | Duyarlılık | Özgüllük |
|---|---|---|---|---|
| EfficientNet-B0 | 0,964–0,995 | 0,991–1,000 | 0,982–1,000 | 0,868–1,000 |
| ResNet50 | 0,955–0,995 | 0,990–1,000 | 0,952–0,994 | 0,934–1,000 |

| Karmaşıklık matrisi (EfficientNet-B0) | Karmaşıklık matrisi (ResNet50) |
|---|---|
| ![EfficientNet-B0](sonuclar/test/efficientnet_karmasiklik_matrisi.png) | ![ResNet50](sonuclar/test/resnet50_karmasiklik_matrisi.png) |

![ROC eğrileri](sonuclar/test/roc_karsilastirma.png)

Test sonuçları çapraz doğrulama ortalamalarıyla tutarlıdır. Çapraz doğrulama tahminlerinden seçilen Youden eşiği testte sonucu iyileştirmedi (EfficientNet-B0 için eşik 0,371 aynı sonucu, ResNet50 için eşik 0,738 doğruluğu 0,973'e indirdi). Bu nedenle web uygulamasında 0,5 eşiği kullanıldı.

### 5.3 İki modelin karşılaştırılması

- **Hatalar:** Aynı test görüntülerinde yalnız EfficientNet-B0'ın doğru bildiği 4, yalnız ResNet50'nin doğru bildiği 3 görüntü var. McNemar testi p = 1,00.
- **AUC farkı:** +0,0001, %95 güven aralığı [−0,004, +0,004].
- **Sonuç:** Bu test seti büyüklüğünde iki modelin genel başarısı istatistiksel olarak ayırt edilemiyor.
- **Hata türü farkı:** EfficientNet-B0 daha duyarlı (yalnız 1 malign hücreyi kaçırdı, 3 yanlış alarm verdi). ResNet50 daha özgül (1 yanlış alarm, ama 4 kaçırılan malign hücre).
- **Tercih:** Taramada malign bir hücreyi kaçırmak, yanlış alarmdan daha pahalıdır. EfficientNet-B0 ayrıca yaklaşık 6 kat daha az parametreye sahip (4,0 M / 23,5 M). Bu nedenle web uygulamasında varsayılan model olarak EfficientNet-B0 seçildi.

### 5.4 Hata analizi (alt sınıflara göre)

| Alt sınıf | Etiket | n | EfficientNet-B0 | ResNet50 |
|---|---|---|---|---|
| CYL (silindirik hücre) | benign | 11 | 8/11 | 10/11 |
| DM_LET (hafif displazi, metaplastik) | malign | 12 | 11/12 | 11/12 |
| AIS (adenokarsinoma in situ) | malign | 27 | 27/27 | 26/27 |
| LET (hafif displazi) | malign | 20 | 20/20 | 19/20 |
| MOD (orta displazi) | malign | 18 | 18/18 | 17/18 |
| Diğer 8 alt sınıf | | 133 | 133/133 | 133/133 |

- **EfficientNet-B0'ın yanlış alarmları:** Üçü de silindirik (CYL) hücre.
- **Ortak hata:** İki model de aynı hafif displazi hücresini (DM_LET51001) çok düşük malign olasılığıyla kaçırdı (0,003 ve 0,001).

### 5.5 Kırpma boyutu kısayolu

Veri setinde anormal hücreler daha küçük karelere kırpılmıştır: ortanca kenar uzunluğu benign görüntülerde 192 px, malign görüntülerde 108 px.

| Test kümesi | Yalnızca boyut (AUC) | EfficientNet-B0 (AUC / doğruluk) | ResNet50 (AUC / doğruluk) |
|---|---|---|---|
| Tüm test seti (n = 221) | 0,828 | 0,996 / 0,982 | 0,996 / 0,977 |
| Benzer boyutlu alt küme (n = 79; 21 benign, 58 malign) | **0,560** | **0,987 / 0,962** | **0,989 / 0,949** |

Benzer boyutlu alt kümede boyut kuralı şans düzeyine inerken iki model de yüksek başarısını korudu.

### 5.6 XAI yöntemlerinin karşılaştırılması (EfficientNet-B0, 221 test görüntüsü)

| Yöntem | Silme AUC ↓ | Ekleme AUC ↑ | Çekirdek odağı | Kaldıraç (ortanca) | Süre (sn/görüntü) |
|---|---|---|---|---|---|
| Grad-CAM | 0,628 | 0,871 | **%61,0** | **4,24** | **0,31** |
| LIME | **0,624** | **0,896** | %38,9 | 2,46 | 13,72 |
| SHAP | 0,676 | 0,843 | %50,0 | 3,24 | 5,48 |
| Rastgele (referans) | 0,807 | 0,795 | %17,5 | 0,91 | – |

| Yöntem çifti | Spearman korelasyonu | En yoğun %20 bölge örtüşmesi (IoU) |
|---|---|---|
| Grad-CAM – LIME | 0,418 | 0,325 |
| Grad-CAM – SHAP | 0,516 | 0,361 |
| LIME – SHAP | 0,247 | 0,237 |

![Silme ve ekleme eğrileri](sonuclar/xai/efficientnet_silme_ekleme_egrileri.png)

![XAI örnekleri](sonuclar/xai/efficientnet_xai_ornekler.png)

- **Silme testi:** Görüntülerin %98,6'sında (LIME), %94,6'sında (Grad-CAM) ve %91'inde (SHAP) rastgele haritadan daha düşük silme AUC'si elde edildi.
- **Çekirdek odağı tahmine göre değişiyor:** Grad-CAM'in en yoğun %20'lik bölgesinin çekirdekte olan payı malign tahminlerde %75, benign tahminlerde %12.

### 5.7 Karşı-olgusal analiz (EfficientNet-B0, 221 test görüntüsü)

| Değişiklik | Kararı değişen görüntü | Küçük değişiklikle (≤ %20) değişen | Kararın değiştiği ortanca şiddet |
|---|---|---|---|
| Bulanıklık artışı | %24,9 | %5,0 | %40 |
| Parlaklık artışı | %37,1 | %1,4 | %90 |
| Parlaklık azalışı | %26,7 | %0,9 | %80 |
| Kontrast azalışı | %78,3 | %1,4 | %90 |
| Kontrast artışı | %5,0 | %0,0 | %60 |

- **Dayanıklılık:** Ortalama %65,6 (değişiklik türlerinin ortalama ne kadarı kararı değiştirmedi). Benign tahminlerde %83, malign tahminlerde %61.
- **Kontrast azalışı:** Malign tahminlerin %100'ünü benign'e çevirdi, benign tahminlerin ise yalnızca %4'ünü değiştirdi.
- **Parlaklık artışı:** Malign tahminlerin %45'ini, benign tahminlerin %10'unu değiştirdi.

### 5.8 Segmentasyon (U-Net)

| Ölçüt | Değer |
|---|---|
| Test Dice, çekirdek (otomatik maskelere göre) | 0,885 |
| Test Dice, hücre (otomatik maskelere göre) | 0,941 |
| N/C oranıyla benign/malign ayırma (AUC), U-Net | 0,895 |
| N/C oranıyla benign/malign ayırma (AUC), otomatik maske | 0,889 |
| Ortanca N/C oranı: benign / malign | 0,11 / 0,39 |

![U-Net test örnekleri](sonuclar/segmentasyon/unet_test_ornekleri.jpg)

### 5.9 Web uygulaması

Web uygulaması gerçek modellerle hem yerel olarak hem de Docker konteynerinde çalıştırıldı.

- **Analiz süresi:** Docker konteynerinde (CPU) bir görüntünün tam analizi (sınıflandırma, U-Net ve 55 görüntülük karşı-olgusal analiz dahil) Grad-CAM ile 2–5 saniye, LIME ile ~8 saniye, SHAP ile ~16 saniye sürdü. Konteyner iki model yüklüyken ~1 GB bellek kullandı.
- **Tekrarlanabilirlik:** Konteynerin (Apple Silicon) 221 test görüntüsünde ürettiği tahminler raporlanan tahminlerle aynı. Karmaşıklık matrisleri birebir tuttu. x86_64 işlemcili GitHub Actions sunucusunda kayan nokta farkları nedeniyle olasılıklar en fazla ~0,003 oynadı.
- **Kütüphane sürümleri:** Kütüphane sürümleri sabitlenmeden önce yeni OpenCV sürümü (5.1) görüntü yeniden boyutlandırmayı biraz farklı yaptığı için olasılıklar 0,1'e kadar kayıyordu. Bu yüzden sürümler sabitlendi ve bunu denetleyen bir test eklendi (`tests/test_tekrarlanabilirlik.py`).

![Web arayüzü (Docker konteynerinden, test setindeki bir orta displazi hücresi)](docs/ekran_goruntuleri/arayuz.jpg)

## 6. Tartışma ve Sınırlılıklar

**Yüksek başarı neyi gösteriyor, neyi göstermiyor?** Test setinde AUC 0,996 ve doğruluk %98,2 elde edildi. Bu sonuç lam gruplu, eğitimde hiç kullanılmamış bir test setinde ve tek seferlik ölçümle alındığı için ezberden kaynaklanmıyor. Çapraz doğrulama ortalamalarıyla da tutarlı. Ancak yüksek başarı görevin bu veri setinde görece kolay olmasından da kaynaklanıyor: Görüntüler tek hücreyi ortalayacak şekilde kırpılmış, sınıflar uzmanlarca ayrılmış ve "normal ↔ displazi/karsinom" ayrımı, displazinin dereceleri arasındaki ayrıma göre daha belirgin. Gerçek taramada ise model, üst üste binen hücreler, kan ve iltihap içeren tüm preparat görüntüleriyle karşılaşır. Bu çalışma o durumu kapsamıyor.

**Kırpma boyutu kısayolu.** Veri setinde anormal hücreler daha küçük karelere kırpıldığı için görüntü boyutu tek başına güçlü bir ipucu (test AUC 0,83). Model, benign ve malign görüntülerin benzer boyutta olduğu alt kümede de yüksek başarısını korudu: orada boyut kuralı şans düzeyine inerken (AUC 0,56) model AUC 0,987'de kaldı. Bu, modelin kararını ağırlıklı olarak hücre görünümünden verdiğini gösteriyor. Yine de boyut bilgisinin karara hiç katkı yapmadığı kanıtlanmış değildir. Daha kesin bir sınama için görüntüler aynı ölçekte kırpılmalıdır.

**Hatalar.** Test setindeki 4 hatanın 3'ü normal silindirik (CYL, endoservikal) hücrelerin malign sanılmasıdır. Bu hücrelerin çekirdeği hücrenin bir ucunda yer alır ve görece büyüktür. Modelin bu görünümü anormal hücrelere benzetmiş olması akla yatkın bir açıklamadır, ancak bu çalışmada kanıtlanmamıştır. Kaçırılan tek malign hücre ise hafif displazidir (DM_LET). Hafif displazi normale en yakın anormal sınıf olduğu için en zor ayrım da budur. Test setinde yalnızca 52 benign görüntü bulunduğundan özgüllüğün güven aralığı geniştir (%86,8–100). Tek bir ek hata bile özgüllüğü yaklaşık 2 puan değiştirir.

**XAI yöntemleri.** Üç yöntem de silme ve ekleme testlerinde rastgele haritadan açıkça daha iyidir. Örneğin LIME görüntülerin %98,6'sında, Grad-CAM %94,6'sında, SHAP %91'inde rastgele haritadan daha düşük silme AUC'si verdi. Yani üçü de modelin gerçekten kullandığı bölgeleri büyük ölçüde gösteriyor. Grad-CAM ve LIME'ın modele sadakati birbirine yakın, ancak Grad-CAM yaklaşık 44 kat daha hızlı (0,3 sn'ye karşı 13,7 sn) ve hücre çekirdeğine en çok odaklanan yöntem. Bu nedenle web uygulamasında varsayılan yöntem olarak Grad-CAM kullanıldı. 50 örnekle çalışan SHAP haritaları daha gürültülü çıktı. Örnek sayısı artırılırsa sonucun iyileşmesi beklenir ama süre de uzar.

Çekirdek odağı tahmin edilen sınıfa göre belirgin biçimde değişiyor. Model malign dediğinde Grad-CAM'in en yoğun bölgesinin %75'i çekirdekte, benign dediğinde ise yalnızca %12'si. Yani model malign kararında çekirdeğe, benign kararında geniş sitoplazmaya bakıyor. Bu davranış sitopatolojide kullanılan çekirdek/sitoplazma oranı ölçütüyle uyumludur.

Yöntemler arası uyum ise düşük-orta düzeydedir (Spearman 0,25–0,52). Aynı karar için üç yöntem farklı bölgeleri öne çıkarabiliyor. Bu nedenle tek bir ısı haritası "modelin gerekçesi" olarak sunulmamalıdır. Isı haritaları modelin nereye baktığını gösterir, kararın tıbben doğru bir nedene dayandığını kanıtlamaz.

**Karşı-olgusal analiz.** Model küçük görüntü değişikliklerine karşı dayanıklı. %20 ve daha küçük değişiklikler kararı görüntülerin en fazla %5'inde değiştirdi (bulanıklıkta). Ancak analiz önemli bir zayıflığı ortaya çıkardı. Kontrast güçlü biçimde azaltıldığında malign tahminlerin **tamamı** benign'e döndü, benign tahminlerin ise yalnızca %4'ü değişti. Model maligniteyi büyük ölçüde çekirdeğin koyu boyanmasına (hiperkromazi) ve kontrasta dayandırıyor. Bu sitolojik olarak anlamlı bir özellik olsa da soluk boyanmış ya da düşük kontrastlı bir preparatta malign hücrelerin kaçırılabileceği anlamına gelir. Klinik kullanım düşünülürse boya kalitesi kontrolü ve daha geniş kontrast değişimleriyle veri artırma gereklidir. Bu, ısı haritalarının tek başına gösteremeyeceği, karşı-olgusal analizin katkı sağladığı bir bulgudur.

**Segmentasyon.** U-Net uzman maskesi yerine otomatik maskelerle eğitildiği için Dice değerleri (çekirdek 0,885) uzmanla uyumu değil, otomatik yöntemle uyumu ölçer. U-Net'ten hesaplanan N/C oranının ayırma gücü (AUC 0,895), otomatik maskelerden hesaplanandan (0,889) yalnızca biraz yüksektir. Bu da U-Net'in büyük ölçüde otomatik yöntemi taklit ettiğini gösterir. Görsel kontrolde 60 maskeden 4–5'inde belirgin hata vardı. Segmentasyonun tıbbi geçerliliği için uzman çizimi maskelerle doğrulama gerekir.

**Genellenebilirlik.** Tüm görüntüler tek bir kaynaktan geliyor. Model başka bir laboratuvarın boyama, mikroskop ve kamera koşullarında denenmedi. Bu tür modellerin başarısı yeni bir merkezin görüntülerinde belirgin biçimde düşebilir.

**EfficientNet-B0 mi, ResNet50 mi?** İki model test setinde aynı AUC'yi verdi ve aralarındaki fark istatistiksel olarak anlamlı değil. Farklı olan, hata türü. EfficientNet-B0 malign hücreleri kaçırmamaya, ResNet50 yanlış alarm vermemeye daha yatkın. İki modelin hatalarının büyük ölçüde farklı görüntülerde olması (yalnızca 1 ortak hata), ikisinin birlikte kullanılmasının (topluluk modeli) ileride denenebileceğini düşündürüyor. ResNet50'nin çapraz doğrulamadaki özgüllük standart sapması da yüksek (±0,053). Bu, az sayıda benign görüntü içeren katlarda özgüllüğün kolayca oynadığını gösteriyor.

## 7. Sonuç ve Gelecek Çalışmalar

Bu projede tek hücre Pap smear görüntülerini benign / malign olarak sınıflandıran, kararını Grad-CAM, LIME ve SHAP ile açıklayan, kararın dayanıklılığını karşı-olgusal analizle ölçen ve hücre/çekirdek sınırlarını U-Net ile çizen bir sistem geliştirildi. Sistem Flask tabanlı bir web uygulaması olarak sunuldu. Çalışmanın en önemli katkıları şunlardır:

1. Önceki sürümdeki yanlış etiketleme ve eksik veri hataları bulunup düzeltildi. Lam gruplu bölme ile veri sızıntısı önlendi.
2. EfficientNet-B0, eğitimde hiç kullanılmamış 221 görüntülük test setinde AUC 0,996, duyarlılık %99,4 ve özgüllük %94,2 elde etti. Görüntü boyutu kısayolunun bu sonucu açıklamadığı ayrıca gösterildi.
3. XAI yöntemleri yalnızca görsel olarak değil, silme/ekleme testleri, çekirdek odağı ve süre ile sayısal olarak karşılaştırıldı. Grad-CAM hız ve çekirdek odağı açısından en uygun yöntem oldu.
4. Karşı-olgusal analiz, modelin düşük kontrastlı görüntülerde malign hücreleri kaçırabileceğini ortaya koydu. Bu, ısı haritalarının göstermediği somut bir risktir.

**Gelecek çalışmalar:**
- Uzman çizimi maskelerle segmentasyonun doğrulanması.
- Başka merkezlerden gelen görüntülerle dış doğrulama.
- Boya normalizasyonu ve daha geniş kontrast/parlaklık artırmasıyla kontrast bağımlılığının azaltılması.
- Tek hücre yerine tüm preparat görüntülerinde hücre tespiti.
- Olasılıkların kalibrasyonu.
- Açıklamaların sitopatologlarla değerlendirilmesi.

## 8. Taahhüt Maddelerinin Karşılanması

| Taahhüt maddesi | Durum | Nerede |
|---|---|---|
| 1.061 görüntünün hücre sınıfına göre benign/malign etiketlenmesi | Yapıldı | `src/dataset.py`, Bölüm 3.2 |
| CLAHE ile kontrast iyileştirme | Yapıldı | `src/preprocess.py`, Bölüm 4.1 |
| Veri artırma | Yapıldı | `src/preprocess.py`, Bölüm 4.1 |
| EfficientNet-B0 transfer öğrenme | Yapıldı | `src/model.py`, `src/train.py` |
| ResNet50 ile karşılaştırma | Yapıldı | Bölüm 5, `src/rapor.py` |
| Eğitim / doğrulama / test ayrımı | Yapıldı | `data/splits.csv`, Bölüm 3.3 |
| Sınıf dengesizliğine karşı ağırlıklandırma | Yapıldı | `src/train.py` (ağırlıklı çapraz entropi) |
| k-katlı çapraz doğrulama | Yapıldı (k = 5) | `src/train.py`, Bölüm 5 |
| Accuracy, F1, AUC-ROC, karmaşıklık matrisi | Yapıldı | `src/evaluate.py`, `sonuclar/test/` |
| Grad-CAM ısı haritaları | Yapıldı | `src/xai/gradcam.py` |
| LIME ve SHAP açıklamaları | Yapıldı | `src/xai/lime_explain.py`, `src/xai/shap_explain.py` |
| Bulanıklık / parlaklık / kontrast ile karşı-olgusal analiz | Yapıldı | `src/xai/counterfactual.py`, Bölüm 5 |
| XAI yöntemlerinin karşılaştırılması | Yapıldı | `src/xai/karsilastirma.py`, Bölüm 5 |
| U-Net ile hücre / lezyon sınırları | Yapıldı (otomatik maskelerle; Bölüm 6'daki sınırlılığa bakınız) | `src/segmentation.py`, `src/models/unet.py` |
| Flask REST API ve arayüz | Yapıldı | `web/app.py`, `web/templates/` |
| Görüntü yükleme, risk skoru, ısı haritası | Yapıldı | Web arayüzü |
| PDF rapor çıktısı | Yapıldı | `web/pdf_generator.py` |
| Modüler, nesne yönelimli kod; hata yönetimi | Yapıldı | Bölüm 4.6 |
| pytest ile birim testleri | Yapıldı (104 test) | `tests/` |
| Git ile sürüm kontrolü | Yapıldı | GitHub deposu |
| Docker ile paketleme | Yapıldı | `Dockerfile`, `docker-compose.yml` |
| Proje raporu | Bu belge | `RAPOR.md` |
| Sunum | Dönem sonunda hazırlanacak | – |

## 9. Yapay Zekâ Araçlarının Kullanımı

<!-- Bu bölümü teslim etmeden önce kendin gözden geçir ve dersin kurallarına göre düzenle. -->
Projenin geliştirilmesinde kod yazımı, hata ayıklama ve belgelendirme aşamalarında yapay zekâ destekli bir kodlama asistanından (Claude Code) yararlanıldı. Bu katkılar Git geçmişinde ilgili commit'lerde "Co-Authored-By" satırıyla belirtilmiştir. Deney tasarımı, sonuçların yorumlanması ve teslim edilen içeriğin doğruluğunun kontrolü proje sahibinin sorumluluğundadır.

## Kaynaklar

1. Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. *ICML*.
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
3. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *ICCV*.
4. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. *KDD*.
5. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*.
6. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. *MICCAI*.
7. Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization. *Graphics Gems IV*, 474–485.
8. Petsiuk, V., Das, A., & Saenko, K. (2018). RISE: Randomized Input Sampling for Explanation of Black-box Models. *BMVC*. (Silme/ekleme ölçütleri)
9. Wachter, S., Mittelstadt, B., & Russell, C. (2017). Counterfactual Explanations without Opening the Black Box. *Harvard Journal of Law & Technology*, 31(2).
10. Achanta, R., et al. (2012). SLIC Superpixels Compared to State-of-the-Art Superpixel Methods. *IEEE TPAMI*, 34(11).
11. Buslaev, A., et al. (2020). Albumentations: Fast and Flexible Image Augmentations. *Information*, 11(2), 125.
12. Youden, W. J. (1950). Index for Rating Diagnostic Tests. *Cancer*, 3(1), 32–35.
