# XAI-GYN 🔬

> **Açıklanabilir Yapay Zekâ ile Kadın Hastalıklarında Akıllı Görüntü Analizi**
> Servikal (Pap smear) hücre görüntülerinde benign / malign sınıflandırma ve modelin kararlarının görsel olarak açıklanması.

İstanbul Arel Üniversitesi · Yazılım Mühendisliği · *Mühendisler için Bilgisayar Programlama* dönem projesi (2026–2027 Güz).
Proje raporu: [`RAPOR.md`](RAPOR.md) · Tüm sayısal sonuçlar: [`sonuclar/OZET.md`](sonuclar/OZET.md)

> ⚠️ Araştırma ve eğitim amaçlıdır. Klinik tanı aracı değildir.

---

## Ne yapıyor?

1. **Sınıflandırma:** Tek hücre Pap smear görüntüsünü *benign* (normal) veya *malign* (displazi / karsinom) olarak sınıflandırır. Bunun için ImageNet'le önceden eğitilmiş **EfficientNet-B0** ve **ResNet50** üzerinde transfer öğrenme kullanılır.
2. **Açıklama (XAI):**
   - **Grad-CAM, LIME ve SHAP**, modelin görüntünün hangi bölgesine baktığını gösterir.
   - **Karşı-olgusal analiz**, görüntü bulanık, daha parlak/karanlık ya da farklı kontrastta olsaydı kararın değişip değişmeyeceğini ölçer.
3. **Segmentasyon:** **U-Net**, hücre ve çekirdek sınırlarını çizer ve çekirdek/hücre alan oranını (N/C) hesaplar. Ayrıca Grad-CAM dikkatinin ne kadarının çekirdek üzerinde olduğunu ölçer.
4. **Web uygulaması:** Flask REST API ve arayüz üzerinden görüntü yüklenir. Arayüz risk skorunu, ısı haritasını, segmentasyonu ve karşı-olgusal grafiği gösterir ve **PDF rapor** üretir.

## Sonuçlar (özet)

<!-- SONUC_TABLOSU -->
Ayrı test seti: 221 görüntü, eğitimle hiçbir lamı paylaşmıyor, eşik 0,5.

| Model | Doğruluk | AUC-ROC | Duyarlılık | Özgüllük | F1 (malign) | 5 katlı CV AUC |
|---|---|---|---|---|---|---|
| **EfficientNet-B0** (varsayılan) | 0,982 | 0,996 | 0,994 | 0,942 | 0,988 | 0,998 ± 0,003 |
| ResNet50 | 0,977 | 0,996 | 0,976 | 0,981 | 0,985 | 0,999 ± 0,001 |

- **İki modelin farkı:** İstatistiksel olarak anlamlı değil (McNemar p = 1,00). EfficientNet-B0 daha az malign hücre kaçırdığı ve 6 kat küçük olduğu için varsayılan model.
- **Kırpma boyutu:** Benign ve malign görüntülerin benzer boyutta olduğu alt kümede yalnızca boyuta bakan kural şans düzeyine iniyor (AUC 0,56). Model ise başarısını koruyor (AUC 0,987).
- **XAI karşılaştırması:**
  - Grad-CAM ve LIME, silme/ekleme testlerinde benzer sadakatte; SHAP biraz geride. Üçü de rastgele haritadan belirgin biçimde daha iyi.
  - Grad-CAM, LIME'dan yaklaşık 44 kat hızlı (0,3 sn / 13,7 sn) ve çekirdeğe en çok odaklanan yöntem.
- **Karşı-olgusal analiz:** Küçük değişiklikler kararı nadiren değiştiriyor. Ancak kontrast güçlü biçimde azaltılınca malign tahminlerin tamamı benign'e dönüyor, yani model koyu boyanan çekirdeklere dayanıyor.
- **U-Net:** Otomatik maskelere göre Dice değeri çekirdekte 0,885. N/C oranı tek başına AUC 0,895.

Ayrıntılar: [`sonuclar/OZET.md`](sonuclar/OZET.md) · Rapor: [`RAPOR.md`](RAPOR.md)
<!-- /SONUC_TABLOSU -->

## Veri seti

`veri setleri/celler_150200/` klasöründe **1.061** tek hücre görüntüsü ve **13** hücre sınıfı var:

| Grup | Sınıf kodları | Etiket | Adet |
|---|---|---|---|
| Normal | SUPER, INTER, PARA, CYL, META_ | benign | 256 |
| Displazi | LET, MOD, SVAR, DM_LET, DM_MOD, DM_SVAER | malign | 463 |
| Karsinom | CIS, AIS | malign | 342 |

- **Etiket:** Dosya adındaki hücre sınıfı kodundan alınır (`src/dataset.py`). `celler_150200-1.txt` dosyasındaki TRUE/FALSE sütunu benign/malign bilgisi **değildir**. Örneğin normal CYL hücrelerinin hepsi bu sütunda TRUE görünür.
- **Bölme:** Aynı lamdan (slayttan) gelen hücreler aynı tarafta tutulur. Yaklaşık %20'si ayrı **test seti** olarak ayrılır, kalan %80 **5 katlı çapraz doğrulama** için kullanılır. Bölme `data/splits.csv` dosyasında sabittir ve tekrarlanabilir.

## Kurulum

```bash
python3 -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.9+ gerekir. Komutlar macOS ve Linux içindir; Windows'ta `python3` yerine `python` yazın. Apple Silicon'da (MPS) ve NVIDIA GPU'da (CUDA) otomatik hızlanır, ikisi de yoksa CPU'da çalışır.

## Kullanım

```bash
# Web arayüzü  →  http://localhost:5050
python3 web/app.py

# Komut satırı
python3 demo_inference.py --image "veri setleri/celler_150200/CIS02001.JPG" --save cikti/gradcam.png   # test setinden bir görüntü

# Testler
python3 -m pytest tests -q
```

### Docker

```bash
docker build -t xai-gyn .
docker run --rm -p 8000:5000 xai-gyn            # → http://localhost:8000
# ya da: docker compose up --build
```

- **Port:** Konteyner içinde uygulama 5000 portunda çalışır. Bilgisayarda 8000 portuna bağlanır, çünkü macOS'ta 5000 portunu AirPlay Alıcısı kullanır.
- **İmaj:** Yalnızca CPU sürümü PyTorch içerir ve root olmayan bir kullanıcıyla çalışır. `/health` uç noktası Docker sağlık kontrolü için kullanılır.
- **Sürümler:** PyTorch 2.8.0 ve OpenCV 4.x'e sabitlendi, çünkü modeller bu sürümlerle eğitildi. OpenCV 5'te görüntü yeniden boyutlandırma biraz farklı sonuç verdiği için olasılıklar 0,1'e kadar kayıyordu. `tests/test_tekrarlanabilirlik.py` bunu denetler.
- **Ölçümler:** Apple Silicon'daki konteyner, test setindeki tahminleri birebir aynı üretir; x86_64 işlemcilerde kayan nokta farkından olasılıklar en fazla ~0,003 oynar. İki model yüklüyken yaklaşık 1 GB bellek kullanır.
- **Süre:** CPU'da bir analiz Grad-CAM ile 2–5 saniye, LIME ile ~8 saniye, SHAP ile ~16 saniye sürer.

### Modelleri yeniden eğitmek

```bash
python3 prepare_dataset.py                          # data/splits.csv (zaten repoda)
python3 -m src.train --model all                    # 5 katlı CV + test (EfficientNet-B0, ResNet50)
python3 -m src.segmentation                         # U-Net (otomatik maskelerle)
python3 -m src.xai.karsilastirma --model efficientnet  # XAI karşılaştırması + karşı-olgusal test analizi
python3 -m src.rapor                                # sonuclar/OZET.md
```

Hepsi birden: `python3 run_train.py`. Apple M3'te toplam yaklaşık 3-4 saat sürer.

## REST API

| Uç nokta | Yöntem | Açıklama |
|---|---|---|
| `/` | GET | Web arayüzü |
| `/health` | GET | Sunucu, model ve U-Net durumu |
| `/model_info` | GET | Çapraz doğrulama ve test metrikleri |
| `/predict` | POST | `image` (dosya), `xai_method` (`gradcam` \| `lime` \| `shap`), `model_type` (`efficientnet` \| `resnet50`) |
| `/generate_pdf` | POST | `/predict` yanıtını (JSON) PDF rapora çevirir |

## Proje yapısı

```text
XAI-GYN/
├── src/
│   ├── dataset.py          # Etiketleme, lam-gruplu bölme, PyTorch Dataset
│   ├── preprocess.py       # CLAHE + veri artırma (Albumentations)
│   ├── model.py            # EfficientNet-B0 / ResNet50 sınıflandırıcı, checkpoint
│   ├── train.py            # 5 katlı çapraz doğrulama + son model + test
│   ├── evaluate.py         # Metrikler, bootstrap güven aralığı, grafikler
│   ├── segmentation.py     # Otomatik maske, U-Net eğitimi, N/C oranı
│   ├── rapor.py            # Sonuç özeti, model karşılaştırması, boyut analizi
│   ├── models/unet.py      # U-Net mimarisi
│   └── xai/
│       ├── gradcam.py      # Grad-CAM (elle yazıldı)
│       ├── lime_explain.py # LIME (SLIC süperpikselleri)
│       ├── shap_explain.py # SHAP GradientExplainer
│       ├── counterfactual.py  # Karşı-olgusal analiz
│       └── karsilastirma.py   # XAI yöntemlerinin sayısal karşılaştırması
├── web/                    # Flask API, arayüz, PDF üretici
├── tests/                  # pytest birim ve uçtan uca testler
├── models/checkpoints/     # efficientnet_best.pth, resnet50_best.pth, unet_best.pth
├── sonuclar/               # Metrikler (JSON/CSV), grafikler, eğitim kayıtları, OZET.md
├── data/splits.csv         # Sabit eğitim/test bölmesi
├── veri setleri/           # Görüntüler
├── Dockerfile, docker-compose.yml
├── RAPOR.md                # Dönem projesi raporu
└── MODEL_CARD.md           # Model kartı (kullanım amacı, sınırlılıklar)
```

## Sınırlılıklar

- **Tek veri kaynağı:** Model başka bir laboratuvarın, boyamanın ya da mikroskobun görüntülerinde denenmedi.
- **Kırpma boyutu kısayolu:** Veri setinde anormal hücreler daha küçük karelere kırpılmış, bu yüzden görüntü boyutu tek başına da ipucu veriyor. Etkisi [`sonuclar/OZET.md`](sonuclar/OZET.md) dosyasında ayrıca ölçüldü.
- **Segmentasyon maskeleri uzman çizimi değil:** Maskeler klasik görüntü işlemeyle otomatik üretildi. Dice skorları bu maskelere göredir.
- **Isı haritaları nedensellik kanıtı değildir:** Modelin nereye baktığını gösterir, neden öyle karar verdiğini kanıtlamaz.

## Lisans

MIT. Araştırma ve eğitim amaçlıdır.
