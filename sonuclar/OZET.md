# XAI-GYN — Sonuç Özeti

_Bu dosya `python -m src.rapor` ile otomatik üretilir._

## Veri

- Toplam 1061 hücre görüntüsü, 13 hücre sınıfı: 256 benign (normal), 805 malign (displazi + karsinom).
- Test seti: 221 görüntü (benign 52, malign 169); kalan 840 görüntü 5 kata bölündü. Aynı lamın hücreleri aynı tarafta.

## 5 katlı çapraz doğrulama (ortalama ± std)

| Model | Doğruluk | Dengeli doğruluk | AUC-ROC | F1 (malign) | Duyarlılık | Özgüllük | En iyi epoch'lar |
|---|---|---|---|---|---|---|---|
| EfficientNet-B0 | 0.974 ± 0.016 | 0.978 ± 0.014 | 0.998 ± 0.003 | 0.982 ± 0.011 | 0.970 ± 0.019 | 0.986 ± 0.013 | [19, 1, 4, 29, 4] |
| ResNet50 | 0.984 ± 0.009 | 0.973 ± 0.024 | 0.999 ± 0.001 | 0.989 ± 0.006 | 0.992 ± 0.011 | 0.953 ± 0.053 | [8, 8, 16, 24, 13] |

## Ayrı test seti (eşik 0.5)

| Model | Doğruluk | Dengeli doğruluk | AUC-ROC | F1 (malign) | Duyarlılık | Özgüllük | Karmaşıklık matrisi [[TN, FP], [FN, TP]] |
|---|---|---|---|---|---|---|---|
| EfficientNet-B0 | 0.982 | 0.968 | 0.996 | 0.988 | 0.994 | 0.942 | [[49, 3], [1, 168]] |
| ResNet50 | 0.977 | 0.979 | 0.996 | 0.985 | 0.976 | 0.981 | [[51, 1], [4, 165]] |

%95 güven aralıkları (bootstrap, 1000 tekrar):

- **EfficientNet-B0**: accuracy [0.964, 0.995], auc_roc [0.991, 1.000], f1_malign [0.975, 0.997], sensitivity [0.982, 1.000], specificity [0.868, 1.000]
- **ResNet50**: accuracy [0.955, 0.995], auc_roc [0.990, 1.000], f1_malign [0.971, 0.997], sensitivity [0.952, 0.994], specificity [0.934, 1.000]

Youden eşiği (yalnızca çapraz doğrulama tahminlerinden seçildi) ile test:

- **EfficientNet-B0** (eşik 0.371): doğruluk 0.982, duyarlılık 0.994, özgüllük 0.942
- **ResNet50** (eşik 0.738): doğruluk 0.973, duyarlılık 0.970, özgüllük 0.981

### Hücre alt sınıfına göre test doğruluğu

| Alt sınıf | Açıklama | Etiket | n | EfficientNet-B0 | ResNet50 |
|---|---|---|---|---|---|
| AIS | Adenokarsinoma in situ | malign | 27 | 27/27 | 26/27 |
| CIS | Karsinoma in situ (skuamöz) | malign | 49 | 49/49 | 49/49 |
| CYL | Silindirik (kolumnar) hücre | benign | 11 | 8/11 | 10/11 |
| DM_LET | Hafif displazi (metaplastik) | malign | 12 | 11/12 | 11/12 |
| DM_MOD | Orta displazi (metaplastik) | malign | 10 | 10/10 | 10/10 |
| DM_SVAER | Ağır displazi (metaplastik) | malign | 10 | 10/10 | 10/10 |
| INTER | Ara (intermediate) skuamöz hücre | benign | 9 | 9/9 | 9/9 |
| LET | Hafif displazi | malign | 20 | 20/20 | 19/20 |
| META_ | Metaplastik hücre | benign | 12 | 12/12 | 12/12 |
| MOD | Orta displazi | malign | 18 | 18/18 | 17/18 |
| PARA | Parabazal hücre | benign | 10 | 10/10 | 10/10 |
| SUPER | Yüzeyel skuamöz hücre | benign | 10 | 10/10 | 10/10 |
| SVAR | Ağır displazi | malign | 23 | 23/23 | 23/23 |

## EfficientNet-B0 ve ResNet50 farkı anlamlı mı? (test seti)

- Yalnız EfficientNet'in doğru bildiği görüntü: 4, yalnız ResNet50'nin: 3 → McNemar p = 1.000
- AUC farkı (EfficientNet − ResNet50): +0.0001, %95 GA [-0.0041, +0.0042]
- p ≥ 0.05 ve güven aralığı 0'ı içeriyorsa fark bu test setiyle istatistiksel olarak ayırt edilemez.

## Kırpma boyutu kısayolu analizi

Veri setinde anormal hücreler daha küçük karelere kırpılmış: ortanca kenar uzunluğu (√alan) benign 192 px, malign 108 px (en küçük CIS 76 px, en büyük INTER 355 px). Bu yüzden yalnızca görüntü boyutuna bakan bir kural da benign/malign ayırabilir.

- Tüm test setinde yalnızca boyut AUC: 0.828
- Tüm test setinde EfficientNet-B0 AUC: 0.996
- Tüm test setinde ResNet50 AUC: 0.996
- Benign ve malign görüntülerin benzer boyutlu olduğu alt küme (14503–42647 piksel alan; n=79, benign 21, malign 58): yalnızca boyut AUC 0.560
  - EfficientNet-B0: AUC 0.987, doğruluk 0.962
  - ResNet50: AUC 0.989, doğruluk 0.949

## U-Net segmentasyonu

- Test Dice (otomatik maskelere göre): çekirdek 0.885, hücre 0.941
- U-Net'ten ölçülen N/C oranı ile benign/malign ayırma: AUC 0.895 (ortanca N/C: benign 0.11, malign 0.39)
- Not: Uzman çizimi maske yok; maskeler klasik görüntü işlemeyle otomatik üretildi.

## XAI karşılaştırması — efficientnet (221 test görüntüsü)

| Yöntem | Silme AUC ↓ | Ekleme AUC ↑ | Çekirdek odağı | Kaldıraç (ortanca) | Süre (s/görüntü) |
|---|---|---|---|---|---|
| Grad-CAM | 0.628 | 0.871 | %61.0 | 4.24 | 0.31 |
| LIME | 0.624 | 0.896 | %38.9 | 2.46 | 13.72 |
| SHAP | 0.676 | 0.843 | %50.0 | 3.24 | 5.48 |
| Rastgele | 0.807 | 0.795 | %17.5 | 0.91 | 0.00 |

| Yöntem çifti | Spearman (ort.) | En yoğun %20 IoU (ort.) |
|---|---|---|
| Grad-CAM – LIME | 0.418 | 0.325 |
| Grad-CAM – SHAP | 0.516 | 0.361 |
| LIME – SHAP | 0.247 | 0.237 |

## Karşı-olgusal analiz (test seti)

| Değişiklik | Kararı değişen görüntü | Küçük değişiklikle (≤%20) | Ortanca değişim şiddeti |
|---|---|---|---|
| bulanıklık artışı | %24.9 | %5.0 | %40 |
| parlaklık artışı | %37.1 | %1.4 | %90 |
| parlaklık azalışı | %26.7 | %0.9 | %80 |
| kontrast azalışı | %78.3 | %1.4 | %90 |
| kontrast artışı | %5.0 | %0.0 | %60 |

Ortalama dayanıklılık (karar değişmeyen değişiklik türü oranı): %65.6


