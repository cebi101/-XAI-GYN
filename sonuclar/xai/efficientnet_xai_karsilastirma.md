# XAI karşılaştırması — efficientnet (221 test görüntüsü)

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
