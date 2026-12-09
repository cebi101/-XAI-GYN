# XAI-GYN — web uygulaması (CPU)
# Derleme : docker build -t xai-gyn .
# Çalıştır: docker run --rm -p 5000:5000 xai-gyn      →  http://localhost:5000
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    XAI_GYN_DEVICE=cpu \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

# OpenCV'nin ihtiyaç duyduğu sistem kütüphaneleri
# (eski libgl1-mesa-glx paketi Debian 12+'da yok; yerine libgl1)
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Önce yalnızca CPU sürümü PyTorch (CUDA'lı sürümden çok daha küçük), sonra diğer paketler.
# Sürümler modellerin eğitildiği ortamla aynı tutuldu (torch 2.8.0, OpenCV 4.x): tahminler birebir tekrarlanabilsin.
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.8.0" "torchvision==0.23.0" \
 && pip install -r requirements.txt

COPY . .

# Root olmayan kullanıcı
RUN useradd --create-home --uid 1000 app && chown -R app:app /app
USER app

EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=4).status == 200 else 1)"

# Tek işçi + iş parçacıkları: model belleği bir kez yüklenir; LIME/SHAP CPU'da uzun sürebildiği için timeout yüksek
CMD ["gunicorn", "--workers", "1", "--threads", "4", "--timeout", "300", "-b", "0.0.0.0:5000", "--chdir", "web", "app:app"]
