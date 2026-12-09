/**
 * XAI-GYN | web/static/js/main.js
 * Arayüz: görüntü yükleme, örnek görüntüler, analiz isteği, görüntüleyici,
 * sonuç özeti, son analizler ve PDF indirme.
 */

'use strict';

const $ = id => document.getElementById(id);

// ─── DOM referansları ───────────────────────────
const uploadZone = $('uploadZone');
const fileInput = $('fileInput');
const browseBtn = $('browseBtn');
const uploadAnimation = $('uploadAnimation');
const previewContainer = $('previewContainer');
const previewImg = $('previewImg');
const previewInfo = $('previewInfo');
const resetBtn = $('resetBtn');
const analyzeBtn = $('analyzeBtn');
const analyzeBtnText = $('analyzeBtnText');
const loadingContainer = $('loadingContainer');
const loadingStep = $('loadingStep');
const resultsSection = $('resultsSection');
const errorContainer = $('errorContainer');
const errorMsg = $('errorMsg');
const errorRetryBtn = $('errorRetryBtn');
const newAnalysisBtn = $('newAnalysisBtn');
const downloadBtn = $('downloadBtn');
const downloadBtnText = $('downloadBtnText');
const summaryEmpty = $('summaryEmpty');
const riskCard = $('riskCard');
const samplesBox = $('samples');
const historyPanel = $('historyPanel');
const historyList = $('historyList');

// Sonuç öğeleri
const gaugeClass = $('gaugeClass');      // sonuç kelimesi (Malign / Benign)
const truthBadge = $('truthBadge');
const malignBar = $('malignBar');
const malignVal = $('malignVal');
const explanationText = $('explanationText');
const processingTime = $('processingTime');
const modelBadge = $('modelBadge');
const originalImg = $('originalImg');
const heatmapImg = $('heatmapImg');
const segmentationImg = $('segmentationImg');
const overlayImg = $('overlayImg');

// Görüntüleyici
const viewerStage = $('viewerStage');
const viewerBase = $('viewerBase');
const viewerOverlay = $('viewerOverlay');
const viewerEmpty = $('viewerEmpty');
const viewerBusy = $('viewerBusy');
const viewerControls = $('viewerControls');
const viewerCaption = $('viewerCaption');
const viewerInfo = $('viewerInfo');
const opacityRow = $('opacityRow');
const opacityRange = $('opacityRange');
const opacityVal = $('opacityVal');
const overlayLegend = $('overlayLegend');
const segStats = $('segStats');
const viewTabs = [...document.querySelectorAll('.view-tab')];

// ─── Biçim yardımcıları ─────────────────────────
const MODEL_NAMES = { efficientnet: 'EfficientNet-B0', resnet50: 'ResNet50' };
const narrow = () => window.matchMedia('(max-width: 899px)').matches;
const scrollBehavior = () =>
  (window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth');
const cap = s => s.charAt(0).toLocaleUpperCase('tr-TR') + s.slice(1);
const pct01 = x => `%${Math.round(x * 100)}`;          // 0..1 → "%41"
const b64png = s => `data:image/png;base64,${s}`;
function fmtProb(p) {                                   // 0..100 → "%99.6"; "%100.0" ya da "%0.0" yazmaz
  if (p > 99.9) return '> %99.9';
  if (p < 0.1) return '< %0.1';
  return `%${p.toFixed(1)}`;
}
function replay(el, cls) {                              // CSS animasyonunu yeniden başlat
  el.classList.remove(cls);
  void el.offsetWidth;
  el.classList.add(cls);
}

// ─── Örnek görüntüler (ayrı test setinden) ──────
// Hepsi test setinde. CYL02001'de EfficientNet-B0 yanılıyor (benign hücreye malign diyor).
const ORNEKLER = [
  { dosya: 'SUPER02001', ad: 'Yüzeyel skuamöz', gercek: 'Benign' },
  { dosya: 'INTER16001', ad: 'Ara skuamöz', gercek: 'Benign' },
  { dosya: 'CYL02001', ad: 'Silindirik', gercek: 'Benign' },
  { dosya: 'CIS02001', ad: 'Karsinoma in situ', gercek: 'Malign' },
  { dosya: 'SVAR03001', ad: 'Ağır displazi', gercek: 'Malign' },
  { dosya: 'DM_LET04001', ad: 'Hafif displazi', gercek: 'Malign' },
];

// ─── Durum ──────────────────────────────────────
let selectedFile = null;
let lastResult = null;
let currentSample = null;            // örnekten geldiyse { dosya, ad, gercek }
let selectedXai = 'gradcam';         // varsayılan
let selectedModel = 'efficientnet';  // varsayılan
let busy = false;
let viewData = null;                 // görüntüleyicideki sonucun resimleri
let currentView = 'isi';
const gecmis = [];                   // son analizler (sadece bellekte)
let gecmisSayac = 0;

// ─── Seçenek grupları (XAI + model) ─────────────
function bindOptionGroup(groupId, onChange) {
  const group = $(groupId);
  if (!group) return;
  group.querySelectorAll('.opt-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      group.querySelectorAll('.opt-btn').forEach(b => {
        b.classList.remove('active');
        b.setAttribute('aria-pressed', 'false');
      });
      btn.classList.add('active');
      btn.setAttribute('aria-pressed', 'true');
      onChange(btn.dataset.value);
    });
  });
}

bindOptionGroup('xaiGroup', (val) => { selectedXai = val; });
bindOptionGroup('modelTypeGroup', (val) => { selectedModel = val; });

// ─── Örnek kartları ─────────────────────────────
function renderSamples() {
  samplesBox.replaceChildren();
  for (const s of ORNEKLER) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'sample';
    b.dataset.dosya = s.dosya;
    b.title = `${s.dosya}: ${s.ad}. Gerçek etiket ${s.gercek}. Tıklayınca analiz edilir.`;
    const img = document.createElement('img');
    img.src = `/static/ornekler/${s.dosya}.jpg`;
    img.alt = '';
    img.loading = 'lazy';
    const name = document.createElement('span');
    name.className = 'sample-name';
    name.textContent = s.ad;
    const truth = document.createElement('span');
    truth.className = 'sample-truth ' + (s.gercek === 'Malign' ? 'truth-malign' : 'truth-benign');
    truth.textContent = s.gercek;
    b.append(img, name, truth);
    b.addEventListener('click', () => loadSample(s));
    samplesBox.appendChild(b);
  }
}

function markActiveSample(dosya) {
  samplesBox.querySelectorAll('.sample').forEach(b => b.classList.toggle('is-active', b.dataset.dosya === dosya));
}

async function loadSample(s) {
  if (busy) return;
  try {
    const res = await fetch(`/static/ornekler/${s.dosya}.jpg`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    handleFile(new File([blob], `${s.dosya}.jpg`, { type: 'image/jpeg' }), { sample: s, autoRun: true });
  } catch (err) {
    showError(`Örnek görüntü yüklenemedi (${err.message}).`);
  }
}

// ─── Sürükle-bırak ──────────────────────────────
['dragover', 'dragenter'].forEach(evt => {
  uploadZone.addEventListener(evt, e => {
    e.preventDefault();
    uploadZone.classList.add('drag-over');
  });
});

['dragleave', 'drop'].forEach(evt => {
  uploadZone.addEventListener(evt, e => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
  });
});

uploadZone.addEventListener('drop', e => {
  const files = e.dataTransfer?.files;
  if (files?.length) handleFile(files[0]);
});

// ─── Tıklayarak yükleme ─────────────────────────
uploadZone.addEventListener('click', () => {
  if (!previewContainer.style.display || previewContainer.style.display === 'none') {
    fileInput.click();
  }
});

uploadZone.addEventListener('keydown', e => {
  if (e.target !== uploadZone) return;   // içteki düğmelerin Enter'ını yutma
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    fileInput.click();
  }
});

browseBtn.addEventListener('click', e => {
  e.stopPropagation();
  fileInput.click();
});

fileInput.addEventListener('change', e => {
  if (e.target.files?.length) handleFile(e.target.files[0]);
});

// ─── Seçilen dosya ──────────────────────────────
function handleFile(file, opts = {}) {
  const ALLOWED_TYPES = ['image/jpeg', 'image/png', 'image/bmp', 'image/tiff', 'image/tif'];
  const MAX_SIZE = 32 * 1024 * 1024;

  if (!ALLOWED_TYPES.includes(file.type) && !file.name.match(/\.(tiff|tif)$/i)) {
    showError('Desteklenmeyen görüntü biçimi. Lütfen JPG, PNG, BMP veya TIFF kullanın.');
    return;
  }

  if (file.size > MAX_SIZE) {
    showError('Görüntü dosyası 32 MB sınırını aşıyor.');
    return;
  }

  selectedFile = file;
  currentSample = opts.sample || null;
  markActiveSample(currentSample?.dosya);
  hideResults();
  hideError();

  const reader = new FileReader();
  reader.onload = (e) => {
    const dataUrl = e.target.result;
    previewImg.src = dataUrl;

    const size = file.size < 1024 * 1024
      ? `${Math.max(1, Math.round(file.size / 1024))} KB`
      : `${(file.size / 1048576).toFixed(1)} MB`;
    previewInfo.textContent = `${file.name} · ${size}`;
    const tempImg = new Image();
    tempImg.onload = () => {
      const dims = `${tempImg.naturalWidth}×${tempImg.naturalHeight} px`;
      previewInfo.textContent += ` · ${dims}`;
      viewerInfo.textContent = `${file.name} · ${dims}`;
    };
    tempImg.src = dataUrl;

    uploadAnimation.style.display = 'none';
    previewContainer.style.display = 'block';
    analyzeBtn.disabled = false;
    showViewerPreview(dataUrl);
    if (opts.autoRun) runAnalysis();
  };
  reader.readAsDataURL(file);
}

// ─── Sıfırlama ──────────────────────────────────
resetBtn.addEventListener('click', resetUpload);
newAnalysisBtn.addEventListener('click', resetUpload);

function resetUpload() {
  selectedFile = null;
  currentSample = null;
  markActiveSample(null);
  fileInput.value = '';
  previewImg.removeAttribute('src');
  previewInfo.textContent = '';
  previewContainer.style.display = 'none';
  uploadAnimation.style.display = 'block';
  hideResults();
  hideError();
  clearViewer();
  analyzeBtn.disabled = true;
  renderHistory(null);
  window.scrollTo({ top: 0, behavior: scrollBehavior() });
}

// ─── Görüntüleyici ──────────────────────────────
function clearViewer() {
  viewData = null;
  viewerBase.hidden = true;
  viewerOverlay.hidden = true;
  viewerBase.removeAttribute('src');
  viewerEmpty.hidden = false;
  viewerControls.hidden = true;
  viewerInfo.textContent = '';
}

function showViewerPreview(src) {
  viewData = null;
  viewerEmpty.hidden = true;
  viewerBase.src = src;
  viewerBase.alt = 'Seçilen hücre görüntüsü';
  viewerBase.hidden = false;
  viewerOverlay.hidden = true;
  viewerControls.hidden = true;
}

function legendScale(kind, high) {
  return `<span class="scale"><span class="scale-bar scale-${kind}"></span>` +
    `<span class="scale-ends"><span>düşük</span><span>${high}</span></span></span>`;
}

function setView(view) {
  if (!viewData) return;
  const d = viewData;
  if (view === 'unet' && !d.seg) view = 'isi';
  currentView = view;
  viewTabs.forEach(t => {
    const on = t.dataset.view === view;
    t.classList.toggle('active', on);
    t.setAttribute('aria-selected', String(on));
  });

  viewerOverlay.hidden = true;
  opacityRow.hidden = true;
  segStats.textContent = '';
  let base = d.original, alt = 'Yüklenen hücre görüntüsü', caption = '', legend = '';

  if (view === 'orijinal') {
    caption = 'Yüklenen görüntü, gösterim için büyütüldü.';
  } else if (view === 'isi') {
    viewerOverlay.src = d.heatmap;
    viewerOverlay.hidden = false;
    viewerOverlay.style.opacity = String(opacityRange.value / 100);
    opacityRow.hidden = false;
    alt = 'Hücre görüntüsü üzerinde Grad-CAM ısı haritası';
    caption = 'Grad-CAM: modelin karar verirken en çok dikkat ettiği bölgeler. Kaydırıcıyla ısı haritasını açıp kapatabilirsiniz.';
    legend = legendScale('jet', 'yüksek dikkat');
  } else if (view === 'unet') {
    base = d.seg;
    alt = 'U-Net ile çizilen hücre ve çekirdek sınırları';
    caption = 'U-Net ile çizilen sınırlar. Maskeler uzman çizimi değil, otomatik üretildi.';
    legend = '<span class="key"><span class="swatch" style="--c:#28DC5A"></span>dış çizgi: hücre</span>' +
      '<span class="key"><span class="swatch" style="--c:#FF2828"></span>iç çizgi: çekirdek</span>';
    if (d.segInfo) {
      segStats.textContent = `N/C oranı ${d.segInfo.nc_ratio.toFixed(2)} · çekirdeğin görüntüdeki payı ${pct01(d.segInfo.nucleus_fraction)}`;
    }
  } else if (view === 'bindirme') {
    base = d.overlay;
    alt = `${d.method} açıklamasının görüntü üzerine bindirilmesi`;
    if (d.method === 'LIME') {
      caption = 'LIME: görüntü küçük bölgelere ayrılıp tek tek kapatıldı; sarı çizgiyle çevrili bölgeler kararı en çok destekleyenler.';
      legend = '<span class="key"><span class="swatch" style="--c:#FFFF00"></span>sarı çizgi: kararı en çok destekleyen 8 bölge</span>';
    } else if (d.method === 'SHAP') {
      caption = 'SHAP: her pikselin karara katkısı.';
      legend = legendScale('plasma', 'yüksek katkı');
    } else {
      caption = `${d.method}: sunucunun hazırladığı bindirme.`;
      legend = legendScale('jet', 'yüksek dikkat');
    }
  }
  viewerBase.src = base;
  viewerBase.alt = alt;
  viewerBase.hidden = false;
  viewerCaption.textContent = caption;
  overlayLegend.innerHTML = legend;
}

viewTabs.forEach(t => t.addEventListener('click', () => setView(t.dataset.view)));
opacityRange.addEventListener('input', () => {
  opacityVal.textContent = `%${opacityRange.value}`;
  viewerOverlay.style.opacity = String(opacityRange.value / 100);
});

// ─── Analiz ─────────────────────────────────────
analyzeBtn.addEventListener('click', runAnalysis);

async function runAnalysis() {
  if (!selectedFile || busy) return;
  hideResults();
  hideError();
  showLoading();

  const formData = new FormData();
  formData.append('image', selectedFile);
  formData.append('xai_method', selectedXai);
  formData.append('model_type', selectedModel);

  let data;
  try {
    const response = await fetch('/predict', { method: 'POST', body: formData });
    try { data = await response.json(); }
    catch { throw new Error(`Sunucu beklenmeyen bir cevap verdi (HTTP ${response.status}).`); }
    if (!response.ok || data.error) throw new Error(data.error || `Sunucu hatası (HTTP ${response.status}).`);
  } catch (err) {
    console.error('Analiz hatası:', err);
    hideLoading();
    showError(err instanceof TypeError     // fetch ağ hatası
      ? 'Sunucuya bağlanılamadı. Flask sunucusunun (python3 web/app.py) çalıştığını kontrol edin.'
      : err.message);
    return;
  }
  hideLoading();
  const entry = addHistory(data);
  displayResults(data, entry);   // try dışında: kendi hatası "sunucu yok" diye gösterilmesin
}

// ─── Sonuçlar ───────────────────────────────────
function displayResults(data, entry) {
  lastResult = data;
  currentSample = entry?.sample ?? null;
  renderSummary(data, currentSample);
  renderExplanation(data);

  // Görüntüleyici ve küçük resimler
  viewData = {
    original: b64png(data.original_b64),
    heatmap: b64png(data.heatmap_b64),
    overlay: b64png(data.overlay_b64),
    seg: data.segmentation_b64 ? b64png(data.segmentation_b64) : null,
    segInfo: data.segmentation,
    method: data.xai_method,
  };
  originalImg.src = viewData.original;
  heatmapImg.src = viewData.heatmap;
  overlayImg.src = viewData.overlay;
  if (viewData.seg) segmentationImg.src = viewData.seg; else segmentationImg.removeAttribute('src');
  viewTabs.find(t => t.dataset.view === 'unet').disabled = !viewData.seg;
  $('overlayLabel').textContent = `Bindirme: ${data.xai_method}`;
  viewerControls.hidden = false;
  viewerEmpty.hidden = true;
  if (entry) viewerInfo.textContent = entry.name;
  setView(data.xai_method === 'Grad-CAM' || !['LIME', 'SHAP'].includes(data.xai_method) ? 'isi' : 'bindirme');

  // Karşı-olgusal
  const cf = data.counterfactual || {};
  const cfImg = $('cfImg');
  const cfStats = $('cfStats');
  const cfImgLabel = $('cfImgLabel');
  if (data.counterfactual_plot_b64) $('cfPlotImg').src = b64png(data.counterfactual_plot_b64);
  const enk = cf.en_kucuk_degisim;
  if (data.counterfactual_image_b64 && enk) {
    cfImg.src = b64png(data.counterfactual_image_b64);
    cfImgLabel.textContent = `Kararı çeviren en küçük değişiklik: ${enk.ad}, şiddet ${pct01(enk.seviye)}`;
    cfStats.textContent = `Bu görüntüde malign olasılığı ${fmtProb(enk.yeni_olasilik * 100)}`;
  } else {
    cfImg.src = b64png(data.original_b64);
    cfImgLabel.textContent = 'Hiçbir değişiklik kararı çevirmedi (gösterilen: orijinal görüntü)';
    cfStats.textContent = '';
  }
  renderCfTable(cf);

  showResults();
  replay(riskCard, 'reveal');
  replay(resultsSection, 'reveal');
  // Olasılık çubuğu görünür olduktan sonra 0'dan dolsun
  const pMal = data.probabilities.malign;
  requestAnimationFrame(() => requestAnimationFrame(() => { malignBar.style.width = `${pMal}%`; }));

  if (narrow()) $('summaryPanel').scrollIntoView({ behavior: scrollBehavior(), block: 'start' });
}

function renderSummary(data, sample) {
  const isDemo = data.model_status !== 'checkpoint';
  const isMalign = data.class_idx === 1;
  const thr = data.threshold ?? 0.5;
  const pMal = data.probabilities.malign;               // 0..100
  const pred = isMalign ? 'Malign' : 'Benign';

  modelBadge.textContent = isDemo ? 'Demo modu' : (MODEL_NAMES[data.model_type] || data.model_type);
  $('xaiMethodLabel').textContent = data.xai_method;
  processingTime.textContent = `${(data.processing_ms / 1000).toFixed(1)} sn`;
  $('demoWarning').style.display = isDemo ? 'block' : 'none';

  gaugeClass.textContent = pred;
  gaugeClass.className = 'result-class ' + (isMalign ? 'malign-class' : 'benign-class');
  malignVal.textContent = fmtProb(pMal);

  if (sample) {
    const ok = sample.gercek === pred;
    truthBadge.textContent = `Gerçek etiket ${sample.gercek} · ${ok ? 'doğru' : 'yanlış'}`;
    truthBadge.className = 'truth ' + (ok ? 'is-correct' : 'is-wrong');
    truthBadge.hidden = false;
  } else {
    truthBadge.hidden = true;
  }

  malignBar.style.transition = 'none';
  malignBar.style.width = '0%';
  void malignBar.offsetWidth;
  malignBar.style.transition = '';
  malignBar.className = 'prob-fill ' + (isMalign ? 'malign-fill' : 'benign-fill');
  $('probThreshold').style.left = `${thr * 100}%`;
  const thrLabel = $('probThresholdLabel');
  thrLabel.style.left = `${thr * 100}%`;
  thrLabel.textContent = `eşik ${pct01(thr)}`;

  $('resultHero').className = 'result-hero ' + (isMalign ? 'is-malign' : 'is-benign');
  $('summaryChip').className = 'chip ' + (isMalign ? 'chip-rose' : 'chip-green');

  $('lezyonText').textContent = isMalign
    ? 'Model bu hücreyi anormal (displazi ya da karsinom) olarak sınıflandırdı.'
    : 'Model bu hücreyi normal olarak sınıflandırdı.';
}

function addFact(dl, term, value, strong = false) {
  const row = document.createElement('div');
  if (strong) row.className = 'is-strong';
  const dt = document.createElement('dt');
  const dd = document.createElement('dd');
  dt.textContent = term;
  dd.textContent = value;
  row.append(dt, dd);
  dl.appendChild(row);
}

// Açıklama satırları: Python'daki emojili metin yerine yapısal alanlardan kurulur.
function renderExplanation(data) {
  const dl = explanationText;
  dl.replaceChildren();
  const thr = data.threshold ?? 0.5;
  addFact(dl, 'Karar kuralı', `Malign olasılığı ${pct01(thr)} veya üstüyse Malign, altındaysa Benign`);

  const sg = data.segmentation;
  if (sg) {
    addFact(dl, 'N/C oranı', `${sg.nc_ratio.toFixed(2)} (çekirdek alanı / hücre alanı, U-Net)`);
    addFact(dl, 'Isı haritası odağı',
      `${pct01(sg.gradcam_nucleus_focus)} (Grad-CAM'in en yoğun %20'lik bölgesinde çekirdeğin payı)`);
  } else {
    addFact(dl, 'Segmentasyon', 'U-Net modeli bulunamadı, çekirdek ölçülemedi');
  }

  const cf = data.counterfactual;
  if (!cf || !cf.egriler) return;
  const curves = Object.values(cf.egriler);            // egriler bir nesne, dizi değil
  const flipped = curves.filter(c => c.karar_degisim_seviyesi !== null);
  const stable = curves.filter(c => c.karar_degisim_seviyesi === null);
  const cls = cf.baslangic?.sinif ?? (data.class_idx === 1 ? 'Malign' : 'Benign');
  const other = cls === 'Malign' ? 'Benign' : 'Malign';
  const nLevels = curves[0]?.seviyeler.length ?? 11;
  const enk = cf.en_kucuk_degisim;

  if (!flipped.length) {
    addFact(dl, 'Görüntü değişikliği',
      `Hiçbiri kararı çevirmedi (${curves.length} tür × ${nLevels} kademe), karar ${cls} kaldı`);
    return;
  }
  addFact(dl, 'Kararı çeviren', `${curves.length} değişiklik türünden ${flipped.length} tanesi`);
  if (enk) {
    addFact(dl, 'En küçük değişiklik',
      `${cap(enk.ad)}, şiddet ${pct01(enk.seviye)}: karar ${cls} → ${other}, malign olasılığı ` +
      `${fmtProb(cf.baslangic.malign_olasiligi * 100)} → ${fmtProb(enk.yeni_olasilik * 100)}`);
  }
  if (stable.length) addFact(dl, 'Kararı çevirmeyen', stable.map(c => c.ad).join(', '));
  if (enk && enk.seviye <= 0.2) {                       // counterfactual.py 171-173 ile aynı kural
    addFact(dl, 'Dikkat', 'Küçük bir görüntü değişikliği (şiddet %20 veya altı) kararı çeviriyor. ' +
      'Bu görüntüde model kararsız, uzman incelemesi özellikle önemli.', true);
  }
}

function renderCfTable(cf) {
  const tbody = $('cfTableBody');
  tbody.replaceChildren();
  const curves = Object.values(cf.egriler || {})
    .sort((a, b) => (a.karar_degisim_seviyesi ?? 2) - (b.karar_degisim_seviyesi ?? 2));
  for (const c of curves) {
    const lv = c.karar_degisim_seviyesi;
    const i = lv === null ? -1 : c.seviyeler.findIndex(s => Math.abs(s - lv) < 1e-9);
    const last = c.malign_olasiligi[c.malign_olasiligi.length - 1];
    const tr = document.createElement('tr');
    [cap(c.ad),
     lv === null ? 'değişmedi' : pct01(lv),
     i >= 0 ? fmtProb(c.malign_olasiligi[i] * 100) : '—',
     fmtProb(last * 100)].forEach(t => {
      const td = document.createElement('td');
      td.textContent = t;
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  }
}

// ─── Son analizler (sadece bellekte, sayfa yenilenince silinir) ──
function addHistory(data) {
  const entry = {
    id: ++gecmisSayac,
    name: currentSample ? `${currentSample.dosya} · ${currentSample.ad}` : (selectedFile?.name || 'Görüntü'),
    thumb: previewImg.src,
    sample: currentSample,
    data,
  };
  gecmis.unshift(entry);
  if (gecmis.length > 8) gecmis.pop();
  renderHistory(entry.id);
  return entry;
}

function renderHistory(activeId) {
  historyPanel.style.display = gecmis.length ? '' : 'none';
  historyList.replaceChildren();
  for (const e of gecmis) {
    const isMalign = e.data.class_idx === 1;
    const li = document.createElement('li');
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'history-item' + (e.id === activeId ? ' is-active' : '');
    const img = document.createElement('img');
    img.src = e.thumb;
    img.alt = '';
    const mid = document.createElement('span');
    mid.className = 'history-name';
    mid.textContent = e.name;
    const sub = document.createElement('span');
    sub.className = 'history-sub';
    sub.textContent = `${MODEL_NAMES[e.data.model_type] || e.data.model_type} · ${e.data.xai_method}`;
    mid.appendChild(sub);
    const res = document.createElement('span');
    res.className = 'history-res ' + (isMalign ? 'truth-malign' : 'truth-benign');
    res.textContent = isMalign ? 'Malign' : 'Benign';
    b.append(img, mid, res);
    b.addEventListener('click', () => {
      if (busy) return;
      hideError();
      markActiveSample(e.sample?.dosya);
      displayResults(e.data, e);
      renderHistory(e.id);
    });
    li.appendChild(b);
    historyList.appendChild(li);
  }
}

// ─── PDF indirme ────────────────────────────────
downloadBtn.addEventListener('click', downloadResults);

async function downloadResults() {
  if (!lastResult) return;

  downloadBtn.disabled = true;
  downloadBtnText.textContent = 'PDF hazırlanıyor…';

  try {
    const response = await fetch('/generate_pdf', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(lastResult)
    });

    const data = await response.json();
    if (!response.ok || data.error) {
      throw new Error(data.error || 'PDF oluşturulamadı.');
    }

    const downloadLink = document.createElement('a');
    downloadLink.href = `data:application/pdf;base64,${data.pdf_b64}`;
    downloadLink.download = `xai_gyn_rapor_${Date.now()}.pdf`;
    downloadLink.click();

  } catch (err) {
    console.error('PDF indirme hatası:', err);
    showError('PDF raporu oluşturulamadı: ' + (err.message || 'bilinmeyen hata'));
  } finally {
    downloadBtnText.textContent = 'PDF raporu indir';
    downloadBtn.disabled = false;
  }
}

// ─── Görünürlük yardımcıları ────────────────────
let loadingTimer = null;
const isShown = el => el.style.display !== 'none';
function syncSummaryEmpty() {
  summaryEmpty.style.display = [loadingContainer, riskCard, errorContainer].some(isShown) ? 'none' : '';
}
function setSamplesDisabled(on) {
  samplesBox.querySelectorAll('.sample').forEach(b => { b.disabled = on; });
}
function showLoading() {
  busy = true;
  const t0 = Date.now();
  loadingStep.textContent = '0 sn';
  clearInterval(loadingTimer);
  loadingTimer = setInterval(() => {
    loadingStep.textContent = `${Math.floor((Date.now() - t0) / 1000)} sn`;
  }, 1000);
  loadingContainer.style.display = 'block';
  viewerStage.classList.add('is-busy');
  viewerBusy.hidden = false;
  analyzeBtn.disabled = true;
  analyzeBtnText.textContent = 'Analiz ediliyor…';
  setSamplesDisabled(true);
  syncSummaryEmpty();
  if (narrow()) $('imageComparison').scrollIntoView({ behavior: scrollBehavior(), block: 'start' });
}
function hideLoading() {
  busy = false;
  clearInterval(loadingTimer);
  loadingContainer.style.display = 'none';
  viewerStage.classList.remove('is-busy');
  viewerBusy.hidden = true;
  analyzeBtn.disabled = !selectedFile;
  analyzeBtnText.textContent = 'Analiz et';
  setSamplesDisabled(false);
  syncSummaryEmpty();
}
function showResults() {
  riskCard.style.display = 'block';
  resultsSection.style.display = 'block';
  syncSummaryEmpty();
}
function hideResults() {
  riskCard.style.display = 'none';
  resultsSection.style.display = 'none';
  syncSummaryEmpty();
}
function showError(message) {
  errorMsg.textContent = message;
  errorContainer.style.display = 'block';
  syncSummaryEmpty();
  errorContainer.scrollIntoView({ behavior: scrollBehavior(), block: 'nearest' });
}
function hideError() {
  errorContainer.style.display = 'none';
  syncSummaryEmpty();
}

// ─── Hata sonrası yeniden deneme ────────────────
errorRetryBtn.addEventListener('click', () => {
  if (selectedFile) {
    hideError();
    runAnalysis();
  } else {
    hideError();
    resetUpload();
  }
});

// ─── Açılış ─────────────────────────────────────
renderSamples();

window.addEventListener('load', async () => {
  const statusBox = $('navStatus');
  const statusEl = $('navStatusText');
  try {
    const res = await fetch('/health');
    if (res.ok) {
      const data = await res.json();
      const ok = data.model_status === 'checkpoint';
      statusEl.textContent = ok ? 'Sunucu bağlı · model dosyaları hazır' : 'Demo modu: eğitilmiş model yok';
      statusBox.classList.toggle('is-ok', ok);
      statusBox.classList.toggle('is-warn', !ok);
    }
    loadModelInfo();
  } catch {
    statusEl.textContent = 'Sunucuya bağlanılamadı';
    statusBox.classList.add('is-warn');
  }
});

// ─── Model başarımı tablosu (/model_info) ───────
async function loadModelInfo() {
  try {
    const res = await fetch('/model_info');
    if (!res.ok) return;
    const info = await res.json();
    const pct = v => (v === null || v === undefined) ? '–' : `%${(v * 100).toFixed(1)}`;
    const num = v => (v === null || v === undefined) ? '–' : v.toFixed(3);
    const sd = v => `<span class="sd">± ${v}</span>`;
    const rows = [];
    for (const key of ['efficientnet', 'resnet50']) {
      const m = info[key];
      if (!m || (!m.cv_mean && !m.test)) continue;
      if (m.cv_mean) {
        rows.push(`<tr><td>${MODEL_NAMES[key]}</td><td>5 katlı çapraz doğrulama</td>` +
          `<td>${pct(m.cv_mean.accuracy)} ${sd((m.cv_std.accuracy * 100).toFixed(1))}</td>` +
          `<td>${num(m.cv_mean.auc_roc)} ${sd(m.cv_std.auc_roc.toFixed(3))}</td>` +
          `<td>${num(m.cv_mean.f1_malign)}</td>` +
          `<td>${pct(m.cv_mean.sensitivity)}</td><td>${pct(m.cv_mean.specificity)}</td></tr>`);
      }
      if (m.test) {
        rows.push(`<tr><td>${MODEL_NAMES[key]}</td><td>Ayrı test seti (n=${m.n_test})</td>` +
          `<td>${pct(m.test.accuracy)}</td><td>${num(m.test.auc_roc)}</td><td>${num(m.test.f1_malign)}</td>` +
          `<td>${pct(m.test.sensitivity)}</td><td>${pct(m.test.specificity)}</td></tr>`);
      }
    }
    if (!rows.length) return;
    let html = '<div class="table-wrap"><table class="perf-table"><thead><tr>' +
      '<th scope="col">Model</th><th scope="col">Değerlendirme</th><th scope="col">Doğruluk</th>' +
      '<th scope="col">AUC-ROC</th><th scope="col">F1 (malign)</th><th scope="col">Duyarlılık</th>' +
      '<th scope="col">Özgüllük</th></tr></thead><tbody>' + rows.join('') + '</tbody></table></div>';
    html += '<p class="perf-note">Çapraz doğrulama satırlarında değer: ortalama ± standart sapma.</p>';
    if (info.unet && info.unet.test_dice) {
      html += `<p class="perf-note">U-Net (otomatik maskelere göre) test Dice: çekirdek ` +
        `${info.unet.test_dice.cekirdek.toFixed(3)}, hücre ${info.unet.test_dice.hucre.toFixed(3)}.</p>`;
    }
    html += '<p class="perf-note">Duyarlılık: malign hücrelerin yakalanma oranı. Özgüllük: benign hücrelerin doğru tanınma oranı.</p>';
    $('perfTable').innerHTML = html;
    const t = info.efficientnet?.test;
    if (t) {
      $('kpiAcc').textContent = pct(t.accuracy);
      $('kpiAuc').textContent = num(t.auc_roc);
      $('kpiSens').textContent = pct(t.sensitivity);
      $('kpiSpec').textContent = pct(t.specificity);
      $('kpiNote').textContent = `EfficientNet-B0 · ayrı test seti (n=${info.efficientnet.n_test}), modelin eğitimde hiç görmediği görüntüler`;
      $('kpiStrip').hidden = false;
    }
    $('perfCard').style.display = 'block';
  } catch (e) {
    console.warn('model_info alınamadı', e);
  }
}
