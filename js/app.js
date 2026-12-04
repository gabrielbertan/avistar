/* Avistar — classificador de aves brasileiras rodando no navegador (TensorFlow.js) */
'use strict';

const BASE = 'modelo_site/';
const MODEL_URL = BASE + 'modelo/model.json';
const SPECIES_URL = BASE + 'especies.json';
const INFO_URL = BASE + 'info.json';
// Cache local do modelo (IndexedDB): a 2ª visita carrega sem baixar os ~27 MB de novo.
// Troque a versão quando publicar um modelo novo.
const CACHE_KEY = 'indexeddb://avistar-modelo-v1';
const SIZE = 224;
const TOP_K = 5;

// BioCLIP (ONNX, roda com onnxruntime-web). Carregado só quando o usuário escolhe esse modelo.
const BIOCLIP_URL = BASE + 'bioclip/bioclip_birds.int8.onnx';
const BIOCLIP_CACHE = 'avistar-bioclip-v1';          // Cache API; troque a versão ao publicar outro .onnx
const BIO_SIZE = 224;                                // o export_onnx.py imprime o tamanho real
const BIO_MEAN = [0.48145466, 0.4578275, 0.40821073];
const BIO_STD = [0.26862954, 0.26130258, 0.27577711];
const ORT_VERSION = '1.20.1';
const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

const $ = (id) => document.getElementById(id);
const el = {
  status: $('model-status'), statusText: $('status-text'), progress: $('progress-bar'),
  inputView: $('input-view'), cameraView: $('camera-view'), resultView: $('result-view'),
  dropzone: $('dropzone'), fileInput: $('file-input'),
  btnFile: $('btn-file'), btnCamera: $('btn-camera'),
  video: $('video'), btnCapture: $('btn-capture'), btnCamClose: $('btn-cam-close'), btnCamSwitch: $('btn-cam-switch'),
  preview: $('preview'), scan: $('scan'), content: $('result-content'),
  verdict: $('verdict'), topName: $('top-name'), topMeter: $('top-meter'), topPct: $('top-pct'),
  reference: $('reference'), refImg: $('ref-img'), refText: $('ref-text'), refLink: $('ref-link'),
  wikiaves: $('wikiaves-link'), alternatives: $('alternatives'), timing: $('timing'),
  btnAgain: $('btn-again'), error: $('error'),
  speciesList: $('species-list'), speciesSearch: $('species-search'),
  speciesCount: $('species-count'), speciesEmpty: $('species-empty'),
  work: $('work-canvas'), modelSelect: $('model-select'),
};

let model = null;            // ResNet50V2 (TF.js)
let bioSession = null;       // BioCLIP (onnxruntime-web)
let bioLoading = null;
let currentModel = 'resnet'; // 'resnet' | 'bioclip'
let species = [];
let pendingImage = null;   // foto enviada antes do modelo terminar de carregar
let stream = null;
let facingMode = 'environment';

/* ---------------- Utilidades ---------------- */

const normalize = (s) => s.normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase().trim();
const pct = (p) => (p * 100 >= 10 ? (p * 100).toFixed(0) : (p * 100).toFixed(1)) + '%';
const wikiavesUrl = (name) => 'https://www.wikiaves.com.br/wiki/' + encodeURIComponent(normalize(name).replace(/\s+/g, '-'));

function showError(msg) {
  el.error.textContent = msg;
  el.error.hidden = !msg;
}

function setStatus(text, state) {
  el.statusText.textContent = text;
  el.status.classList.toggle('ready', state === 'ready');
  el.status.classList.toggle('failed', state === 'failed');
}

function showView(name) {
  el.inputView.hidden = name !== 'input';
  el.cameraView.hidden = name !== 'camera';
  el.resultView.hidden = name !== 'result';
}

/* ---------------- Carregamento ---------------- */

async function loadMetadata() {
  const [sp, info] = await Promise.all([
    fetch(SPECIES_URL).then((r) => r.json()),
    fetch(INFO_URL).then((r) => r.json()).catch(() => null),
  ]);
  species = sp;
  $('hero-count').textContent = species.length;
  el.speciesCount.textContent = species.length;
  if (info) {
    if (info.modelo) $('about-model').textContent = info.modelo;
    if (info.acuracia_teste) $('about-acc').textContent = Math.round(info.acuracia_teste * 100) + '%';
  }
  renderSpecies('');
}

async function loadModel() {
  await tf.ready();
  // 1) tenta o cache local
  try {
    model = await tf.loadGraphModel(CACHE_KEY);
  } catch (_) {
    model = null;
  }
  // 2) senão, baixa do servidor e salva no cache
  if (!model) {
    model = await tf.loadGraphModel(MODEL_URL, {
      onProgress: (f) => {
        el.progress.style.width = (f * 100).toFixed(0) + '%';
        setStatus(`Baixando o modelo… ${(f * 100).toFixed(0)}%`);
      },
    });
    model.save(CACHE_KEY).catch((e) => console.warn('Não foi possível salvar o modelo no cache:', e));
  }
  el.progress.style.width = '100%';
  setStatus('Aquecendo a rede neural…');
  // Aquecimento: a 1ª inferência compila os shaders do WebGL e é bem mais lenta
  tf.tidy(() => model.predict(tf.zeros([1, SIZE, SIZE, 3])));
  await tf.nextFrame();
  if (currentModel === 'resnet') setStatus(readyText('resnet'), 'ready');
}

const readyText = (name) => name === 'bioclip'
  ? `Pronto · ${species.length || ''} espécies · BioCLIP · rodando no seu dispositivo (wasm)`
  : `Pronto · ${species.length || ''} espécies · rodando no seu dispositivo (${tf.getBackend()})`;
const isReady = () => (currentModel === 'bioclip' ? !!bioSession : !!model);

/* ---------------- BioCLIP (ONNX) ---------------- */

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = src; s.onload = resolve; s.onerror = () => reject(new Error('Falha ao carregar ' + src));
    document.head.appendChild(s);
  });
}

// Baixa o .onnx com barra de progresso e guarda no Cache API (2ª visita não baixa de novo)
async function fetchOnnx(url) {
  let cache = null;
  try { cache = await caches.open(BIOCLIP_CACHE); } catch (_) { /* sem HTTPS/Cache API */ }
  const hit = cache && await cache.match(url);
  if (hit) return hit.arrayBuffer();

  const res = await fetch(url);
  if (!res.ok) throw new Error('HTTP ' + res.status + ' ao baixar ' + url);
  const total = +res.headers.get('content-length') || 0;
  const reader = res.body.getReader();
  const chunks = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    if (total) {
      const f = got / total;
      el.progress.style.width = (f * 100).toFixed(0) + '%';
      setStatus(`Baixando o BioCLIP… ${(f * 100).toFixed(0)}%`);
    }
  }
  const buf = await new Blob(chunks).arrayBuffer();
  if (cache) cache.put(url, new Response(buf.slice(0))).catch(() => {});
  return buf;
}

function loadBioclip() {
  if (bioSession) return Promise.resolve();
  if (!bioLoading) {
    bioLoading = (async () => {
      if (typeof ort === 'undefined') await loadScript(ORT_BASE + 'ort.min.js');
      ort.env.wasm.wasmPaths = ORT_BASE;
      const buf = await fetchOnnx(BIOCLIP_URL);
      setStatus('Preparando o BioCLIP…');
      bioSession = await ort.InferenceSession.create(buf, { executionProviders: ['wasm'] });
      // Aquecimento
      await bioSession.run({ input: new ort.Tensor('float32', new Float32Array(3 * BIO_SIZE * BIO_SIZE), [1, 3, BIO_SIZE, BIO_SIZE]) });
    })().catch((e) => { bioLoading = null; throw e; });
  }
  return bioLoading;
}

async function classifyBioclip(source) {
  // Mesmo pré-processamento do treino: redimensiona a foto inteira, sem recorte; normalização do CLIP
  const c = document.createElement('canvas');
  c.width = c.height = BIO_SIZE;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(source, 0, 0, BIO_SIZE, BIO_SIZE);
  const { data } = ctx.getImageData(0, 0, BIO_SIZE, BIO_SIZE);
  const n = BIO_SIZE * BIO_SIZE;
  const x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    for (let ch = 0; ch < 3; ch++) x[ch * n + i] = (data[i * 4 + ch] / 255 - BIO_MEAN[ch]) / BIO_STD[ch];
  }

  const t0 = performance.now();
  const { logits } = await bioSession.run({ input: new ort.Tensor('float32', x, [1, 3, BIO_SIZE, BIO_SIZE]) });
  const ms = performance.now() - t0;

  const l = logits.data;                       // já vem multiplicado pelo LOGIT_SCALE (30) no export
  let max = -Infinity; for (let i = 0; i < l.length; i++) if (l[i] > max) max = l[i];
  const e = new Float32Array(l.length); let sum = 0;
  for (let i = 0; i < l.length; i++) { e[i] = Math.exp(l[i] - max); sum += e[i]; }
  const idx = Array.from(e.keys()).sort((a, b) => e[b] - e[a]).slice(0, TOP_K);
  return { top: idx.map((i) => ({ name: species[i] ?? `Classe ${i}`, p: e[i] / sum })), ms };
}

async function selectModel(name) {
  currentModel = name;
  showError('');
  try {
    if (name === 'bioclip' && !bioSession) {
      el.progress.style.width = '0';
      setStatus('Preparando o BioCLIP…');
      await loadBioclip();
    }
    if (currentModel !== name) return;          // o usuário trocou de novo enquanto carregava
    if (isReady()) { el.progress.style.width = '100%'; setStatus(readyText(name), 'ready'); flushPending(); }
  } catch (e) {
    console.error(e);
    setStatus('Erro ao carregar o BioCLIP.', 'failed');
  }
}

function flushPending() {
  if (!pendingImage || !isReady()) return;
  const src = pendingImage;
  pendingImage = null;
  handleImage(src);
}

/* ---------------- Classificação ---------------- */

async function classify(source) {
  if (currentModel === 'bioclip') return classifyBioclip(source);
  // Redimensiona a foto inteira para 224x224, sem recorte (igual ao treino), pixels 0-255
  const ctx = el.work.getContext('2d', { willReadFrequently: true });
  ctx.clearRect(0, 0, SIZE, SIZE);
  ctx.drawImage(source, 0, 0, SIZE, SIZE);

  const t0 = performance.now();
  const probs = tf.tidy(() => {
    const x = tf.browser.fromPixels(el.work).toFloat().expandDims(0);
    return model.predict(x);
  });
  const data = await probs.data();
  probs.dispose();
  const ms = performance.now() - t0;

  const idx = Array.from(data.keys()).sort((a, b) => data[b] - data[a]).slice(0, TOP_K);
  return { top: idx.map((i) => ({ name: species[i] ?? `Classe ${i}`, p: data[i] })), ms };
}

async function handleImage(src) {
  showError('');
  showView('result');
  el.content.hidden = true;
  el.scan.hidden = false;
  el.preview.src = src;

  try {
    await el.preview.decode();
  } catch (_) {
    showView('input');
    showError('Não consegui abrir essa imagem. Tente um arquivo JPG ou PNG.');
    return;
  }

  if (!isReady()) {
    pendingImage = src;
    el.scan.querySelector('span').textContent = 'Carregando o modelo…';
    return;
  }
  el.scan.querySelector('span').textContent = 'Analisando…';
  await tf.nextFrame(); // deixa a animação aparecer antes da inferência

  try {
    const { top, ms } = await classify(el.preview);
    renderResult(top, ms);
  } catch (e) {
    console.error(e);
    showError('Algo deu errado ao analisar a foto: ' + e.message);
  } finally {
    el.scan.hidden = true;
  }
}

/* ---------------- Resultado ---------------- */

function renderResult(top, ms) {
  const best = top[0];
  let level, text;
  if (best.p >= 0.6) { level = 'high'; text = 'Alta confiança'; }
  else if (best.p >= 0.3) { level = 'mid'; text = 'Provavelmente'; }
  else { level = 'low'; text = 'Não tenho certeza, confira as alternativas'; }

  el.verdict.className = 'verdict ' + level;
  el.verdict.textContent = text;
  el.topName.textContent = best.name;
  el.topPct.textContent = pct(best.p);
  el.topMeter.style.width = '0';
  el.wikiaves.href = wikiavesUrl(best.name);

  el.alternatives.innerHTML = '';
  top.slice(1).forEach((s) => {
    const li = document.createElement('li');
    li.innerHTML = `<a target="_blank" rel="noopener"></a><div class="meter"><div class="meter-fill"></div></div><span class="pct"></span>`;
    const a = li.querySelector('a');
    a.textContent = s.name;
    a.href = wikiavesUrl(s.name);
    a.title = 'Ver ' + s.name + ' no WikiAves';
    li.querySelector('.pct').textContent = pct(s.p);
    li.dataset.w = Math.max(s.p * 100, 1.5);
    el.alternatives.appendChild(li);
  });

  el.timing.textContent = `Analisado em ${Math.round(ms)} ms no seu dispositivo. A foto não foi enviada para nenhum servidor.`;
  el.content.hidden = false;

  requestAnimationFrame(() => {
    el.topMeter.style.width = Math.max(best.p * 100, 1.5) + '%';
    el.alternatives.querySelectorAll('li').forEach((li) => {
      li.querySelector('.meter-fill').style.width = li.dataset.w + '%';
    });
  });

  loadReference(best.name);
}

// Foto e resumo de referência da Wikipédia em português (só exibe se o artigo bater com o nome da espécie)
const refCache = new Map();
async function loadReference(name) {
  el.reference.hidden = true;
  const token = (loadReference.token = Symbol());
  let ref = refCache.get(name);
  if (ref === undefined) {
    ref = null;
    const wiki = (params) => fetch('https://pt.wikipedia.org/w/api.php?' + new URLSearchParams({
      action: 'query', format: 'json', origin: '*', redirects: '1',
      prop: 'pageimages|extracts|info', inprop: 'url',
      piprop: 'thumbnail', pithumbsize: '300', exintro: '1', explaintext: '1', exsentences: '2',
      ...params,
    })).then((r) => r.json()).then((res) => Object.values(res?.query?.pages ?? {}));
    const isBird = (p) => p.thumbnail && /\b(ave|aves|pássaro|espécie)\b/i.test(p.extract || '');
    try {
      // 1) artigo com o nome exato (segue redirecionamentos, ex.: Tucanucu → Tucano-toco)
      ref = (await wiki({ titles: name })).find(isBird) ?? null;
      // 2) busca, aceitando só artigo cujo título é o nome da espécie (ignorando acentos)
      if (!ref) {
        const target = normalize(name);
        const pages = await wiki({ generator: 'search', gsrsearch: name + ' ave', gsrlimit: '5', gsrnamespace: '0' });
        ref = pages.find((p) => normalize(p.title) === target && p.thumbnail) ?? null;
      }
    } catch (_) { ref = null; }
    refCache.set(name, ref);
  }
  if (!ref || token !== loadReference.token) return;
  el.refImg.src = ref.thumbnail.source;
  el.refImg.alt = 'Foto de referência: ' + ref.title;
  el.refText.textContent = ref.extract || '';
  el.refLink.href = ref.fullurl;
  el.reference.hidden = false;
}

/* ---------------- Entradas: arquivo, arrastar, colar ---------------- */

function readFile(file) {
  if (!file) return;
  if (!file.type.startsWith('image/')) {
    showError('Esse arquivo não é uma imagem.');
    return;
  }
  if (el.preview.src.startsWith('blob:')) URL.revokeObjectURL(el.preview.src);
  handleImage(URL.createObjectURL(file));
}

el.btnFile.addEventListener('click', (e) => { e.stopPropagation(); el.fileInput.click(); });
el.dropzone.addEventListener('click', () => el.fileInput.click());
el.dropzone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); el.fileInput.click(); }
});
el.fileInput.addEventListener('change', () => { readFile(el.fileInput.files[0]); el.fileInput.value = ''; });

['dragenter', 'dragover'].forEach((ev) => el.dropzone.addEventListener(ev, (e) => {
  e.preventDefault(); el.dropzone.classList.add('dragover');
}));
['dragleave', 'drop'].forEach((ev) => el.dropzone.addEventListener(ev, (e) => {
  e.preventDefault(); el.dropzone.classList.remove('dragover');
}));
el.dropzone.addEventListener('drop', (e) => readFile(e.dataTransfer.files[0]));

document.addEventListener('paste', (e) => {
  const item = [...(e.clipboardData?.items ?? [])].find((i) => i.type.startsWith('image/'));
  if (item) { readFile(item.getAsFile()); document.getElementById('identificar').scrollIntoView(); }
});

el.btnAgain.addEventListener('click', () => {
  showError('');
  showView('input');
  el.dropzone.focus();
});

/* ---------------- Câmera ---------------- */

async function startCamera() {
  showError('');
  if (!navigator.mediaDevices?.getUserMedia) {
    // Sem suporte (ou página sem HTTPS): no celular, o seletor de arquivo já oferece a câmera
    el.fileInput.setAttribute('capture', 'environment');
    el.fileInput.click();
    el.fileInput.removeAttribute('capture');
    return;
  }
  try {
    stopCamera();
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: 1280 }, height: { ideal: 960 } }, audio: false,
    });
    el.video.srcObject = stream;
    await el.video.play();
    showView('camera');
  } catch (e) {
    console.error(e);
    showView('input');
    showError('Não foi possível acessar a câmera. Verifique a permissão do navegador.');
  }
}

function stopCamera() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  el.video.srcObject = null;
}

el.btnCamera.addEventListener('click', (e) => { e.stopPropagation(); startCamera(); });
el.btnCamClose.addEventListener('click', () => { stopCamera(); showView('input'); });
el.btnCamSwitch.addEventListener('click', () => {
  facingMode = facingMode === 'environment' ? 'user' : 'environment';
  startCamera();
});
el.btnCapture.addEventListener('click', () => {
  const c = document.createElement('canvas');
  c.width = el.video.videoWidth;
  c.height = el.video.videoHeight;
  c.getContext('2d').drawImage(el.video, 0, 0);
  stopCamera();
  c.toBlob((blob) => readFile(new File([blob], 'camera.jpg', { type: 'image/jpeg' })), 'image/jpeg', 0.92);
});

/* ---------------- Catálogo de espécies ---------------- */

function renderSpecies(query) {
  const q = normalize(query).replace(/\s+/g, '-');
  const list = q ? species.filter((s) => normalize(s).includes(q)) : species;
  const frag = document.createDocumentFragment();
  list.forEach((s) => {
    const li = document.createElement('li');
    const a = document.createElement('a');
    a.textContent = s;
    a.href = wikiavesUrl(s);
    a.target = '_blank';
    a.rel = 'noopener';
    li.appendChild(a);
    frag.appendChild(li);
  });
  el.speciesList.replaceChildren(frag);
  el.speciesEmpty.hidden = list.length > 0;
  el.speciesCount.textContent = q ? `${list.length} de ${species.length}` : species.length;
}

let searchTimer;
el.speciesSearch.addEventListener('input', () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => renderSpecies(el.speciesSearch.value), 120);
});

el.modelSelect.addEventListener('change', () => selectModel(el.modelSelect.value));

/* ---------------- Início ---------------- */

(async function init() {
  if (typeof tf === 'undefined') {
    setStatus('Não foi possível carregar o TensorFlow.js. Verifique sua conexão.', 'failed');
    return;
  }
  try {
    await loadMetadata();
    await loadModel();
    flushPending();
  } catch (e) {
    console.error(e);
    const hint = location.protocol === 'file:' ? ' Abra o site por um servidor (veja o README).' : '';
    setStatus('Erro ao carregar o modelo.' + hint, 'failed');
  }
})();
