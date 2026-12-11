/**
 * WayLens AI — Core Application Logic
 * Real-Time Scene Understanding for Assistive Intelligence
 *
 * Features:
 *  - Live camera via getUserMedia()
 *  - Real-time object detection via TensorFlow.js + COCO-SSD
 *  - Position classification (LEFT / CENTER / RIGHT)
 *  - Obstacle analysis with cooldown-gated TTS alerts
 *  - Scene description from actual detections
 *  - Text-to-speech via Web Speech API (SpeechSynthesis)
 *  - OCR via Tesseract.js
 *  - Bounding box overlay on canvas
 *
 * Privacy: No frames are stored. Camera activates only on START, stops on STOP.
 */

'use strict';

// ═══════════════════════════════════════════════════════════════════════════
// DOM REFERENCES
// ═══════════════════════════════════════════════════════════════════════════
const video            = document.getElementById('video');
const overlay          = document.getElementById('overlay');
const ctx              = overlay.getContext('2d');
const cameraPlaceholder= document.getElementById('camera-placeholder');
const fpsCounter       = document.getElementById('fps-counter');

const btnStart         = document.getElementById('btn-start');
const btnStop          = document.getElementById('btn-stop');
const btnDescribe      = document.getElementById('btn-describe');
const btnOcr           = document.getElementById('btn-ocr');
const btnSpeak         = document.getElementById('btn-speak');

const detectionsList   = document.getElementById('detections-list');
const obstacleMessage  = document.getElementById('obstacle-message');
const sceneText        = document.getElementById('scene-text');
const ocrText          = document.getElementById('ocr-text');
const ocrProgress      = document.getElementById('ocr-progress');
const lastResultText   = document.getElementById('last-result-text');

// Status pills
const dotCamera  = document.getElementById('dot-camera');
const labelCamera= document.getElementById('label-camera');
const dotAi      = document.getElementById('dot-ai');
const labelAi    = document.getElementById('label-ai');
const dotSpeech  = document.getElementById('dot-speech');
const labelSpeech= document.getElementById('label-speech');

// ═══════════════════════════════════════════════════════════════════════════
// APPLICATION STATE
// ═══════════════════════════════════════════════════════════════════════════
const state = {
  cameraActive:      false,
  modelReady:        false,
  detectionRunning:  false,
  stream:            null,       // MediaStream
  model:             null,       // COCO-SSD model instance
  animFrameId:       null,       // requestAnimationFrame handle
  lastDetections:    [],         // Most recent Detection[] results
  lastSpokenText:    '',
  lastObstacleSpokenAt: 0,       // Timestamp — cooldown gate for obstacle TTS
  lastDetectionSpokenAt: 0,      // Timestamp — cooldown gate for detection TTS
  fpsFrameCount:     0,
  fpsLastTime:       performance.now(),
  ocrWorker:         null,       // Tesseract worker (lazy-loaded)
  ocrRunning:        false,
};

// ── Configuration ──────────────────────────────────────────────────────────
const CONFIG = {
  MIN_CONFIDENCE:          0.45,   // Minimum detection confidence to display
  OBSTACLE_CONFIDENCE:     0.55,   // Minimum confidence to flag as obstacle
  OBSTACLE_COOLDOWN_MS:    3000,   // Min ms between obstacle TTS announcements
  DETECTION_COOLDOWN_MS:   5000,   // Min ms between auto detection TTS
  OBSTACLE_AREA_THRESHOLD: 0.06,   // Min fraction of frame area to flag
  CENTER_ZONE:             0.38,   // Middle X fraction defines CENTER
  BOX_COLORS: {
    center: '#00E5A0',
    left:   '#80C8FF',
    right:  '#FFB478',
    obstacle:'#FFD180',
  },
};

// ── Hazard classes (higher priority as obstacles) ──────────────────────────
const HAZARD_CLASSES = new Set([
  'person','car','truck','bus','motorcycle','bicycle','traffic light',
  'fire hydrant','stop sign','dog','cat','horse','cow','chair','couch',
  'dining table','toilet','door','stairs','bench','suitcase',
]);

// ═══════════════════════════════════════════════════════════════════════════
// INITIALIZATION
// ═══════════════════════════════════════════════════════════════════════════
async function init() {
  setStatusAi('warn', 'Loading…');
  initSpeechSynthesis();
  btnStart.addEventListener('click', startWayLens);
  btnStop.addEventListener('click', stopWayLens);
  btnDescribe.addEventListener('click', describeScene);
  btnOcr.addEventListener('click', runOCR);
  btnSpeak.addEventListener('click', speakLastResult);
  await loadModel();
}

// ─── Load COCO-SSD ────────────────────────────────────────────────────────
async function loadModel() {
  try {
    setStatusAi('warn', 'Loading…');
    // Warm up TF.js backend first
    await tf.ready();
    state.model = await cocoSsd.load({ base: 'lite_mobilenet_v2' });
    state.modelReady = true;
    setStatusAi('on', 'Ready');
    console.log('[WayLens] COCO-SSD model loaded.');
  } catch (err) {
    console.error('[WayLens] Model load failed:', err);
    setStatusAi('err', 'Error');
    showStatus('AI model failed to load. Check your internet connection.');
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// CAMERA MANAGEMENT
// ═══════════════════════════════════════════════════════════════════════════
async function startWayLens() {
  if (state.cameraActive) return;
  btnStart.disabled = true;

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: 'environment',  // Prefer rear camera on mobile
        width:  { ideal: 640 },
        height: { ideal: 480 },
      },
      audio: false,
    });

    state.stream = stream;
    video.srcObject = stream;

    await new Promise(resolve => {
      video.onloadedmetadata = () => { video.play(); resolve(); };
    });

    // Match canvas to actual video dimensions
    const vw = video.videoWidth  || 640;
    const vh = video.videoHeight || 480;
    overlay.width  = vw;
    overlay.height = vh;

    state.cameraActive = true;
    cameraPlaceholder.classList.add('hidden');
    setStatusCamera('on', 'ON');

    btnStop.disabled     = false;
    btnDescribe.disabled = false;
    btnOcr.disabled      = false;
    btnSpeak.disabled    = false;

    if (!state.modelReady) {
      showStatus('Camera active. Waiting for AI model…');
    } else {
      startDetectionLoop();
    }

    speak('WayLens AI started. Camera is active.');
  } catch (err) {
    console.error('[WayLens] Camera error:', err);
    btnStart.disabled = false;
    const msg = err.name === 'NotAllowedError'
      ? 'Camera permission denied. Please allow camera access and try again.'
      : `Camera error: ${err.message}`;
    showStatus(msg);
    setStatusCamera('err', 'Error');
  }
}

function stopWayLens() {
  // Stop detection loop
  if (state.animFrameId) {
    cancelAnimationFrame(state.animFrameId);
    state.animFrameId = null;
  }
  state.detectionRunning = false;

  // Release camera hardware
  if (state.stream) {
    state.stream.getTracks().forEach(t => t.stop());
    state.stream = null;
  }
  video.srcObject = null;
  state.cameraActive = false;

  // Clear canvas
  ctx.clearRect(0, 0, overlay.width, overlay.height);

  cameraPlaceholder.classList.remove('hidden');
  setStatusCamera('', 'OFF');
  setStatusAi(state.modelReady ? 'on' : 'err', state.modelReady ? 'Ready' : 'Error');

  btnStart.disabled   = false;
  btnStop.disabled    = true;
  btnDescribe.disabled= true;
  btnOcr.disabled     = true;
  btnSpeak.disabled   = true;

  state.lastDetections = [];
  renderDetections([]);
  obstacleMessage.innerHTML = '<p class="empty-state">No obstacles detected.</p>';
  fpsCounter.textContent = '-- FPS';

  speak('WayLens AI stopped.');
}

// ═══════════════════════════════════════════════════════════════════════════
// DETECTION LOOP
// ═══════════════════════════════════════════════════════════════════════════
function startDetectionLoop() {
  if (state.detectionRunning) return;
  state.detectionRunning = true;
  setStatusAi('on', 'Running');
  detectFrame();
}

async function detectFrame() {
  if (!state.cameraActive || !state.detectionRunning) return;

  // Skip if video not ready
  if (video.readyState < 2) {
    state.animFrameId = requestAnimationFrame(detectFrame);
    return;
  }

  try {
    const rawPredictions = await state.model.detect(video);
    const predictions = rawPredictions.filter(p => p.score >= CONFIG.MIN_CONFIDENCE);

    // Enrich with position + obstacle flag
    const vw = overlay.width;
    const vh = overlay.height;
    const enriched = predictions.map(p => enrich(p, vw, vh));

    state.lastDetections = enriched;

    drawBoxes(enriched, vw, vh);
    renderDetections(enriched);
    analyzeObstacles(enriched);
    updateFPS();

    // Auto-speak detections every DETECTION_COOLDOWN_MS
    const now = Date.now();
    if (enriched.length > 0 &&
        now - state.lastDetectionSpokenAt > CONFIG.DETECTION_COOLDOWN_MS) {
      const top = enriched.slice(0, 2);
      const msg = top.map(d => d.label + ' ' + positionPhrase(d.position)).join(', and ');
      speakQueued(msg);
      state.lastDetectionSpokenAt = now;
    }
  } catch (err) {
    console.error('[WayLens] Detection error:', err);
  }

  state.animFrameId = requestAnimationFrame(detectFrame);
}

// ─── Enrich a raw COCO-SSD prediction ─────────────────────────────────────
function enrich(pred, vw, vh) {
  const [x, y, w, h] = pred.bbox;
  const cx = x + w / 2;
  const area = (w * h) / (vw * vh);
  const position = classifyPosition(cx, vw);
  const isObstacle =
    pred.score >= CONFIG.OBSTACLE_CONFIDENCE &&
    (area >= CONFIG.OBSTACLE_AREA_THRESHOLD || HAZARD_CLASSES.has(pred.class)) &&
    position === 'CENTER';

  return {
    class:    pred.class,
    label:    pred.class.replace(/_/g, ' '),
    score:    pred.score,
    bbox:     pred.bbox,      // [x, y, w, h]
    position,
    area,
    isObstacle,
  };
}

// ─── Classify horizontal position ─────────────────────────────────────────
function classifyPosition(cx, frameWidth) {
  const frac = cx / frameWidth;
  // Note: video is CSS-mirrored but canvas coordinates are real,
  // so LEFT/RIGHT feel natural.
  if (frac < CONFIG.CENTER_ZONE)          return 'LEFT';
  if (frac > 1 - CONFIG.CENTER_ZONE)      return 'RIGHT';
  return 'CENTER';
}

function positionPhrase(pos) {
  if (pos === 'LEFT')   return 'on your left';
  if (pos === 'RIGHT')  return 'on your right';
  return 'directly ahead';
}

// ═══════════════════════════════════════════════════════════════════════════
// CANVAS DRAWING
// ═══════════════════════════════════════════════════════════════════════════
function drawBoxes(detections, vw, vh) {
  ctx.clearRect(0, 0, vw, vh);

  // Draw grid overlay for position zones (subtle)
  ctx.save();
  ctx.strokeStyle = 'rgba(255,255,255,0.06)';
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 6]);
  const lx = vw * CONFIG.CENTER_ZONE;
  const rx = vw * (1 - CONFIG.CENTER_ZONE);
  ctx.beginPath(); ctx.moveTo(lx, 0); ctx.lineTo(lx, vh); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(rx, 0); ctx.lineTo(rx, vh); ctx.stroke();
  ctx.setLineDash([]);
  ctx.restore();

  detections.forEach(d => {
    const [x, y, w, h] = d.bbox;
    const color = d.isObstacle
      ? CONFIG.BOX_COLORS.obstacle
      : CONFIG.BOX_COLORS[d.position.toLowerCase()];

    // Box shadow glow
    ctx.save();
    ctx.shadowColor = color;
    ctx.shadowBlur  = d.isObstacle ? 16 : 8;

    // Bounding box
    ctx.strokeStyle = color;
    ctx.lineWidth   = d.isObstacle ? 3 : 2;
    ctx.strokeRect(x, y, w, h);

    // Corner accents
    const cs = Math.min(w, h, 20);
    ctx.lineWidth = 3;
    drawCorner(ctx, x,     y,     cs,  1,  1);
    drawCorner(ctx, x+w,   y,     cs, -1,  1);
    drawCorner(ctx, x,     y+h,   cs,  1, -1);
    drawCorner(ctx, x+w,   y+h,   cs, -1, -1);

    ctx.restore();

    // Label background
    const label = `${d.label} ${Math.round(d.score * 100)}%`;
    ctx.font = 'bold 13px -apple-system, sans-serif';
    const tw = ctx.measureText(label).width;
    const lh = 20;
    const lp = 5;
    const ly = y > lh + lp ? y - lh - lp : y + h + lp;

    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.roundRect(x - 1, ly - 1, tw + lp * 2 + 2, lh + lp, 4);
    ctx.fill();

    // Label text
    ctx.fillStyle = '#001A10';
    ctx.fillText(label, x + lp, ly + lh - 4);

    // Position badge
    const posLabel = d.position;
    const pw = ctx.measureText(posLabel).width + 10;
    ctx.fillStyle = 'rgba(0,0,0,0.6)';
    ctx.beginPath();
    ctx.roundRect(x + w - pw - 2, ly - 1, pw, lh + lp, 4);
    ctx.fill();
    ctx.fillStyle = color;
    ctx.fillText(posLabel, x + w - pw + 2, ly + lh - 4);
  });
}

function drawCorner(ctx, x, y, size, dx, dy) {
  ctx.beginPath();
  ctx.moveTo(x + dx * size, y);
  ctx.lineTo(x, y);
  ctx.lineTo(x, y + dy * size);
  ctx.stroke();
}

// ═══════════════════════════════════════════════════════════════════════════
// DETECTION RESULTS PANEL
// ═══════════════════════════════════════════════════════════════════════════
function renderDetections(detections) {
  if (detections.length === 0) {
    detectionsList.innerHTML = '<p class="empty-state">No objects detected in frame.</p>';
    return;
  }

  const sorted = [...detections].sort((a, b) => b.score - a.score).slice(0, 8);
  detectionsList.innerHTML = sorted.map(d => {
    const confPct = Math.round(d.score * 100);
    const barClass = confPct >= 75 ? '' : confPct >= 50 ? 'med' : 'low';
    const posClass = `pos-${d.position.toLowerCase()}`;
    const itemClass = d.isObstacle ? 'detection-item obstacle' : 'detection-item';
    return `
      <div class="${itemClass}" role="listitem">
        <span class="det-class">${d.label}</span>
        <div class="conf-bar-wrap"><div class="conf-bar ${barClass}" style="width:${confPct}%"></div></div>
        <span class="det-conf">${confPct}%</span>
        <span class="det-pos ${posClass}">${d.position}</span>
      </div>`;
  }).join('');
}

// ═══════════════════════════════════════════════════════════════════════════
// OBSTACLE ANALYSIS
// ═══════════════════════════════════════════════════════════════════════════
function analyzeObstacles(detections) {
  const obstacles = detections.filter(d => d.isObstacle);

  if (obstacles.length === 0) {
    // Only clear panel if something was there (avoids flicker)
    if (obstacleMessage.querySelector('.obstacle-alert')) {
      obstacleMessage.innerHTML = '<p class="empty-state">No obstacles detected.</p>';
    }
    return;
  }

  // Sort by score × area — most dangerous first
  const ranked = obstacles.sort((a, b) => (b.score * b.area) - (a.score * a.area));
  const top = ranked[0];
  const msg = generateObstacleMessage(ranked);

  obstacleMessage.innerHTML = `
    <div class="obstacle-alert" role="alert">
      <span class="obstacle-icon">⚠️</span>
      <span class="obstacle-text">${msg}</span>
    </div>`;

  // TTS cooldown — don't repeat every frame
  const now = Date.now();
  if (now - state.lastObstacleSpokenAt > CONFIG.OBSTACLE_COOLDOWN_MS) {
    speakUrgent(msg);
    state.lastObstacleSpokenAt = now;
  }
}

function generateObstacleMessage(obstacles) {
  if (obstacles.length === 1) {
    const o = obstacles[0];
    return `Possible obstacle: ${o.label} directly ahead.`;
  }
  const names = obstacles.slice(0, 3).map(o => o.label).join(', ');
  return `Multiple obstacles ahead: ${names}.`;
}

// ═══════════════════════════════════════════════════════════════════════════
// SCENE DESCRIPTION
// ═══════════════════════════════════════════════════════════════════════════
function describeScene() {
  const detections = state.lastDetections;

  if (!state.cameraActive) {
    sceneText.innerHTML = '<p class="empty-state">Start WayLens first to enable scene description.</p>';
    return;
  }

  if (detections.length === 0) {
    const msg = 'I cannot see any recognizable objects in the current frame.';
    sceneText.innerHTML = `<p>${msg}</p>`;
    speak(msg);
    setLastResult(msg);
    return;
  }

  const description = buildSceneDescription(detections);
  sceneText.innerHTML = `<p class="good">${description}</p>`;
  speak(description);
  setLastResult(description);
}

function buildSceneDescription(detections) {
  // Group by position
  const groups = { LEFT: [], CENTER: [], RIGHT: [] };
  detections.forEach(d => groups[d.position].push(d.label));

  const parts = [];

  if (groups.CENTER.length > 0) {
    const items = uniqueList(groups.CENTER);
    parts.push(`${formatList(items)} directly ahead`);
  }
  if (groups.LEFT.length > 0) {
    const items = uniqueList(groups.LEFT);
    parts.push(`${formatList(items)} on your left`);
  }
  if (groups.RIGHT.length > 0) {
    const items = uniqueList(groups.RIGHT);
    parts.push(`${formatList(items)} on your right`);
  }

  if (parts.length === 0) return 'The scene appears empty.';

  const joined = parts.length === 1
    ? parts[0]
    : parts.slice(0, -1).join(', ') + ', and ' + parts[parts.length - 1];

  return `I can see ${joined}.`;
}

function uniqueList(arr) {
  return [...new Set(arr)];
}

function formatList(arr) {
  if (arr.length === 1) return 'a ' + arr[0];
  if (arr.length === 2) return 'a ' + arr[0] + ' and a ' + arr[1];
  return arr.slice(0, -1).map(i => 'a ' + i).join(', ') + ', and a ' + arr[arr.length - 1];
}

// ═══════════════════════════════════════════════════════════════════════════
// OCR — Tesseract.js
// ═══════════════════════════════════════════════════════════════════════════
async function runOCR() {
  if (!state.cameraActive) {
    ocrText.innerHTML = '<p class="empty-state">Start WayLens first to enable text reading.</p>';
    return;
  }
  if (state.ocrRunning) return;
  state.ocrRunning = true;
  btnOcr.disabled = true;

  ocrText.innerHTML = '';
  ocrProgress.classList.remove('hidden');
  ocrProgress.innerHTML = '<span class="spinner"></span> Capturing frame…';

  try {
    // Capture current frame to a canvas blob
    const capCanvas = document.createElement('canvas');
    capCanvas.width  = video.videoWidth  || 640;
    capCanvas.height = video.videoHeight || 480;
    const capCtx = capCanvas.getContext('2d');
    // Draw video WITHOUT mirror transform (we want the real pixels)
    capCtx.drawImage(video, 0, 0, capCanvas.width, capCanvas.height);

    ocrProgress.innerHTML = '<span class="spinner"></span> Initializing OCR engine…';

    // Lazy-init Tesseract worker
    if (!state.ocrWorker) {
      state.ocrWorker = await Tesseract.createWorker('eng', 1, {
        logger: m => {
          if (m.status === 'recognizing text') {
            const pct = Math.round(m.progress * 100);
            ocrProgress.innerHTML = `<span class="spinner"></span> Recognizing text… ${pct}%`;
          }
        }
      });
    }

    ocrProgress.innerHTML = '<span class="spinner"></span> Recognizing text…';

    const { data: { text, confidence } } = await state.ocrWorker.recognize(capCanvas);
    const cleaned = text.trim();

    if (cleaned.length < 2) {
      const msg = 'No readable text found in frame.';
      ocrText.innerHTML = `<p class="empty-state">${msg}</p>`;
      speak(msg);
      setLastResult(msg);
    } else {
      const conf = Math.round(confidence);
      ocrText.innerHTML = `
        <p style="color:var(--on-bg-muted);font-size:0.78rem;margin-bottom:6px;">
          Confidence: ${conf}%
        </p>
        <p style="white-space:pre-wrap">${escapeHtml(cleaned)}</p>`;
      const spoken = `I read: ${cleaned}`;
      speak(spoken);
      setLastResult(spoken);
    }
  } catch (err) {
    console.error('[WayLens] OCR error:', err);
    ocrText.innerHTML = `<p class="empty-state" style="color:var(--red)">OCR failed: ${escapeHtml(err.message)}</p>`;
  } finally {
    ocrProgress.classList.add('hidden');
    state.ocrRunning = false;
    btnOcr.disabled = false;
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// TEXT-TO-SPEECH
// ═══════════════════════════════════════════════════════════════════════════
function initSpeechSynthesis() {
  if (!('speechSynthesis' in window)) {
    setStatusSpeech('err', 'N/A');
    console.warn('[WayLens] SpeechSynthesis not supported.');
    return;
  }
  // Some browsers need voices pre-loaded
  window.speechSynthesis.getVoices();
  window.speechSynthesis.addEventListener('voiceschanged', () => {
    window.speechSynthesis.getVoices(); // trigger caching
  });
  setStatusSpeech('on', 'Ready');
}

/** Normal priority — queued */
function speak(text) {
  if (!text || !('speechSynthesis' in window)) return;
  setLastResult(text);
  const utt = new SpeechSynthesisUtterance(text);
  utt.rate  = 1.1;
  utt.pitch = 1.0;
  utt.lang  = 'en-US';
  utt.addEventListener('start', () => setStatusSpeech('on', 'Speaking'));
  utt.addEventListener('end',   () => setStatusSpeech('on', 'Ready'));
  window.speechSynthesis.speak(utt);
  state.lastSpokenText = text;
}

/** Urgent — cancels current and speaks immediately */
function speakUrgent(text) {
  if (!text || !('speechSynthesis' in window)) return;
  window.speechSynthesis.cancel();
  speak(text);
}

/** Queued — adds to queue without cancel */
function speakQueued(text) {
  if (!text || !('speechSynthesis' in window)) return;
  const utt = new SpeechSynthesisUtterance(text);
  utt.rate  = 1.1;
  utt.pitch = 1.0;
  utt.lang  = 'en-US';
  window.speechSynthesis.speak(utt);
  state.lastSpokenText = text;
  setLastResult(text);
}

function speakLastResult() {
  if (state.lastSpokenText) {
    speakUrgent(state.lastSpokenText);
  } else {
    speak('No result available yet.');
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// STATUS & UI HELPERS
// ═══════════════════════════════════════════════════════════════════════════
function setStatusCamera(dotClass, label) {
  dotCamera.className   = `status-dot ${dotClass}`;
  labelCamera.textContent = label;
}

function setStatusAi(dotClass, label) {
  dotAi.className   = `status-dot ${dotClass}`;
  labelAi.textContent = label;
}

function setStatusSpeech(dotClass, label) {
  dotSpeech.className   = `status-dot ${dotClass}`;
  labelSpeech.textContent = label;
}

function setLastResult(text) {
  state.lastSpokenText = text;
  lastResultText.textContent = text;
}

function showStatus(msg) {
  console.info('[WayLens]', msg);
}

function updateFPS() {
  state.fpsFrameCount++;
  const now = performance.now();
  const elapsed = now - state.fpsLastTime;
  if (elapsed >= 1000) {
    const fps = Math.round((state.fpsFrameCount * 1000) / elapsed);
    fpsCounter.textContent = `${fps} FPS`;
    state.fpsFrameCount = 0;
    state.fpsLastTime   = now;
  }
}

function escapeHtml(str) {
  return str
    .replace(/&/g,'&amp;')
    .replace(/</g,'&lt;')
    .replace(/>/g,'&gt;')
    .replace(/"/g,'&quot;');
}

// ── Canvas roundRect polyfill for older browsers ───────────────────────────
if (!CanvasRenderingContext2D.prototype.roundRect) {
  CanvasRenderingContext2D.prototype.roundRect = function(x, y, w, h, r) {
    r = Math.min(r, w / 2, h / 2);
    this.beginPath();
    this.moveTo(x + r, y);
    this.lineTo(x + w - r, y);
    this.quadraticCurveTo(x + w, y, x + w, y + r);
    this.lineTo(x + w, y + h - r);
    this.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    this.lineTo(x + r, y + h);
    this.quadraticCurveTo(x, y + h, x, y + h - r);
    this.lineTo(x, y + r);
    this.quadraticCurveTo(x, y, x + r, y);
    this.closePath();
    return this;
  };
}

// ── Watch for model ready + camera already active ─────────────────────────
const modelWatcher = setInterval(() => {
  if (state.modelReady && state.cameraActive && !state.detectionRunning) {
    startDetectionLoop();
    clearInterval(modelWatcher);
  }
}, 500);

// ═══════════════════════════════════════════════════════════════════════════
// START
// ═══════════════════════════════════════════════════════════════════════════
init();
