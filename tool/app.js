const audioInput = document.getElementById('audioInput');
const htmlInput = document.getElementById('htmlInput');
const emotionInput = document.getElementById('emotionInput');
const audioPlayer = document.getElementById('audioPlayer');
const rewindBtn = document.getElementById('rewindBtn');
const rewind1Btn = document.getElementById('rewind1Btn');
const rewind15Btn = document.getElementById('rewind15Btn');
const forward1Btn = document.getElementById('forward1Btn');
const forwardBtn = document.getElementById('forwardBtn');
const forward15Btn = document.getElementById('forward15Btn');
const transcriptList = document.getElementById('transcriptList');
const exportBtn = document.getElementById('exportBtn');
const insertSpeakerBtn = document.getElementById('insertSpeakerBtn');
const clearBtn = document.getElementById('clearBtn');
const statusText = document.getElementById('statusText');
const bundleCount = document.getElementById('bundleCount');
const durationText = document.getElementById('durationText');
const currentTimeDisplay = document.getElementById('currentTimeDisplay');
const SEEK_STEP_SECONDS = 5;

// Emotion-Ground-Truth annotation (coarse Ekman + neutral/uncertain; coarse valence/arousal).
const EMOTION_OPTIONS = ['', 'neutral', 'joy', 'sadness', 'anger', 'fear', 'disgust', 'surprise', 'uncertain'];
const VALENCE_OPTIONS = ['', 'neg', 'neu', 'pos'];
const AROUSAL_OPTIONS = ['', 'low', 'mid', 'high'];

const state = {
  audioUrl: null,
  htmlFileName: null,
  bundles: [],
  activeIndex: -1,
  pinpointMode: null, // kept for backward-compat but not required now
};

// ── Autosave ─────────────────────────────────────────────────────────────────
const AUTOSAVE_KEY = 'transkript_autosave_v1';
let _autosaveTimer = null;

function autosave() {
  if (!state.bundles.length) return;
  try {
    localStorage.setItem(AUTOSAVE_KEY, JSON.stringify({
      htmlFileName: state.htmlFileName,
      savedAt: new Date().toISOString(),
      bundles: state.bundles,
    }));
    const el = document.getElementById('autosaveStatus');
    if (el) {
      const t = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
      el.textContent = `✓ ${t}`;
      el.style.color = '#16a34a';
    }
  } catch (_) {}
}

function scheduleAutosave() {
  clearTimeout(_autosaveTimer);
  _autosaveTimer = setTimeout(autosave, 800);
}

function clearAutosave() {
  localStorage.removeItem(AUTOSAVE_KEY);
  const el = document.getElementById('autosaveStatus');
  if (el) { el.textContent = '—'; el.style.color = ''; }
}

function checkAndOfferRestore() {
  try {
    const raw = localStorage.getItem(AUTOSAVE_KEY);
    if (!raw) return;
    const saved = JSON.parse(raw);
    if (!saved?.bundles?.length) return;
    const when = new Date(saved.savedAt).toLocaleString();
    const banner = document.getElementById('restoreBanner');
    if (!banner) return;
    document.getElementById('restoreInfo').textContent =
      `Found changes that were not exported — ${when}, ${saved.bundles.length} blocks${saved.htmlFileName ? ` · "${saved.htmlFileName}"` : ''}.`;
    banner.style.display = 'flex';
    document.getElementById('restoreYes').onclick = () => {
      state.bundles = saved.bundles;
      state.htmlFileName = saved.htmlFileName;
      state.activeIndex = -1;
      banner.style.display = 'none';
      renderBundles();
      setStatus(`Autosave restored — ${saved.bundles.length} blocks`);
    };
    document.getElementById('restoreNo').onclick = () => {
      banner.style.display = 'none';
      clearAutosave();
    };
  } catch (_) {}
}

function sortBundlesByStartTime() {
  state.bundles.sort((left, right) => {
    const leftStart = Number.isFinite(left.startTime) ? left.startTime : 0;
    const rightStart = Number.isFinite(right.startTime) ? right.startTime : 0;
    return leftStart - rightStart;
  });
}

function syncBundleMeta(bundle) {
  bundle.metaText = buildMetaText(bundle.startTime || 0, bundle.endTime || 0, bundle.speaker || 'UNKNOWN');
}

function moveBundle(index, direction) {
  const targetIndex = index + direction;
  if (index < 0 || targetIndex < 0 || targetIndex >= state.bundles.length) {
    return;
  }

  const [bundle] = state.bundles.splice(index, 1);
  state.bundles.splice(targetIndex, 0, bundle);
  state.activeIndex = targetIndex;
  renderBundles();
  setStatus(direction < 0 ? 'Block moved up.' : 'Block moved down.');
}

function deleteBundle(index) {
  const bundle = state.bundles[index];
  if (!bundle) {
    return;
  }

  const confirmed = window.confirm(`Really delete this speaker block?\n\n${bundle.metaText}\n${bundle.text}`);
  if (!confirmed) {
    return;
  }

  state.bundles.splice(index, 1);
  state.activeIndex = Math.max(-1, Math.min(index - 1, state.bundles.length - 1));
  renderBundles();
  setStatus('Speaker block deleted.');
}

function setStatus(message) {
  statusText.textContent = message;
}

function escapeHtml(text) {
  return text
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function seekByOffset(seconds) {
  const duration = Number.isFinite(audioPlayer.duration) ? audioPlayer.duration : 0;
  const nextTime = Math.min(Math.max((audioPlayer.currentTime || 0) + seconds, 0), duration || Number.MAX_SAFE_INTEGER);
  audioPlayer.currentTime = nextTime;
}

// Wire new seek buttons
if (typeof rewind1Btn !== 'undefined' && rewind1Btn) rewind1Btn.addEventListener('click', () => seekByOffset(-1));
if (typeof rewind15Btn !== 'undefined' && rewind15Btn) rewind15Btn.addEventListener('click', () => seekByOffset(-15));
if (typeof forward1Btn !== 'undefined' && forward1Btn) forward1Btn.addEventListener('click', () => seekByOffset(1));
if (typeof forward15Btn !== 'undefined' && forward15Btn) forward15Btn.addEventListener('click', () => seekByOffset(15));

document.querySelectorAll('.speed-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    audioPlayer.playbackRate = parseFloat(btn.dataset.speed);
    document.querySelectorAll('.speed-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
  });
});

function parseStartTime(metaText) {
  const match = metaText.match(/\[(\d+(?:\.\d+)?)s/);
  return match ? Number.parseFloat(match[1]) : 0;
}


function parseTimeRange(metaText) {
  const match = metaText.match(/\[(\d+(?:\.\d+)?)s\s*[–-]\s*(\d+(?:\.\d+)?)s\]/);
  if (!match) {
    return { startTime: 0, endTime: 0 };
  }

  return {
    startTime: Number.parseFloat(match[1]),
    endTime: Number.parseFloat(match[2]),
  };
}

function validateTimeOverlap(bundleIndex, startTime, endTime) {
  const OVERLAP_THRESHOLD = 0.25; // 250ms
  const maxOverlap = OVERLAP_THRESHOLD;
  
  for (let i = 0; i < state.bundles.length; i++) {
    if (i === bundleIndex) continue;
    
    const other = state.bundles[i];
    const otherStart = Number.isFinite(other.startTime) ? other.startTime : 0;
    const otherEnd = Number.isFinite(other.endTime) ? other.endTime : otherStart;
    
    const overlapStart = Math.max(startTime, otherStart);
    const overlapEnd = Math.min(endTime, otherEnd);
    const overlapAmount = Math.max(0, overlapEnd - overlapStart);
    
    if (overlapAmount > maxOverlap) {
      return {
        valid: false,
        message: `Overlap with block ${i + 1} (${other.speaker}): ${overlapAmount.toFixed(3)}s > ${maxOverlap.toFixed(3)}s`
      };
    }
  }
  
  return { valid: true, message: '' };
}

function setPinpointTime(bundleIndex, mode) {
  if (!Number.isFinite(audioPlayer.currentTime)) {
    setStatus('Invalid audio position.');
    return;
  }
  
  const currentTime = audioPlayer.currentTime;
  const bundle = state.bundles[bundleIndex];
  
  if (!bundle) return;
  
  let startTime = bundle.startTime;
  let endTime = bundle.endTime;
  
  if (mode === 'start') {
    startTime = currentTime;
  } else if (mode === 'end') {
    endTime = currentTime;
  }
  
  // Make sure start < end
  if (startTime >= endTime) {
    setStatus(`Error: the start time (${startTime.toFixed(2)}s) must be before the end time (${endTime.toFixed(2)}s).`);
    return;
  }
  
  const validation = validateTimeOverlap(bundleIndex, startTime, endTime);
  const overlapNote = !validation.valid ? ` — ⚠ ${validation.message}` : '';

  bundle.startTime = startTime;
  bundle.endTime = endTime;
  bundle.metaText = buildMetaText(startTime, endTime, bundle.speaker);

  state.pinpointMode = null;
  renderBundles();
  setStatus(`${mode === 'start' ? 'Start time' : 'End time'} set to ${currentTime.toFixed(2)}s (Bundle ${bundleIndex + 1})${overlapNote}`);
}

function createTimestampControls(bundle, bundleIndex) {
  const container = document.createElement('div');
  container.className = 'timestamps-row';
  
  // Start-Time Gruppe
  const startGroup = document.createElement('div');
  startGroup.className = 'timestamp-group';
  
  const startLabel = document.createElement('div');
  startLabel.className = 'timestamp-label';
  startLabel.textContent = 'Start';
  
  const startInput = document.createElement('input');
  startInput.type = 'number';
  startInput.className = 'timestamp-input';
  startInput.min = '0';
  startInput.step = '0.01';
  startInput.value = (Number.isFinite(bundle.startTime) ? bundle.startTime : 0).toFixed(2);
  startInput.addEventListener('change', (e) => {
    const newStart = Number.parseFloat(e.target.value) || 0;
    if (newStart >= bundle.endTime) {
      setStatus('Error: the start time must be before the end time.');
      e.target.value = bundle.startTime.toFixed(2);
      return;
    }
    const validation = validateTimeOverlap(bundleIndex, newStart, bundle.endTime);
    if (!validation.valid) setStatus(`⚠ Overlap: ${validation.message}`);
    bundle.startTime = newStart;
    bundle.metaText = buildMetaText(bundle.startTime, bundle.endTime, bundle.speaker);
    renderBundles();
  });
  
  const startPinBtn = document.createElement('button');
  startPinBtn.type = 'button';
  startPinBtn.className = 'timestamp-button';
  startPinBtn.textContent = '🎯 Start';
  startPinBtn.title = 'Use the current audio position as start time';
  startPinBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    setPinpointTime(bundleIndex, 'start');
  });
  
  startGroup.append(startLabel, startInput, startPinBtn);
  
  // Separator
  const separator = document.createElement('div');
  separator.className = 'pinpoint-mode-indicator';
  separator.textContent = '–';
  
  // End-Time Gruppe
  const endGroup = document.createElement('div');
  endGroup.className = 'timestamp-group';
  
  const endLabel = document.createElement('div');
  endLabel.className = 'timestamp-label';
  endLabel.textContent = 'End';
  
  const endInput = document.createElement('input');
  endInput.type = 'number';
  endInput.className = 'timestamp-input';
  endInput.min = '0';
  endInput.step = '0.01';
  endInput.value = (Number.isFinite(bundle.endTime) ? bundle.endTime : 0).toFixed(2);
  endInput.addEventListener('change', (e) => {
    const newEnd = Number.parseFloat(e.target.value) || 0;
    if (newEnd <= bundle.startTime) {
      setStatus('Error: the end time must be after the start time.');
      e.target.value = bundle.endTime.toFixed(2);
      return;
    }
    const validation = validateTimeOverlap(bundleIndex, bundle.startTime, newEnd);
    if (!validation.valid) setStatus(`⚠ Overlap: ${validation.message}`);
    bundle.endTime = newEnd;
    bundle.metaText = buildMetaText(bundle.startTime, bundle.endTime, bundle.speaker);
    renderBundles();
  });
  
  const endPinBtn = document.createElement('button');
  endPinBtn.type = 'button';
  endPinBtn.className = 'timestamp-button';
  endPinBtn.textContent = '🎯 End';
  endPinBtn.title = 'Use the current audio position as end time';
  endPinBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    setPinpointTime(bundleIndex, 'end');
  });
  
  endGroup.append(endLabel, endInput, endPinBtn);
  
  container.append(startGroup, separator, endGroup);
  return container;
}

function makeEmotionSelect(options, value) {
  const sel = document.createElement('select');
  sel.className = 'emotion-select';
  options.forEach((o) => {
    const opt = document.createElement('option');
    opt.value = o;
    opt.textContent = o === '' ? '—' : o;
    if (o === (value || '')) opt.selected = true;
    sel.appendChild(opt);
  });
  return sel;
}

function createEmotionControls(bundle, bundleIndex) {
  const row = document.createElement('div');
  row.className = 'emotion-row';
  row.addEventListener('click', (e) => e.stopPropagation()); // editing here must not seek the audio

  const group = (labelText, control) => {
    const g = document.createElement('div');
    g.className = 'timestamp-group';
    const l = document.createElement('div');
    l.className = 'timestamp-label';
    l.textContent = labelText;
    g.append(l, control);
    return g;
  };

  const emoSel = makeEmotionSelect(EMOTION_OPTIONS, bundle.emotion);
  emoSel.addEventListener('change', (e) => { state.bundles[bundleIndex].emotion = e.target.value; scheduleAutosave(); });

  const valSel = makeEmotionSelect(VALENCE_OPTIONS, bundle.valence);
  valSel.addEventListener('change', (e) => { state.bundles[bundleIndex].valence = e.target.value; scheduleAutosave(); });

  const aroSel = makeEmotionSelect(AROUSAL_OPTIONS, bundle.arousal);
  aroSel.addEventListener('change', (e) => { state.bundles[bundleIndex].arousal = e.target.value; scheduleAutosave(); });

  const evInput = document.createElement('input');
  evInput.type = 'text';
  evInput.className = 'emotion-evidence';
  evInput.placeholder = '(laughs) (sighs) CAPITALS hm(affirming) pause (.)';
  evInput.value = bundle.evidence || '';
  evInput.addEventListener('input', (e) => { state.bundles[bundleIndex].evidence = e.target.value; scheduleAutosave(); });

  row.append(group('Emotion', emoSel), group('Valence', valSel), group('Arousal', aroSel), group('Evidence', evInput));

  if (bundle.emotionHint) {
    const hint = document.createElement('div');
    hint.className = 'emotion-hint';
    hint.textContent = '↳ ' + bundle.emotionHint;
    row.appendChild(hint);
  }
  return row;
}



function parseSpeakerLabel(metaText) {
  const cleaned = metaText.replace(/^\[.*?\]\s*/, '').trim();
  // Strip any trailing uncertainty markers or non-word symbols
  return cleaned.replace(/\s*[⚠△▲!\s]+$/, '').trim() || 'UNKNOWN';
}

function extractBundlesFromHtml(htmlText) {
  const parser = new DOMParser();
  const doc = parser.parseFromString(htmlText, 'text/html');
  const nodes = [...doc.querySelectorAll('.bundle')];

  return nodes.map((node, index) => {
    const metaEl = node.querySelector('.meta');
    const textEl = node.querySelector('.text');
    // Strip uncertainty marker spans before reading meta text so speaker
    // labels like "SPEAKER_00 ⚠" don't become separate speaker entries
    const metaClone = metaEl?.cloneNode(true);
    metaClone?.querySelectorAll('.uncertain-boundary').forEach(el => el.remove());
    const metaText = metaClone?.textContent?.trim() ?? '';
    const textHtml = textEl?.innerHTML?.trim() ?? '';
    const text = textEl?.textContent?.trim() ?? '';
    const { startTime, endTime } = parseTimeRange(metaText);
    const speaker = parseSpeakerLabel(metaText);
    const bundleStyle = node.getAttribute('style') || '';

    return {
      id: `bundle-${index}`,
      startTime,
      endTime,
      speaker,
      metaText,
      text,
      textHtml,
      bundleStyle,
      // Pre-filled by the ASR platform when emotion detection was selected
      // (data-* attributes on each .bundle) — proposals only, to be corrected.
      emotion: EMOTION_OPTIONS.includes(node.dataset.emotion) ? node.dataset.emotion : '',
      valence: VALENCE_OPTIONS.includes(node.dataset.valence) ? node.dataset.valence : '',
      arousal: AROUSAL_OPTIONS.includes(node.dataset.arousal) ? node.dataset.arousal : '',
      evidence: '',
      emotionHint: node.dataset.emotionHint || '',
    };
  }).sort((left, right) => left.startTime - right.startTime);
}

// Parse the GT / exported transcript .txt format: "[<start>s - <end>s] SPEAKER: text"
function extractBundlesFromTxt(txtText) {
  const lineRe = /^\[(\d+(?:\.\d+)?)s\s*[–-]\s*(\d+(?:\.\d+)?)s\]\s*([^:]+):\s*(.*)$/;
  const bundles = [];
  txtText.split(/\r?\n/).forEach((raw, index) => {
    const m = raw.trim().match(lineRe);
    if (!m) return;
    const startTime = Number.parseFloat(m[1]);
    const endTime = Number.parseFloat(m[2]);
    const speaker = m[3].trim() || 'UNKNOWN';
    const text = m[4].trim();
    bundles.push({
      id: `bundle-${index}`,
      startTime,
      endTime,
      speaker,
      metaText: buildMetaText(startTime, endTime, speaker),
      text,
      textHtml: escapeHtml(text),
      bundleStyle: '',
      emotion: '',
      valence: '',
      arousal: '',
      evidence: '',
      emotionHint: '',
    });
  });
  return bundles.sort((left, right) => left.startTime - right.startTime);
}

function buildMetaText(startTime, endTime, speaker) {
  return `[${startTime.toFixed(2)}s – ${endTime.toFixed(2)}s] ${speaker}`;
}

function createNewBundleAfter(index) {
  const previousBundle = index >= 0 ? state.bundles[index] : null;
  const nextBundle = index >= 0 ? state.bundles[index + 1] : state.bundles[0];

  const speakerInput = window.prompt('Speaker name for the new block:', 'SPEAKER_02');
  if (!speakerInput) {
    return;
  }

  const textInput = window.prompt('Text for the new speaker block:', '');
  if (textInput === null) {
    return;
  }

  const speaker = speakerInput.trim() || 'UNKNOWN';
  const previousEnd = previousBundle ? previousBundle.endTime : 0;
  const nextStart = nextBundle ? nextBundle.startTime : previousEnd + 2;
  const availableGap = Math.max(0.5, nextStart - previousEnd);
  const startTime = previousEnd;
  const endTime = Math.max(startTime + 0.5, startTime + Math.min(availableGap, 2.0));

  const newBundle = {
    id: `bundle-${Date.now()}`,
    startTime,
    endTime,
    speaker,
    metaText: buildMetaText(startTime, endTime, speaker),
    text: textInput.trim(),
    textHtml: escapeHtml(textInput.trim()),
    bundleStyle: previousBundle?.bundleStyle || '',
    emotion: '',
    valence: '',
    arousal: '',
    evidence: '',
    emotionHint: '',
  };

  state.bundles.push(newBundle);
  sortBundlesByStartTime();
  state.activeIndex = state.bundles.findIndex((bundle) => bundle.id === newBundle.id);
  renderBundles();
  setStatus(`Speaker block added: ${speaker}`);
}

function getBundlesWithOverlap() {
  const overlapping = new Set();
  for (let i = 0; i < state.bundles.length; i++) {
    const b = state.bundles[i];
    const start = Number.isFinite(b.startTime) ? b.startTime : 0;
    const end = Number.isFinite(b.endTime) ? b.endTime : start;
    if (!validateTimeOverlap(i, start, end).valid) overlapping.add(i);
  }
  return overlapping;
}

function renderBundles() {
  transcriptList.classList.remove('empty-state');
  transcriptList.innerHTML = '';

  if (state.bundles.length === 0) {
    transcriptList.classList.add('empty-state');
    transcriptList.innerHTML = '<div class="empty-message">Load a transcript (HTML with <code>.bundle</code> or <code>.txt</code>), or an emotion GT <code>.tsv</code> to edit it directly.</div>';
    bundleCount.textContent = '0';
    exportBtn.disabled = true;
    insertSpeakerBtn.disabled = true;
    document.getElementById('renameBtn').disabled = true;
    document.getElementById('protocolBtn').disabled = true;
    return;
  }

  const fragment = document.createDocumentFragment();
  const overlappingIndices = getBundlesWithOverlap();

  state.bundles.forEach((bundle, index) => {
    const wrapper = document.createElement('article');
    wrapper.className = 'bundle';
    if (overlappingIndices.has(index)) wrapper.classList.add('has-overlap');
    wrapper.dataset.index = String(index);
    wrapper.dataset.startTime = String(bundle.startTime);
    if (bundle.bundleStyle) {
      wrapper.setAttribute('style', bundle.bundleStyle);
    }

    const meta = document.createElement('div');
    meta.className = 'meta';
    meta.textContent = bundle.metaText;

    const text = document.createElement('div');
    text.className = 'text';
    text.contentEditable = 'true';
    text.spellcheck = true;
    text.dataset.index = String(index);
    text.innerHTML = bundle.textHtml || escapeHtml(bundle.text);

    const controls = document.createElement('div');
    controls.className = 'bundle-controls';

    const moveUpBtn = document.createElement('button');
    moveUpBtn.type = 'button';
    moveUpBtn.className = 'bundle-control';
    moveUpBtn.textContent = '↑';
    moveUpBtn.title = 'Move block up';
    moveUpBtn.disabled = index === 0;
    moveUpBtn.addEventListener('click', (event) => {
      event.stopPropagation();
      moveBundle(index, -1);
    });

    const moveDownBtn = document.createElement('button');
    moveDownBtn.type = 'button';
    moveDownBtn.className = 'bundle-control';
    moveDownBtn.textContent = '↓';
    moveDownBtn.title = 'Move block down';
    moveDownBtn.disabled = index === state.bundles.length - 1;
    moveDownBtn.addEventListener('click', (event) => {
      event.stopPropagation();
      moveBundle(index, 1);
    });

    const deleteBtn = document.createElement('button');
    deleteBtn.type = 'button';
    deleteBtn.className = 'bundle-control danger';
    deleteBtn.textContent = 'Delete';
    deleteBtn.title = 'Delete block';
    deleteBtn.addEventListener('click', (event) => {
      event.stopPropagation();
      deleteBundle(index);
    });

    controls.append(moveUpBtn, moveDownBtn, deleteBtn);

    text.addEventListener('input', () => {
      state.bundles[index].textHtml = text.innerHTML;
      state.bundles[index].text = text.textContent.trim();
      scheduleAutosave();
    });

    wrapper.addEventListener('click', (event) => {
      if (event.target === text) {
        return;
      }
      seekToBundle(index);
    });

    text.addEventListener('focus', () => {
      wrapper.classList.add('active');
    });

    text.addEventListener('blur', () => {
      if (state.activeIndex !== index) {
        wrapper.classList.remove('active');
      }
    });

    const timestampControls = createTimestampControls(bundle, index);
    const emotionControls = createEmotionControls(bundle, index);

    wrapper.append(meta, controls, text, timestampControls, emotionControls);
    fragment.appendChild(wrapper);
  });

  transcriptList.appendChild(fragment);
  bundleCount.textContent = String(state.bundles.length);
  exportBtn.disabled = false;
  insertSpeakerBtn.disabled = false;
  document.getElementById('protocolBtn').disabled = false;
  document.getElementById('renameBtn').disabled = false;
  setStatus('HTML loaded. You can edit it now.');
  scheduleAutosave();
}

function seekToBundle(index) {
  const bundle = state.bundles[index];
  if (!bundle) {
    return;
  }

  state.activeIndex = index;
  audioPlayer.currentTime = Math.max(0, bundle.startTime || 0);
  const playPromise = audioPlayer.play();
  if (playPromise && typeof playPromise.catch === 'function') {
    playPromise.catch(() => {
      // Browser kann Autoplay/Play blocken; Seek funktioniert trotzdem.
    });
  }
  updateActiveBundle(index);
}

function updateActiveBundle(index) {
  const bundleNodes = [...transcriptList.querySelectorAll('.bundle')];
  bundleNodes.forEach((node, nodeIndex) => {
    node.classList.toggle('active', nodeIndex === index);
    if (nodeIndex === index) {
      node.scrollIntoView({ block: 'center', behavior: 'smooth' });
    }
  });
}

function highlightCurrentBundle() {
  if (!state.bundles.length) {
    return;
  }

  const currentTime = audioPlayer.currentTime;
  const bundleNodes = [...transcriptList.querySelectorAll('.bundle')];

  let nextActive = -1;
  for (let i = 0; i < state.bundles.length; i += 1) {
    const current = state.bundles[i];
    const next = state.bundles[i + 1];
    const isActive = currentTime >= current.startTime && (!next || currentTime < next.startTime);
    if (isActive) {
      nextActive = i;
      break;
    }
  }

  state.activeIndex = nextActive;
  bundleNodes.forEach((node, index) => {
    node.classList.toggle('active', index === nextActive);
  });
}

function cleanUncertaintyMarkers(text) {
  if (!text) return text;
  
  // Remove <span class="uncertain">...</span> tags but keep their content
  let cleaned = text.replace(/<span\s+class="uncertain">(.*?)<\/span>/gi, '$1');
  
  // Remove all [???] markers
  cleaned = cleaned.replace(/\[\?\?\?\]\s*/g, '');
  
  // Remove leftover spaces
  cleaned = cleaned.replace(/\s+/g, ' ').trim();
  
  return cleaned;
}

function exportHtml() {
  const exportName = (state.htmlFileName || 'corrected_transcript')
    .replace(/\.(html?|HTML?)$/, '');

  const doc = `<!doctype html>
<html lang="de">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Corrected transcript</title>
  <style>
    body { font-family: system-ui, Arial, sans-serif; line-height: 1.6; padding: 2rem; background: #fafafa; color: #222; }
    .container { max-width: 900px; margin: 0 auto; }
    .bundle { border-radius: 8px; padding: 1rem; margin: 1rem 0; border-left: 4px solid rgba(0,0,0,0.1); }
    .meta { font-size: 0.9rem; color: #555; margin-bottom: 0.5rem; font-weight: 600; }
    .text { white-space: pre-wrap; }
  </style>
</head>
<body>
  <div class="container">
${state.bundles
  .map((bundle) => {
    const cleanedText = cleanUncertaintyMarkers(bundle.textHtml || bundle.text);
    // Carry the emotion annotation as data-* attributes so a re-opened export
    // restores the dropdowns (same format the ASR platform emits).
    const emoAttrs = (bundle.emotion || bundle.valence || bundle.arousal)
      ? ` data-emotion="${escapeHtml(bundle.emotion || '')}" data-valence="${escapeHtml(bundle.valence || '')}" data-arousal="${escapeHtml(bundle.arousal || '')}"${bundle.emotionHint ? ` data-emotion-hint="${escapeHtml(bundle.emotionHint)}"` : ''}`
      : '';
    return `    <div class="bundle"${bundle.bundleStyle ? ` style="${escapeHtml(bundle.bundleStyle)}"` : ''}${emoAttrs}>
      <div class="meta">${escapeHtml(bundle.metaText)}</div>
      <div class="text">${escapeHtml(cleanedText)}</div>
    </div>`;
  })
  .join('\n')}
  </div>
</body>
</html>`;

  const blob = new Blob([doc], { type: 'text/html;charset=utf-8' });
  downloadBlob(blob, `${exportName}.html`);

  const orderedBundles = [...state.bundles];

  const rttmLines = orderedBundles.map((bundle) => {
    const start = Number.isFinite(bundle.startTime) ? bundle.startTime : 0;
    const end = Number.isFinite(bundle.endTime) && bundle.endTime > start ? bundle.endTime : start;
    const duration = Math.max(0, end - start);
    const speaker = bundle.speaker || parseSpeakerLabel(bundle.metaText);
    return `SPEAKER ${exportName} 1 ${start.toFixed(3)} ${duration.toFixed(3)} <NA> <NA> ${speaker} <NA> <NA>`;
  }).join('\n') + '\n';

  const rttmBlob = new Blob([rttmLines], { type: 'text/plain;charset=utf-8' });
  downloadBlob(rttmBlob, `${exportName}.rttm`);

  const txtLines = orderedBundles.map((bundle) => {
    const start = Number.isFinite(bundle.startTime) ? bundle.startTime : 0;
    const end = Number.isFinite(bundle.endTime) && bundle.endTime > start ? bundle.endTime : start;
    const speaker = bundle.speaker || parseSpeakerLabel(bundle.metaText);
    const plainText = cleanUncertaintyMarkers(bundle.text || '');
    return `[${start.toFixed(2)}s - ${end.toFixed(2)}s] ${speaker}: ${plainText}`;
  }).join('\n') + '\n';

  const txtBlob = new Blob([txtLines], { type: 'text/plain;charset=utf-8' });
  downloadBlob(txtBlob, `${exportName}.txt`);

  // Emotion ground truth — only when at least one block carries an emotion label.
  let emotionNote = '';
  if (orderedBundles.some((b) => (b.emotion || '').trim())) {
    const emoHeader =
      `# Emotion ground truth — ${exportName}\n` +
      `# Loaded by the pipeline with --emotion (save it as ${exportName}.emotion.tsv).\n` +
      `# Columns (tab): start end speaker emotion[joy|sadness|anger|fear|disgust|surprise|neutral|uncertain]\n` +
      `#                valence[neg|neu|pos] arousal[low|mid|high] evidence (paralinguistic: (laughs) (sighs) CAPITALS ...)\n` +
      `start\tend\tspeaker\temotion\tvalence\tarousal\tevidence\n`;
    const emoLines = orderedBundles.map((bundle) => {
      const start = Number.isFinite(bundle.startTime) ? bundle.startTime : 0;
      const end = Number.isFinite(bundle.endTime) && bundle.endTime > start ? bundle.endTime : start;
      const speaker = bundle.speaker || parseSpeakerLabel(bundle.metaText);
      const emo = (bundle.emotion || '').trim() || '?';
      const val = (bundle.valence || '').trim() || '?';
      const aro = (bundle.arousal || '').trim() || '?';
      const ev = (bundle.evidence || '').trim();
      return `${start.toFixed(2)}\t${end.toFixed(2)}\t${speaker}\t${emo}\t${val}\t${aro}\t${ev}`;
    }).join('\n') + '\n';
    downloadBlob(new Blob([emoHeader + emoLines], { type: 'text/tab-separated-values;charset=utf-8' }), `${exportName}.emotion.tsv`);
    emotionNote = `, ${exportName}.emotion.tsv`;
  }

  setStatus(`Exported: ${exportName}.html, ${exportName}.rttm and ${exportName}.txt${emotionNote}`);
}


function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

audioInput.addEventListener('change', () => {
  const file = audioInput.files?.[0];
  if (!file) {
    return;
  }

  if (state.audioUrl) {
    URL.revokeObjectURL(state.audioUrl);
  }

  state.audioUrl = URL.createObjectURL(file);
  audioPlayer.src = state.audioUrl;
  durationText.textContent = '—';
  currentTimeDisplay.textContent = '0.00s';
  setStatus(`Audio loaded: ${file.name}`);
});

htmlInput.addEventListener('change', async () => {
  const file = htmlInput.files?.[0];
  if (!file) {
    return;
  }

  const text = await file.text();
  state.htmlFileName = file.name;
  const looksLikeTxt = /\.txt$/i.test(file.name) || (!/</.test(text.slice(0, 200)) && /\]\s*\S+:/.test(text));
  state.bundles = looksLikeTxt ? extractBundlesFromTxt(text) : extractBundlesFromHtml(text);
  state.activeIndex = -1;
  renderBundles();
  const emoCount = state.bundles.filter((b) => b.emotion || b.emotionHint).length;
  const emoNote = emoCount ? `, ${emoCount} emotion suggestions` : '';
  setStatus(`${looksLikeTxt ? 'Text' : 'HTML'} transcript loaded: ${file.name} (${state.bundles.length} blocks${emoNote})`);
});

// Drag-and-drop for both file-field labels
function addDropToFileField(labelEl, inputEl) {
  labelEl.addEventListener('dragover', e => { e.preventDefault(); labelEl.classList.add('drag-over'); });
  labelEl.addEventListener('dragleave', () => labelEl.classList.remove('drag-over'));
  labelEl.addEventListener('drop', e => {
    e.preventDefault();
    labelEl.classList.remove('drag-over');
    const file = e.dataTransfer.files?.[0];
    if (!file) return;
    const dt = new DataTransfer();
    dt.items.add(file);
    inputEl.files = dt.files;
    inputEl.dispatchEvent(new Event('change'));
  });
}
addDropToFileField(audioInput.closest('label'), audioInput);
addDropToFileField(htmlInput.closest('label'),  htmlInput);
if (emotionInput) addDropToFileField(emotionInput.closest('label'), emotionInput);

// ── Emotion-Ground-Truth import (validate a pre-filled <stem>.emotion(.auto).tsv) ──
function parseEmotionTsv(text) {
  const rows = [];
  const hints = [];
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) continue;
    if (line.startsWith('#')) {
      const hm = line.match(/#hint:\s*\[(\d+(?:\.\d+)?)/);
      if (hm) hints.push({ start: Number.parseFloat(hm[1]), text: line.replace(/^#hint:\s*/, '') });
      continue;
    }
    const parts = line.split(/\t|\s{2,}/).map((s) => s.trim());
    if (parts.length < 4 || parts[0].toLowerCase() === 'start') continue;
    const start = Number.parseFloat(parts[0]);
    if (!Number.isFinite(start)) continue;
    const clean = (x) => (x && x !== '?' ? x.toLowerCase() : '');
    rows.push({
      start,
      end: Number.parseFloat(parts[1]) || start,
      speaker: parts[2] || '',
      emotion: clean(parts[3]),
      valence: clean(parts[4]),
      arousal: clean(parts[5]),
      evidence: parts.slice(6).join(' ').trim(),
    });
  }
  return { rows, hints };
}

function mergeEmotionIntoBundles(rows, hints) {
  if (!rows.length) {
    setStatus('No usable lines found in the emotion GT.');
    return;
  }
  if (!state.bundles.length) {
    // No transcript loaded → build editable blocks straight from the GT rows
    // (text stays empty; load the transcript .txt/.html too if you want the words).
    state.bundles = rows.map((r, i) => ({
      id: `bundle-${i}`,
      startTime: r.start,
      endTime: r.end,
      speaker: r.speaker || 'UNKNOWN',
      metaText: buildMetaText(r.start, r.end, r.speaker || 'UNKNOWN'),
      text: '',
      textHtml: '',
      bundleStyle: '',
      emotion: r.emotion,
      valence: r.valence,
      arousal: r.arousal,
      evidence: r.evidence,
      emotionHint: '',
    }));
    hints.forEach((h) => {
      const b = state.bundles.find((x) => Math.abs(x.startTime - h.start) <= 1.0);
      if (b) b.emotionHint = h.text;
    });
    state.activeIndex = -1;
    renderBundles();
    setStatus(`Emotion GT loaded as ${state.bundles.length} blocks (without text; you can also load a .txt/.html transcript).`);
    return;
  }
  const nearestBundle = (start) => {
    let best = -1;
    let bestDiff = Infinity;
    state.bundles.forEach((b, i) => {
      const diff = Math.abs((Number.isFinite(b.startTime) ? b.startTime : 0) - start);
      if (diff < bestDiff) { bestDiff = diff; best = i; }
    });
    return bestDiff <= 1.0 ? best : -1; // tolerate ≤1s drift between GT turns and transcript bundles
  };
  let matched = 0;
  rows.forEach((r) => {
    const i = nearestBundle(r.start);
    if (i < 0) return;
    state.bundles[i].emotion = r.emotion;
    state.bundles[i].valence = r.valence;
    state.bundles[i].arousal = r.arousal;
    if (r.evidence) state.bundles[i].evidence = r.evidence;
    matched += 1;
  });
  hints.forEach((h) => {
    const i = nearestBundle(h.start);
    if (i >= 0) state.bundles[i].emotionHint = h.text;
  });
  renderBundles();
  setStatus(`Emotion GT loaded: ${matched}/${rows.length} turns matched (the rest did not match by time).`);
}

if (emotionInput) {
  emotionInput.addEventListener('change', async () => {
    const file = emotionInput.files?.[0];
    if (!file) return;
    const { rows, hints } = parseEmotionTsv(await file.text());
    mergeEmotionIntoBundles(rows, hints);
  });
}

audioPlayer.addEventListener('loadedmetadata', () => {
  const duration = Number.isFinite(audioPlayer.duration) ? audioPlayer.duration : 0;
  durationText.textContent = `${duration.toFixed(2)}s (${Math.floor(duration / 60)}:${String(Math.floor(duration % 60)).padStart(2, '0')})`;
});

audioPlayer.addEventListener('timeupdate', () => {
  const currentTime = Number.isFinite(audioPlayer.currentTime) ? audioPlayer.currentTime : 0;
  currentTimeDisplay.textContent = `${currentTime.toFixed(2)}s`;
  highlightCurrentBundle();
});

audioPlayer.addEventListener('seeked', highlightCurrentBundle);
audioPlayer.addEventListener('play', highlightCurrentBundle);

audioPlayer.addEventListener('ended', () => {
  state.activeIndex = -1;
  updateActiveBundle(-1);
});

// ── Speaker rename ───────────────────────────────────────────────────────────
function openRenameModal() {
  const speakers = [...new Set(state.bundles.map(b => b.speaker || 'UNKNOWN'))];
  const rows = document.getElementById('rename-rows');
  rows.innerHTML = '';
  speakers.forEach(sp => {
    const row = document.createElement('div');
    row.style.cssText = 'display:grid;grid-template-columns:130px 1fr;align-items:center;gap:0.6rem;font-size:0.85rem';
    row.innerHTML = `<span style="font-weight:600;font-family:monospace">${sp}</span>
      <input data-old="${sp}" placeholder="${sp}" style="padding:0.4rem 0.6rem;border:1px solid #cbd5e1;border-radius:7px;font-size:0.85rem">`;
    rows.appendChild(row);
  });
  document.getElementById('rename-modal').style.display = 'block';
}

function applyRename() {
  const inputs = document.querySelectorAll('#rename-rows input[data-old]');
  const mapping = {};
  inputs.forEach(inp => {
    const newName = inp.value.trim();
    if (newName) mapping[inp.dataset.old] = newName;
  });
  if (!Object.keys(mapping).length) {
    document.getElementById('rename-modal').style.display = 'none';
    return;
  }
  state.bundles.forEach(bundle => {
    const renamed = mapping[bundle.speaker];
    if (renamed) {
      bundle.speaker = renamed;
      syncBundleMeta(bundle);
    }
  });
  document.getElementById('rename-modal').style.display = 'none';
  renderBundles();
  setStatus(`Speakers renamed: ${Object.entries(mapping).map(([o,n]) => `${o} → ${n}`).join(', ')}`);
}

// ── Protocol generation from DAS tool ───────────────────────────────────────
// German value (goes into the German protocol prompt) -> English label
const PROTOCOL_ROLES = {
  "Psychiater/in": "Psychiatrist",
  "Psychologe/in": "Psychologist",
  "Psychotherapeut/in": "Psychotherapist",
  "Sozialarbeiter/in": "Social worker",
  "Sozialpädagoge/in": "Social pedagogue",
  "Fachkraft ASD": "Youth welfare officer",
  "Mutter": "Mother",
  "Vater": "Father",
  "Elternteil": "Parent",
  "Kind/Jugendliche:r": "Child/adolescent",
  "Vormund": "Legal guardian",
  "Betreuer/in": "Caregiver",
  "Unbekannt": "Unknown",
};
const API_BASE  = window.location.port === "5092" || window.location.pathname.startsWith("/editor") ? "" : "http://localhost:5092";

function openDasProtocolModal() {
  const speakers = [...new Set(state.bundles.map(b => b.speaker || 'UNKNOWN'))];
  const rolesEl  = document.getElementById('dp-roles');
  rolesEl.innerHTML = '';
  speakers.forEach(sp => {
    const row = document.createElement('div');
    row.style.cssText = 'display:grid;grid-template-columns:120px 1fr;align-items:center;gap:.5rem;font-size:.82rem;font-weight:600';
    row.innerHTML = `<span>${sp}</span><select id="dpr-${sp}" style="padding:.35rem;border:1px solid #cbd5e1;border-radius:6px">${Object.entries(PROTOCOL_ROLES).map(([value, label])=>`<option value="${value}">${label}</option>`).join('')}</select>`;
    rolesEl.appendChild(row);
  });
  const now = new Date();
  document.getElementById('dp-date').value = now.toISOString().split('T')[0];
  document.getElementById('dp-time').value = now.toTimeString().slice(0,5);
  document.getElementById('dp-result').style.display = 'none';
  document.getElementById('das-protocol-modal').style.display = 'block';
}

function addDpNameRow() {
  const row = document.createElement('div');
  row.style.cssText = 'display:grid;grid-template-columns:1fr auto 1fr auto;gap:.4rem;align-items:center;font-size:.82rem';
  row.innerHTML = `<input class="dp-name" placeholder="Name" style="padding:.35rem;border:1px solid #cbd5e1;border-radius:6px"><span style="color:#94a3b8">→</span><input class="dp-role" placeholder="Role" style="padding:.35rem;border:1px solid #cbd5e1;border-radius:6px"><button type="button" onclick="this.parentElement.remove()" style="padding:.2rem .5rem;border-radius:6px;color:#b91c1c;border-color:rgba(185,28,28,.2)">✕</button>`;
  document.getElementById('dp-names').appendChild(row);
}

async function submitDasProtocol() {
  const speakers = [...new Set(state.bundles.map(b => b.speaker || 'UNKNOWN'))];
  const speakerRoles = Object.fromEntries(speakers.map(sp => [sp, document.getElementById(`dpr-${sp}`)?.value || sp]));
  const nameReplacements = {};
  document.querySelectorAll('#dp-names > div').forEach(row => {
    const n = row.querySelector('.dp-name')?.value.trim();
    const r = row.querySelector('.dp-role')?.value.trim();
    if (n && r) nameReplacements[n] = r;
  });
  const segments = state.bundles.map(b => ({
    speaker: b.speaker || 'UNKNOWN',
    start:   b.startTime || 0,
    end:     b.endTime   || 0,
    text:    b.text      || '',
  }));
  const metadata = {
    date:    document.getElementById('dp-date').value,
    time:    document.getElementById('dp-time').value,
    location: document.getElementById('dp-location').value,
    context: document.getElementById('dp-context').value,
  };
  const btn = document.getElementById('dp-submit');
  btn.disabled = true; btn.textContent = 'Generating…';
  document.getElementById('dp-result').style.display = 'none';
  try {
    const resp = await fetch(`${API_BASE}/protocol`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ segments, speaker_roles: speakerRoles, name_replacements: nameReplacements, metadata }),
    });
    const data = await resp.json();
    if (data.error) throw new Error(data.error);
    document.getElementById('dp-text').textContent = data.protocol;
    document.getElementById('dp-result').style.display = 'block';
  } catch(e) {
    document.getElementById('dp-text').textContent = 'Error: ' + e.message;
    document.getElementById('dp-result').style.display = 'block';
  } finally {
    btn.disabled = false; btn.textContent = 'Generate';
  }
}

function downloadDpProtocol() {
  const text = document.getElementById('dp-text').textContent;
  const a = Object.assign(document.createElement('a'), {
    href: URL.createObjectURL(new Blob([text], {type:'text/plain;charset=utf-8'})),
    download: `protocol_${new Date().toISOString().slice(0,10)}.txt`,
  });
  a.click(); URL.revokeObjectURL(a.href);
}

exportBtn.addEventListener('click', exportHtml);

insertSpeakerBtn.addEventListener('click', () => {
  createNewBundleAfter(state.activeIndex >= 0 ? state.activeIndex : state.bundles.length - 1);
});

rewindBtn.addEventListener('click', () => {
  seekByOffset(-SEEK_STEP_SECONDS);
});

forwardBtn.addEventListener('click', () => {
  seekByOffset(SEEK_STEP_SECONDS);
});

clearBtn.addEventListener('click', () => {
  if (state.audioUrl) {
    URL.revokeObjectURL(state.audioUrl);
  }
  state.audioUrl = null;
  state.htmlFileName = null;
  state.bundles = [];
  state.activeIndex = -1;
  audioPlayer.removeAttribute('src');
  audioPlayer.load();
  audioInput.value = '';
  htmlInput.value = '';
  durationText.textContent = '—';
  clearAutosave();
  renderBundles();
  setStatus('Reset');
});

checkAndOfferRestore();
renderBundles();

// Auto-load audio + transcript from server when opened with ?job=ID
(async function autoLoadFromServer() {
  const jobId = new URLSearchParams(window.location.search).get('job');
  if (!jobId) return;

  // Inject "← New recording" link into the topbar
  const backLink = document.createElement('a');
  backLink.href = '/';
  backLink.textContent = '← New recording';
  backLink.style.cssText = 'font-size:0.85rem;color:#3a86ff;text-decoration:none;font-weight:600;';
  backLink.onmouseenter = () => backLink.style.textDecoration = 'underline';
  backLink.onmouseleave = () => backLink.style.textDecoration = 'none';
  backLink.addEventListener('click', async (e) => {
    e.preventDefault();
    try { await fetch(`/job/${jobId}/cleanup`, { method: 'POST' }); } catch (_) {}
    window.location.href = '/';
  });
  const topbar = document.querySelector('.topbar__inner') || document.querySelector('header') || document.body;
  topbar.appendChild(backLink);

  try {
    setStatus('Loading the transcript from the server…');

    const [transcriptResp, audioResp, progressResp] = await Promise.all([
      fetch(`/job/${jobId}/transcript`),
      fetch(`/job/${jobId}/audio`),
      fetch(`/progress/${jobId}`),
    ]);

    if (!transcriptResp.ok || !audioResp.ok) {
      setStatus('Error: transcript or audio not found.');
      return;
    }

    const htmlText  = await transcriptResp.text();
    const audioBlob = await audioResp.blob();

    let originalFilename = `audio_${jobId.slice(0, 8)}`;
    if (progressResp.ok) {
      try {
        const progress = await progressResp.json();
        if (progress.original_filename) originalFilename = progress.original_filename;
      } catch (_) {}
    }

    const htmlFilename = `transcript_${jobId.slice(0, 8)}.html`;

    state.bundles       = extractBundlesFromHtml(htmlText);
    state.htmlFileName  = htmlFilename;
    state.activeIndex   = -1;

    if (state.audioUrl) URL.revokeObjectURL(state.audioUrl);
    state.audioUrl  = URL.createObjectURL(audioBlob);
    audioPlayer.src = state.audioUrl;

    // Show loaded filenames in the file field labels
    const audioLabel = audioInput.closest('label');
    const htmlLabel  = htmlInput.closest('label');
    audioLabel.querySelector('span').textContent = `✓ ${originalFilename}`;
    htmlLabel.querySelector('span').textContent  = `✓ ${htmlFilename}`;
    audioLabel.classList.add('file-field--loaded');
    htmlLabel.classList.add('file-field--loaded');

    renderBundles();
    const emoCount = state.bundles.filter((b) => b.emotion || b.emotionHint).length;
    const emoNote = emoCount ? `, ${emoCount} emotion suggestions to correct` : '';
    setStatus(`Loaded (job ${jobId}) — ${state.bundles.length} speaker blocks${emoNote}`);
  } catch (e) {
    setStatus('Auto-load failed: ' + e.message);
  }
})();
