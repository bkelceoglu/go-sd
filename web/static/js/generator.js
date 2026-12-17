import { generateArtStream } from './api.js?v=22';
import { state } from './state.js?v=27';
import { focusModelPanel } from './model_manager.js?v=21';
import { DEFAULT_REFERENCE_CONFIG, estimateGenerationCost } from './cost_estimator.js?v=2';

let loadedLoras = [];
let refConfig = structuredClone(DEFAULT_REFERENCE_CONFIG);

const refState = {
  styleItems: [],
  subjectItems: []
};

export function applyReferenceConfig(cfg) {
  if (!cfg || typeof cfg !== 'object') return;
  refConfig = {
    ...DEFAULT_REFERENCE_CONFIG,
    ...cfg,
    cost: { ...DEFAULT_REFERENCE_CONFIG.cost, ...(cfg.cost || {}) }
  };

  const styleMaxEl = document.getElementById('styleMaxLabel');
  if (styleMaxEl) styleMaxEl.textContent = String(refConfig.max_style_images);
  const subjectMaxEl = document.getElementById('subjectMaxLabel');
  if (subjectMaxEl) subjectMaxEl.textContent = String(refConfig.max_subject_images);

  if (refState.styleItems.length === 0) {
    const blendSelect = document.getElementById('styleBlendModeSelect');
    if (blendSelect && refConfig.default_style_blend_mode) {
      blendSelect.value = refConfig.default_style_blend_mode;
    }
    const strengthInput = document.getElementById('styleStrengthInput');
    const strengthVal = document.getElementById('styleStrengthVal');
    if (strengthInput && refConfig.default_style_strength > 0) {
      strengthInput.value = Number(refConfig.default_style_strength).toFixed(2);
      if (strengthVal) strengthVal.textContent = strengthInput.value;
    }
  }
  populateCanvasPresets(refConfig.canvas_presets);
  populateDpiOptions(refConfig.dpi_options, refConfig.default_dpi);
  syncCanvasAndDpiSummary();
  refreshCostEstimator();
}

export function initGenerator(onStart, onProgress, onSuccess, onError, onAnalyzeStyle) {
  const form = document.getElementById('generatorForm');
  const presetSelect = document.getElementById('presetSelect');
  const presetPreview = document.getElementById('presetSuffixPreview');
  const stepsInput = document.getElementById('stepsInput');
  const stepsVal = document.getElementById('stepsVal');
  const cfgInput = document.getElementById('cfgInput');
  const cfgVal = document.getElementById('cfgVal');
  const randomSeedBtn = document.getElementById('randomSeedBtn');
  const seedInput = document.getElementById('seedInput');
  const widthInput = document.getElementById('widthInput');
  const heightInput = document.getElementById('heightInput');
  const genBtn = document.getElementById('generateBtn');
  const genSpinner = document.getElementById('genSpinner');
  const genBtnText = document.getElementById('genBtnText');

  const switchGeneratorTab = initGeneratorTabs();

  initStyleReferences(onError);
  initSubjectReferences(onError);
  initCanvasAndDpiControls();

  stepsInput.addEventListener('input', (e) => {
    stepsVal.textContent = e.target.value;
  });
  cfgInput.addEventListener('input', (e) => {
    cfgVal.textContent = parseFloat(e.target.value).toFixed(1);
  });

  const hiresEnabledInput = document.getElementById('hiresEnabledInput');
  const hiresScaleInput = document.getElementById('hiresScaleInput');
  const hiresScaleVal = document.getElementById('hiresScaleVal');
  const hiresDenoiseInput = document.getElementById('hiresDenoiseInput');
  const hiresDenoiseVal = document.getElementById('hiresDenoiseVal');
  hiresScaleInput?.addEventListener('input', (e) => {
    if (hiresScaleVal) hiresScaleVal.textContent = `${parseFloat(e.target.value).toFixed(2)}x`;
    syncCanvasAndDpiSummary();
  });
  hiresDenoiseInput?.addEventListener('input', (e) => {
    if (hiresDenoiseVal) hiresDenoiseVal.textContent = parseFloat(e.target.value).toFixed(2);
  });
  syncToggleGroup(hiresEnabledInput, [hiresScaleInput, hiresDenoiseInput]);

  const loraSelect = document.getElementById('loraSelect');
  const loraWeightInput = document.getElementById('loraWeightInput');
  const loraWeightVal = document.getElementById('loraWeightVal');
  loraWeightInput?.addEventListener('input', (e) => {
    if (loraWeightVal && !loraWeightInput.disabled) {
      loraWeightVal.textContent = parseFloat(e.target.value).toFixed(2);
    }
  });
  loraSelect?.addEventListener('change', () => syncLoraWeightControl());
  syncLoraWeightControl();

  const detailerEnabledInput = document.getElementById('detailerEnabledInput');
  const detailerModeSelect = document.getElementById('detailerModeSelect');
  const detailerDenoiseInput = document.getElementById('detailerDenoiseInput');
  const detailerDenoiseVal = document.getElementById('detailerDenoiseVal');
  detailerDenoiseInput?.addEventListener('input', (e) => {
    if (detailerDenoiseVal) detailerDenoiseVal.textContent = parseFloat(e.target.value).toFixed(2);
  });
  syncToggleGroup(detailerEnabledInput, [detailerModeSelect, detailerDenoiseInput]);

  hiresEnabledInput?.addEventListener('change', () => {
    syncCanvasAndDpiSummary();
    refreshCostEstimator();
  });
  detailerEnabledInput?.addEventListener('change', refreshCostEstimator);
  document.getElementById('styleBlendModeSelect')?.addEventListener('change', refreshCostEstimator);
  document.getElementById('batchCountSelect')?.addEventListener('change', refreshCostEstimator);

  const genStyleBtn = document.getElementById('generateStyleFromRefBtn');
  const analyzeSpinner = document.getElementById('analyzeStyleSpinner');
  const analyzeBtnText = document.getElementById('analyzeStyleBtnText');
  genStyleBtn?.addEventListener('click', async () => {
    const primaryStyle = refState.styleItems[0]?.dataURL;
    if (!primaryStyle || !onAnalyzeStyle) return;
    genStyleBtn.disabled = true;
    analyzeSpinner?.classList.remove('hidden');
    if (analyzeBtnText) analyzeBtnText.textContent = 'Analyzing Style...';
    try {
      await onAnalyzeStyle(primaryStyle);
    } finally {
      genStyleBtn.disabled = false;
      analyzeSpinner?.classList.add('hidden');
      if (analyzeBtnText) analyzeBtnText.textContent = '✨ Generate Style';
    }
  });

  randomSeedBtn.addEventListener('click', () => {
    seedInput.value = Math.floor(Math.random() * 2147483647);
  });

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    if (state.isGenerating) return;

    const promptInput = document.getElementById('promptInput');
    if (!promptInput || !promptInput.value.trim()) {
      switchGeneratorTab('basic');
      promptInput?.focus();
      if (onError) onError('Please enter a Subject Prompt.');
      return;
    }

    if (!state.status || !state.status.ready) {
      if (onError) onError('Model is in standby mode. Please click "⚡ Load Model" to activate the GPU engine.');
      focusModelPanel();
      return;
    }

    const est = getCurrentCostEstimate();
    if (est.needsConfirm) {
      const confirmed = await requestCostConfirmation(est);
      if (!confirmed) return;
    }

    setGenerating(true);
    try {
      const payload = buildGenerationPayload(presetSelect, widthInput, heightInput, stepsInput, cfgInput, seedInput);
      if (onStart) {
        try {
          onStart(payload.prompt, payload.batch_count);
        } catch (uiErr) {
          console.warn('[STUDIO] onStart UI warning:', uiErr);
        }
      }

      await generateArtStream(
        payload,
        (progData) => {
          if (progData.stage_message) {
            genBtnText.textContent = progData.stage_message;
          } else if (progData.batch_total && progData.batch_total > 1) {
            genBtnText.textContent = `Rendering (${progData.batch_index}/${progData.batch_total})...`;
          } else {
            const devLabel = state.status?.device || 'Accelerator';
            genBtnText.textContent = `Rendering on ${devLabel}...`;
          }
          if (onProgress) onProgress(progData);
        },
        (completedImg, batchMeta) => {
          if (onSuccess) onSuccess(completedImg, batchMeta);
        },
        (errMsg) => {
          if (onError) onError(errMsg);
        }
      );
    } catch (err) {
      if (onError) onError(err.message || 'Error occurred during generation');
    } finally {
      setGenerating(false);
    }
  });

  function setGenerating(isGen) {
    state.isGenerating = isGen;
    genBtn.disabled = isGen;
    if (isGen) {
      genSpinner.classList.remove('hidden');
      const devLabel = state.status?.device || 'Accelerator';
      genBtnText.textContent = `Rendering on ${devLabel}...`;
      genBtn.classList.remove('ready');
    } else {
      genSpinner.classList.add('hidden');
      if (state.status && state.status.ready) {
        genBtnText.textContent = '✨ Generate Artwork';
        genBtn.classList.add('ready');
        genBtn.classList.remove('standby');
      } else {
        genBtnText.textContent = '⚡ Load Model to Generate';
        genBtn.classList.add('standby');
        genBtn.classList.remove('ready');
      }
    }
  }

  setGenerating(false);
}

function buildGenerationPayload(presetSelect, widthInput, heightInput, stepsInput, cfgInput, seedInput) {
  const hasStyleRef = refState.styleItems.length > 0;
  const payload = {
    prompt: document.getElementById('promptInput').value.trim(),
    negative_prompt: document.getElementById('negativePromptInput').value.trim(),
    preset_id: hasStyleRef ? 'raw_custom' : presetSelect.value,
    width: parseInt(widthInput.value, 10),
    height: parseInt(heightInput.value, 10),
    dpi: parseInt(document.getElementById('outputDpiSelect')?.value || String(refConfig.default_dpi || 72), 10),
    steps: parseInt(stepsInput.value, 10),
    cfg_scale: parseFloat(cfgInput.value),
    seed: parseInt(seedInput.value, 10),
    batch_count: parseInt(document.getElementById('batchCountSelect').value, 10),
    scheduler: document.getElementById('schedulerSelect')?.value || 'euler_a',
    hires_enabled: Boolean(document.getElementById('hiresEnabledInput')?.checked),
    hires_scale: parseFloat(document.getElementById('hiresScaleInput')?.value || '1.5'),
    hires_denoise: parseFloat(document.getElementById('hiresDenoiseInput')?.value || '0.4'),
    lora_id: document.getElementById('loraSelect')?.value || 'auto',
    lora_weight: parseFloat(document.getElementById('loraWeightInput')?.value || '0.7'),
    detailer_enabled: Boolean(document.getElementById('detailerEnabledInput')?.checked),
    detailer_mode: document.getElementById('detailerModeSelect')?.value || 'auto',
    detailer_denoise: parseFloat(document.getElementById('detailerDenoiseInput')?.value || '0.35')
  };

  if (hasStyleRef) {
    payload.style_images = refState.styleItems.map(item => ({
      data: item.dataURL,
      weight: item.weight
    }));
    payload.style_strength = parseFloat(document.getElementById('styleStrengthInput').value);
    payload.style_blend_mode = document.getElementById('styleBlendModeSelect')?.value || 'balanced';
  }
  if (refState.subjectItems.length > 0) {
    payload.subject_images = refState.subjectItems.map(item => ({
      data: item.dataURL,
      strength: item.strength,
      role: item.role,
      region: item.region
    }));
    payload.subject_strength = refState.subjectItems[0].strength;
  }
  return payload;
}

function initGeneratorTabs() {
  const tabs = {
    basic: { btn: document.getElementById('genTabBtnBasic'), panel: document.getElementById('genTabBasic') },
    params: { btn: document.getElementById('genTabBtnParams'), panel: document.getElementById('genTabParams') },
  };
  const activate = (targetKey) => {
    Object.entries(tabs).forEach(([key, els]) => {
      const active = key === targetKey;
      els.btn?.classList.toggle('active', active);
      els.btn?.setAttribute('aria-selected', String(active));
      els.panel?.classList.toggle('active', active);
    });
  };
  tabs.basic.btn?.addEventListener('click', () => activate('basic'));
  tabs.params.btn?.addEventListener('click', () => activate('params'));
  return activate;
}

function snapDim(val) {
  const num = parseInt(val, 10);
  if (Number.isNaN(num)) return 1024;
  const clamped = Math.max(512, Math.min(2048, num));
  return Math.floor(clamped / 8) * 8;
}

function dpiOptionLabel(dpi) {
  switch (Number(dpi)) {
    case 72: return '72 DPI (Default / Screen)';
    case 150: return '150 DPI (Draft Print)';
    case 300: return '300 DPI (High-Res Print)';
    case 600: return '600 DPI (Fine Art)';
    default: return `${dpi} DPI`;
  }
}

function populateCanvasPresets(presets) {
  const select = document.getElementById('canvasPresetSelect');
  if (!select) return;
  const list = Array.isArray(presets) && presets.length > 0 ? presets : DEFAULT_REFERENCE_CONFIG.canvas_presets;
  const prev = select.value;
  select.innerHTML = '';

  list.forEach(p => {
    const opt = document.createElement('option');
    opt.value = p.id;
    opt.textContent = p.label;
    opt.dataset.w = String(p.width);
    opt.dataset.h = String(p.height);
    select.appendChild(opt);
  });

  const customOpt = document.createElement('option');
  customOpt.value = 'custom';
  customOpt.textContent = 'Custom (W × H)';
  select.appendChild(customOpt);

  if ([...select.options].some(o => o.value === prev)) {
    select.value = prev;
  } else {
    select.value = list[0].id;
  }
}

function populateDpiOptions(options, defaultDpi) {
  const select = document.getElementById('outputDpiSelect');
  if (!select) return;
  const list = Array.isArray(options) && options.length > 0 ? options : DEFAULT_REFERENCE_CONFIG.dpi_options;
  const prev = parseInt(select.value, 10);
  select.innerHTML = '';

  list.forEach(dpiVal => {
    const opt = document.createElement('option');
    opt.value = String(dpiVal);
    opt.textContent = dpiOptionLabel(dpiVal);
    select.appendChild(opt);
  });

  if (list.includes(prev)) {
    select.value = String(prev);
  } else if (list.includes(Number(defaultDpi))) {
    select.value = String(defaultDpi);
  }
}

function syncCanvasAndDpiSummary() {
  const w = parseInt(document.getElementById('widthInput')?.value || '1024', 10);
  const h = parseInt(document.getElementById('heightInput')?.value || '1024', 10);
  const dpi = parseInt(document.getElementById('outputDpiSelect')?.value || String(refConfig.default_dpi || 72), 10);

  const canvasBadge = document.getElementById('canvasResBadge');
  if (canvasBadge) canvasBadge.textContent = `${w}×${h}`;
  const dpiBadge = document.getElementById('outputDpiBadge');
  if (dpiBadge) dpiBadge.textContent = `${dpi} DPI`;

  const hintEl = document.getElementById('dpiPrintSizeHint');
  if (!hintEl) return;
  const hiresOn = Boolean(document.getElementById('hiresEnabledInput')?.checked);
  const hiresScale = hiresOn ? parseFloat(document.getElementById('hiresScaleInput')?.value || '1.5') : 1.0;
  const outW = Math.floor((w * hiresScale) / 8) * 8;
  const outH = Math.floor((h * hiresScale) / 8) * 8;
  const cmW = ((outW / dpi) * 2.54).toFixed(1);
  const cmH = ((outH / dpi) * 2.54).toFixed(1);
  const inW = (outW / dpi).toFixed(1);
  const inH = (outH / dpi).toFixed(1);
  hintEl.textContent = `Output ${outW}×${outH} px @ ${dpi} DPI ≈ ${cmW} × ${cmH} cm (${inW}×${inH} in)`;
}

function initCanvasAndDpiControls() {
  populateCanvasPresets(refConfig.canvas_presets);
  populateDpiOptions(refConfig.dpi_options, refConfig.default_dpi);

  const presetSelect = document.getElementById('canvasPresetSelect');
  const customRow = document.getElementById('customCanvasRow');
  const customW = document.getElementById('customWidthInput');
  const customH = document.getElementById('customHeightInput');
  const widthInput = document.getElementById('widthInput');
  const heightInput = document.getElementById('heightInput');
  const dpiSelect = document.getElementById('outputDpiSelect');

  const applyCustomDims = (commitSnap) => {
    const w = snapDim(customW?.value);
    const h = snapDim(customH?.value);
    if (commitSnap && customW) customW.value = String(w);
    if (commitSnap && customH) customH.value = String(h);
    if (widthInput) widthInput.value = String(w);
    if (heightInput) heightInput.value = String(h);
    syncCanvasAndDpiSummary();
  };

  presetSelect?.addEventListener('change', () => {
    const isCustom = presetSelect.value === 'custom';
    customRow?.classList.toggle('hidden', !isCustom);
    if (isCustom) {
      applyCustomDims(true);
      return;
    }
    const chosen = presetSelect.selectedOptions?.[0];
    if (chosen && widthInput && heightInput) {
      widthInput.value = chosen.dataset.w || '1024';
      heightInput.value = chosen.dataset.h || '1024';
      if (customW) customW.value = widthInput.value;
      if (customH) customH.value = heightInput.value;
    }
    syncCanvasAndDpiSummary();
  });

  customW?.addEventListener('input', () => applyCustomDims(false));
  customH?.addEventListener('input', () => applyCustomDims(false));
  customW?.addEventListener('blur', () => applyCustomDims(true));
  customH?.addEventListener('blur', () => applyCustomDims(true));
  dpiSelect?.addEventListener('change', syncCanvasAndDpiSummary);
  syncCanvasAndDpiSummary();
}

function initStyleReferences(onError) {
  const dropzone = document.getElementById('styleDropzone');
  const fileInput = document.getElementById('styleFileInput');
  const clearBtn = document.getElementById('clearStyleRefBtn');
  const strengthInput = document.getElementById('styleStrengthInput');
  const strengthVal = document.getElementById('styleStrengthVal');
  if (!dropzone || !fileInput) return;

  strengthInput?.addEventListener('input', (e) => {
    if (strengthVal) strengthVal.textContent = parseFloat(e.target.value).toFixed(2);
  });

  dropzone.addEventListener('click', () => {
    if (refState.styleItems.length >= refConfig.max_style_images) {
      if (onError) onError(`Maximum ${refConfig.max_style_images} style reference images allowed.`);
      return;
    }
    fileInput.click();
  });
  dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
  });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
  dropzone.addEventListener('drop', async (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    if (e.dataTransfer?.files?.length) {
      await addStyleFiles(e.dataTransfer.files, onError);
    }
  });
  fileInput.addEventListener('change', async () => {
    if (fileInput.files?.length) {
      await addStyleFiles(fileInput.files, onError);
      fileInput.value = '';
    }
  });
  clearBtn?.addEventListener('click', (e) => {
    e.stopPropagation();
    refState.styleItems = [];
    fileInput.value = '';
    renderStyleItemsList();
  });
}

async function addStyleFiles(fileList, onError) {
  const maxStyles = refConfig.max_style_images;
  const files = Array.from(fileList);
  const available = maxStyles - refState.styleItems.length;
  if (available <= 0) {
    if (onError) onError(`Maximum ${maxStyles} style reference images allowed.`);
    return;
  }
  if (files.length > available && onError) {
    onError(`Maximum ${maxStyles} style reference images allowed. Only added ${available}.`);
  }
  for (const file of files.slice(0, available)) {
    try {
      const dataURL = await normalizeImageToJPEGDataURL(file, 1536);
      refState.styleItems.push({ name: file.name, dataURL, weight: 1.0 });
    } catch (err) {
      if (onError) onError(err.message || 'Could not load style reference image');
    }
  }
  renderStyleItemsList();
}

function buildStyleItemCard(item, idx) {
  const card = document.createElement('div');
  card.className = 'ref-item-card';

  const top = document.createElement('div');
  top.className = 'ref-item-top';

  const thumb = document.createElement('img');
  thumb.className = 'ref-item-thumb';
  thumb.src = item.dataURL;
  thumb.alt = item.name;

  const info = document.createElement('div');
  info.className = 'ref-item-info';

  const nameSpan = document.createElement('span');
  nameSpan.className = 'ref-item-name';
  nameSpan.textContent = item.name;

  const weightRow = document.createElement('div');
  weightRow.className = 'ref-item-weight-row';
  const weightLbl = document.createElement('span');
  weightLbl.textContent = `Weight ${item.weight.toFixed(2)}`;
  const slider = document.createElement('input');
  slider.type = 'range';
  slider.min = '0.10';
  slider.max = '1.00';
  slider.step = '0.05';
  slider.value = item.weight.toFixed(2);
  slider.addEventListener('input', (e) => {
    item.weight = parseFloat(e.target.value);
    weightLbl.textContent = `Weight ${item.weight.toFixed(2)}`;
  });
  weightRow.append(weightLbl, slider);
  info.append(nameSpan, weightRow);

  const removeBtn = document.createElement('button');
  removeBtn.type = 'button';
  removeBtn.className = 'ref-item-remove';
  removeBtn.title = 'Remove style image';
  removeBtn.textContent = '✕';
  removeBtn.addEventListener('click', () => {
    refState.styleItems.splice(idx, 1);
    renderStyleItemsList();
  });

  top.append(thumb, info, removeBtn);
  card.appendChild(top);
  return card;
}

function renderStyleItemsList() {
  const count = refState.styleItems.length;
  const listEl = document.getElementById('styleItemsList');
  const emptyPrompt = document.getElementById('styleEmptyPrompt');
  const addMorePrompt = document.getElementById('styleAddMorePrompt');
  const slotCounter = document.getElementById('styleSlotCounter');
  const dropzone = document.getElementById('styleDropzone');
  const clearBtn = document.getElementById('clearStyleRefBtn');
  const blendWrap = document.getElementById('styleBlendModeWrap');
  const strengthWrap = document.getElementById('styleStrengthWrap');

  if (listEl) {
    listEl.innerHTML = '';
    refState.styleItems.forEach((item, idx) => listEl.appendChild(buildStyleItemCard(item, idx)));
    listEl.classList.toggle('hidden', count === 0);
  }
  const maxStyles = refConfig.max_style_images;
  emptyPrompt?.classList.toggle('hidden', count > 0);
  addMorePrompt?.classList.toggle('hidden', count === 0 || count >= maxStyles);
  dropzone?.classList.toggle('hidden', count >= maxStyles);
  dropzone?.classList.toggle('ref-dropzone-compact', count > 0 && count < maxStyles);
  if (slotCounter) slotCounter.textContent = `${count}/${maxStyles}`;

  clearBtn?.classList.toggle('hidden', count === 0);
  blendWrap?.classList.toggle('hidden', count < 2);
  strengthWrap?.classList.toggle('hidden', count === 0);
  updateRefActiveBadge();
}

function initSubjectReferences(onError) {
  const dropzone = document.getElementById('subjectDropzone');
  const fileInput = document.getElementById('subjectFileInput');
  const clearBtn = document.getElementById('clearSubjectRefBtn');
  if (!dropzone || !fileInput) return;

  dropzone.addEventListener('click', () => {
    if (refState.subjectItems.length >= refConfig.max_subject_images) {
      if (onError) onError(`Maximum ${refConfig.max_subject_images} subject reference images allowed.`);
      return;
    }
    fileInput.click();
  });
  dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
  });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
  dropzone.addEventListener('drop', async (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    if (e.dataTransfer?.files?.length) {
      await addSubjectFiles(e.dataTransfer.files, onError);
    }
  });
  fileInput.addEventListener('change', async () => {
    if (fileInput.files?.length) {
      await addSubjectFiles(fileInput.files, onError);
      fileInput.value = '';
    }
  });
  clearBtn?.addEventListener('click', (e) => {
    e.stopPropagation();
    refState.subjectItems = [];
    fileInput.value = '';
    renderSubjectItemsList();
  });
}

async function addSubjectFiles(fileList, onError) {
  const maxSubjects = refConfig.max_subject_images;
  const defaultStrength = Number(refConfig.default_subject_strength) || 0.75;
  const files = Array.from(fileList);
  const available = maxSubjects - refState.subjectItems.length;
  if (available <= 0) {
    if (onError) onError(`Maximum ${maxSubjects} subject reference images allowed.`);
    return;
  }
  if (files.length > available && onError) {
    onError(`Maximum ${maxSubjects} subject reference images allowed. Only added ${available}.`);
  }
  for (const file of files.slice(0, available)) {
    try {
      const dataURL = await normalizeImageToJPEGDataURL(file, 1536);
      refState.subjectItems.push({
        name: file.name,
        dataURL,
        strength: defaultStrength,
        role: 'auto',
        region: 'auto'
      });
    } catch (err) {
      if (onError) onError(err.message || 'Could not load subject reference image');
    }
  }
  renderSubjectItemsList();
}

function createRefSelect(options, currentVal, onChange) {
  const sel = document.createElement('select');
  sel.className = 'ref-item-select';
  options.forEach(([value, label]) => {
    const opt = document.createElement('option');
    opt.value = value;
    opt.textContent = label;
    if (value === currentVal) opt.selected = true;
    sel.appendChild(opt);
  });
  sel.addEventListener('change', (e) => onChange(e.target.value));
  return sel;
}

function buildSubjectItemCard(item, idx) {
  const card = document.createElement('div');
  card.className = 'ref-item-card';

  const top = document.createElement('div');
  top.className = 'ref-item-top';

  const thumb = document.createElement('img');
  thumb.className = 'ref-item-thumb';
  thumb.src = item.dataURL;
  thumb.alt = item.name;

  const info = document.createElement('div');
  info.className = 'ref-item-info';

  const nameSpan = document.createElement('span');
  nameSpan.className = 'ref-item-name';
  nameSpan.textContent = item.name;

  const fidelityRow = document.createElement('div');
  fidelityRow.className = 'ref-item-weight-row';
  const fidelityLbl = document.createElement('span');
  fidelityLbl.textContent = `Fidelity ${item.strength.toFixed(2)}`;
  const slider = document.createElement('input');
  slider.type = 'range';
  slider.min = '0.20';
  slider.max = '1.20';
  slider.step = '0.05';
  slider.value = item.strength.toFixed(2);
  slider.addEventListener('input', (e) => {
    item.strength = parseFloat(e.target.value);
    fidelityLbl.textContent = `Fidelity ${item.strength.toFixed(2)}`;
  });
  fidelityRow.append(fidelityLbl, slider);
  info.append(nameSpan, fidelityRow);

  const removeBtn = document.createElement('button');
  removeBtn.type = 'button';
  removeBtn.className = 'ref-item-remove';
  removeBtn.title = 'Remove subject image';
  removeBtn.textContent = '✕';
  removeBtn.addEventListener('click', () => {
    refState.subjectItems.splice(idx, 1);
    renderSubjectItemsList();
  });

  top.append(thumb, info, removeBtn);

  const selectRow = document.createElement('div');
  selectRow.className = 'ref-item-select-row';
  const roleSelect = createRefSelect(
    [
      ['auto', 'Role: Auto'],
      ['face', 'Role: Face'],
      ['object', 'Role: Pet / Object']
    ],
    item.role,
    (val) => {
      item.role = val;
      refreshCostEstimator();
    }
  );
  const regionSelect = createRefSelect(
    [
      ['auto', 'Pos: Auto'],
      ['left', 'Pos: Left'],
      ['right', 'Pos: Right'],
      ['center', 'Pos: Center'],
      ['top_left', 'Pos: Top-Left'],
      ['top_right', 'Pos: Top-Right'],
      ['full', 'Pos: Full']
    ],
    item.region,
    (val) => { item.region = val; }
  );
  selectRow.append(roleSelect, regionSelect);

  card.append(top, selectRow);
  return card;
}

function renderSubjectItemsList() {
  const count = refState.subjectItems.length;
  const listEl = document.getElementById('subjectItemsList');
  const emptyPrompt = document.getElementById('subjectEmptyPrompt');
  const addMorePrompt = document.getElementById('subjectAddMorePrompt');
  const slotCounter = document.getElementById('subjectSlotCounter');
  const dropzone = document.getElementById('subjectDropzone');
  const clearBtn = document.getElementById('clearSubjectRefBtn');

  if (listEl) {
    listEl.innerHTML = '';
    refState.subjectItems.forEach((item, idx) => listEl.appendChild(buildSubjectItemCard(item, idx)));
    listEl.classList.toggle('hidden', count === 0);
  }
  const maxSubjects = refConfig.max_subject_images;
  emptyPrompt?.classList.toggle('hidden', count > 0);
  addMorePrompt?.classList.toggle('hidden', count === 0 || count >= maxSubjects);
  dropzone?.classList.toggle('hidden', count >= maxSubjects);
  dropzone?.classList.toggle('ref-dropzone-compact', count > 0 && count < maxSubjects);
  if (slotCounter) slotCounter.textContent = `${count}/${maxSubjects}`;

  clearBtn?.classList.toggle('hidden', count === 0);
  updateRefActiveBadge();
}

function setRefBadgeCount(badgeId, count) {
  const badge = document.getElementById(badgeId);
  if (!badge) return;
  if (count <= 0) {
    badge.classList.add('hidden');
    badge.textContent = '0 Active';
    return;
  }
  badge.textContent = `${count} Active`;
  badge.classList.remove('hidden');
}

function updateRefActiveBadge() {
  setRefBadgeCount('styleRefActiveBadge', refState.styleItems.length);
  setRefBadgeCount('subjectRefActiveBadge', refState.subjectItems.length);
  syncStylePresetLock();
  refreshCostEstimator();
}

function getCurrentCostEstimate() {
  return estimateGenerationCost(
    {
      styleCount: refState.styleItems.length,
      styleBlendMode: document.getElementById('styleBlendModeSelect')?.value || refConfig.default_style_blend_mode,
      subjectItems: refState.subjectItems,
      hiresEnabled: Boolean(document.getElementById('hiresEnabledInput')?.checked),
      detailerEnabled: Boolean(document.getElementById('detailerEnabledInput')?.checked),
      batchCount: parseInt(document.getElementById('batchCountSelect')?.value || '1', 10)
    },
    refConfig.cost
  );
}

function refreshCostEstimator() {
  const bar = document.getElementById('refCostBar');
  if (!bar) return;
  const est = getCurrentCostEstimate();
  if (est.totalRefs === 0) {
    bar.classList.add('hidden');
    return;
  }

  bar.classList.remove('hidden');
  const tierEl = document.getElementById('refCostTierBadge');
  if (tierEl) {
    tierEl.textContent = est.tierLabel;
    tierEl.className = `ref-cost-tier tier-${est.tier}`;
  }
  const ramEl = document.getElementById('refCostRamVal');
  if (ramEl) ramEl.textContent = `+${est.extraRamGB.toFixed(1)} GB`;
  const multEl = document.getElementById('refCostMultVal');
  if (multEl) multEl.textContent = `~${est.multiplier.toFixed(2)}x`;
  const slotEl = document.getElementById('refCostSlotVal');
  if (slotEl) slotEl.textContent = `${est.slotCount}-Slot`;
  const channelsEl = document.getElementById('refCostChannels');
  if (channelsEl) channelsEl.textContent = est.channels.join(' • ');
}

function requestCostConfirmation(est) {
  const modal = document.getElementById('costConfirmModal');
  const confirmBtn = document.getElementById('confirmCostModalBtn');
  const cancelBtn = document.getElementById('cancelCostModalBtn');
  const closeBtn = document.getElementById('closeCostModalBtn');
  if (!modal || !confirmBtn) return Promise.resolve(true);

  const ramEl = document.getElementById('costModalRam');
  const multEl = document.getElementById('costModalMult');
  const slotEl = document.getElementById('costModalSlots');
  const breakdownEl = document.getElementById('costModalBreakdown');
  const tipsEl = document.getElementById('costModalTips');

  if (ramEl) ramEl.textContent = `+${est.extraRamGB.toFixed(1)} GB`;
  if (multEl) multEl.textContent = `~${est.multiplier.toFixed(2)}x`;
  if (slotEl) slotEl.textContent = `${est.slotCount}-Slot${est.isMasked ? ' (Masked)' : ''}`;
  if (breakdownEl) {
    breakdownEl.textContent = `Active workload (${est.tierLabel}): ${est.channels.join(' + ')} · Batch x${est.batchCount}.`;
  }
  if (tipsEl) {
    tipsEl.innerHTML = '';
    if (est.tips.length > 0) {
      est.tips.forEach((tip) => {
        const div = document.createElement('div');
        div.className = 'cost-modal-tip-item';
        div.textContent = `💡 ${tip}`;
        tipsEl.appendChild(div);
      });
      tipsEl.classList.remove('hidden');
    } else {
      tipsEl.classList.add('hidden');
    }
  }

  modal.classList.remove('hidden');
  return new Promise((resolve) => {
    const finish = (accepted) => {
      modal.classList.add('hidden');
      confirmBtn.removeEventListener('click', onConfirm);
      cancelBtn?.removeEventListener('click', onCancel);
      closeBtn?.removeEventListener('click', onCancel);
      modal.removeEventListener('click', onBackdrop);
      document.removeEventListener('keydown', onEsc);
      resolve(accepted);
    };
    const onConfirm = () => finish(true);
    const onCancel = () => finish(false);
    const onBackdrop = (ev) => {
      if (ev.target === modal) finish(false);
    };
    const onEsc = (ev) => {
      if (ev.key === 'Escape') finish(false);
    };

    confirmBtn.addEventListener('click', onConfirm);
    cancelBtn?.addEventListener('click', onCancel);
    closeBtn?.addEventListener('click', onCancel);
    modal.addEventListener('click', onBackdrop);
    document.addEventListener('keydown', onEsc);
  });
}

function syncStylePresetLock() {
  const presetSelect = document.getElementById('presetSelect');
  hiresEnabledInput?.addEventListener('change', () => {
    syncCanvasAndDpiSummary();
    refreshCostEstimator();
  });
  detailerEnabledInput?.addEventListener('change', refreshCostEstimator);
  document.getElementById('styleBlendModeSelect')?.addEventListener('change', refreshCostEstimator);
  document.getElementById('batchCountSelect')?.addEventListener('change', refreshCostEstimator);

  const genStyleBtn = document.getElementById('generateStyleFromRefBtn');
  const formGroup = document.getElementById('presetFormGroup') || presetSelect?.closest('.form-group');
  const isLocked = refState.styleItems.length > 0;
  if (genStyleBtn) {
    genStyleBtn.classList.toggle('hidden', !isLocked);
  }
  if (!presetSelect) return;

  presetSelect.disabled = isLocked;
  formGroup?.classList.toggle('preset-group-locked', isLocked);
  if (isLocked) {
    document.querySelectorAll('#presetAccordion .preset-cat-group[open]').forEach(d => {
      d.open = false;
    });
  }
  refreshPresetPreviewText();
}

function refreshPresetPreviewText() {
  const presetSelect = document.getElementById('presetSelect');
  const presetPreview = document.getElementById('presetSuffixPreview');
  const negativePreview = document.getElementById('presetNegativePreview');
  if (!presetSelect || !presetPreview) return;

  const hasStyleRef = refState.styleItems.length > 0;
  if (hasStyleRef) {
    presetPreview.textContent = 'Disabled: Style is extracted directly from your Style Reference Images.';
  } else {
    const selected = state.presets.find(p => p.id === presetSelect.value);
    presetPreview.textContent = (selected && selected.positive_suffix)
      ? `Applied suffix: "${selected.positive_suffix}"`
      : '';
  }

  if (negativePreview) {
    const effective = hasStyleRef
      ? state.presets.find(p => p.id === 'raw_custom')
      : state.presets.find(p => p.id === presetSelect.value);
    negativePreview.textContent = (effective && effective.negative_prompt)
      ? `Applied style negative: "${effective.negative_prompt}"`
      : '';
  }
}

function normalizeImageToJPEGDataURL(file, maxEdge = 1536) {
  return new Promise((resolve, reject) => {
    if (!file.type.startsWith('image/')) {
      reject(new Error('Selected file is not a valid image'));
      return;
    }
    const reader = new FileReader();
    reader.onerror = () => reject(new Error('Failed to read image file'));
    reader.onload = () => {
      const img = new Image();
      img.onerror = () => reject(new Error('Browser could not decode image format'));
      img.onload = () => {
        const scale = Math.min(1, maxEdge / Math.max(img.width, img.height));
        const targetW = Math.max(1, Math.round(img.width * scale));
        const targetH = Math.max(1, Math.round(img.height * scale));
        const canvas = document.createElement('canvas');
        canvas.width = targetW;
        canvas.height = targetH;
        const ctx = canvas.getContext('2d');
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, targetW, targetH);
        ctx.drawImage(img, 0, 0, targetW, targetH);
        resolve(canvas.toDataURL('image/jpeg', 0.92));
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  });
}

export function populateNegativePresets(presets) {
  const select = document.getElementById('negativePresetSelect');
  if (!select) return;
  select.length = 1;
  presets.forEach(p => {
    const opt = document.createElement('option');
    opt.value = p.id;
    opt.textContent = p.name;
    select.appendChild(opt);
  });
  bindNegativePresetActions(presets);
}

function bindNegativePresetActions(presets) {
  const append = document.getElementById('negativePresetAppendBtn');
  const replace = document.getElementById('negativePresetReplaceBtn');
  if (append) append.onclick = () => applyNegativePreset(presets, true);
  if (replace) replace.onclick = () => applyNegativePreset(presets, false);
}

function applyNegativePreset(presets, shouldAppend) {
  const select = document.getElementById('negativePresetSelect');
  const input = document.getElementById('negativePromptInput');
  const selected = presets.find(p => p.id === select.value);
  if (!selected || !input) return;
  input.value = shouldAppend ? mergeNegativeTerms(input.value, selected.negative_prompt) : selected.negative_prompt;
}

function mergeNegativeTerms(current, addition) {
  const terms = [current, addition].join(',').split(',').map(t => t.trim()).filter(Boolean);
  return [...new Set(terms)].join(', ');
}

export function populateLoras(loras) {
  loadedLoras = Array.isArray(loras) ? loras : [];
  const select = document.getElementById('loraSelect');
  if (!select) return;
  const prev = select.value || 'auto';
  select.length = 2;
  loadedLoras.forEach(item => {
    const opt = document.createElement('option');
    opt.value = item.id;
    opt.textContent = `${item.name} (${item.size_mb.toFixed(0)} MB)`;
    select.appendChild(opt);
  });
  if ([...select.options].some(o => o.value === prev)) {
    select.value = prev;
  }
  syncLoraWeightControl();
}

function syncLoraWeightControl() {
  const select = document.getElementById('loraSelect');
  const input = document.getElementById('loraWeightInput');
  const valEl = document.getElementById('loraWeightVal');
  if (!select || !input || !valEl) return;

  const row = input.closest('.slider-row');
  const choice = select.value;
  if (choice === 'auto' || choice === 'none') {
    input.disabled = true;
    row?.classList.add('control-dimmed');
    valEl.textContent = choice === 'auto' ? 'Auto' : 'Off';
    return;
  }

  input.disabled = false;
  row?.classList.remove('control-dimmed');
  const matched = loadedLoras.find(item => item.id === choice);
  if (matched && matched.default_weight > 0) {
    input.value = matched.default_weight.toFixed(2);
  }
  valEl.textContent = parseFloat(input.value).toFixed(2);
}

function syncToggleGroup(checkboxEl, controls) {
  if (!checkboxEl) return;
  const apply = () => {
    const enabled = Boolean(checkboxEl.checked);
    controls.forEach(ctrl => {
      if (!ctrl) return;
      ctrl.disabled = !enabled;
      const wrapper = ctrl.closest('.slider-row, .form-group');
      wrapper?.classList.toggle('control-dimmed', !enabled);
    });
  };
  checkboxEl.addEventListener('change', apply);
  apply();
}

export function populatePresets(presets) {
  const accordion = document.getElementById('presetAccordion');
  const hiddenInput = document.getElementById('presetSelect');
  const selectedName = document.getElementById('presetSelectedName');
  if (!accordion || !hiddenInput) return;

  const list = Array.isArray(presets) ? presets : [];
  const prevId = hiddenInput.value;
  accordion.innerHTML = '';

  if (list.length === 0) {
    hiddenInput.value = '';
    if (selectedName) selectedName.textContent = 'No presets found';
    refreshPresetPreviewText();
    return;
  }

  const groups = groupPresetsByCategory(list);
  groups.forEach((group, idx) => {
    accordion.appendChild(buildPresetCategoryGroup(group.category, group.items, idx, accordion));
  });

  const initialId = list.some(p => p.id === prevId) ? prevId : list[0].id;
  selectPresetById(initialId);
}

function groupPresetsByCategory(presets) {
  const order = [];
  const buckets = new Map();
  presets.forEach(p => {
    const cat = (p.category || 'General').trim() || 'General';
    if (!buckets.has(cat)) {
      buckets.set(cat, []);
      order.push(cat);
    }
    buckets.get(cat).push(p);
  });
  return order.map(category => ({ category, items: buckets.get(category) }));
}

function buildPresetCategoryGroup(category, items, idx, accordion) {
  const details = document.createElement('details');
  details.className = 'preset-cat-group';
  details.dataset.tone = String(idx % 6);

  const summary = document.createElement('summary');
  summary.className = 'preset-cat-summary';

  const titleSpan = document.createElement('span');
  titleSpan.textContent = category;

  const metaSpan = document.createElement('span');
  metaSpan.className = 'preset-cat-meta';
  const countBadge = document.createElement('span');
  countBadge.className = 'preset-cat-count';
  countBadge.textContent = String(items.length);
  const chevron = document.createElement('span');
  chevron.className = 'preset-cat-chevron';
  chevron.textContent = '▸';
  metaSpan.append(countBadge, chevron);

  summary.append(titleSpan, metaSpan);
  details.appendChild(summary);

  const itemsWrap = document.createElement('div');
  itemsWrap.className = 'preset-cat-items';
  items.forEach(p => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'preset-item-btn';
    btn.dataset.presetId = p.id;
    btn.textContent = p.name;
    btn.addEventListener('click', () => selectPresetById(p.id));
    itemsWrap.appendChild(btn);
  });
  details.appendChild(itemsWrap);

  details.addEventListener('toggle', () => {
    if (!details.open) return;
    accordion.querySelectorAll('.preset-cat-group[open]').forEach(other => {
      if (other !== details) other.open = false;
    });
  });

  return details;
}

export function selectPresetById(presetId) {
  const hiddenInput = document.getElementById('presetSelect');
  const selectedName = document.getElementById('presetSelectedName');
  const accordion = document.getElementById('presetAccordion');
  if (!hiddenInput || !state.presets || state.presets.length === 0) return;

  const chosen = state.presets.find(p => p.id === presetId) || state.presets[0];
  hiddenInput.value = chosen.id;
  if (selectedName) {
    selectedName.textContent = chosen.name;
  }

  if (accordion) {
    accordion.querySelectorAll('.preset-cat-group').forEach(grp => grp.classList.remove('has-active'));
    accordion.querySelectorAll('.preset-item-btn').forEach(btn => {
      const isMatch = btn.dataset.presetId === chosen.id;
      btn.classList.toggle('active', isMatch);
      if (isMatch) {
        btn.closest('.preset-cat-group')?.classList.add('has-active');
      }
    });
  }
  refreshPresetPreviewText();
}
