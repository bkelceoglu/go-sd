import { generateArtStream } from './api.js?v=21';
import { state } from './state.js?v=21';
import { focusModelPanel } from './model_manager.js?v=21';

let loadedLoras = [];

const refState = {
  styleDataURL: '',
  subjectDataURL: ''
};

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
  const dimButtons = document.querySelectorAll('.dim-btn');
  const widthInput = document.getElementById('widthInput');
  const heightInput = document.getElementById('heightInput');
  const genBtn = document.getElementById('generateBtn');
  const genSpinner = document.getElementById('genSpinner');
  const genBtnText = document.getElementById('genBtnText');

  const switchGeneratorTab = initGeneratorTabs();

  initReferenceSlot({
    slotKey: 'styleDataURL',
    dropzoneId: 'styleDropzone',
    fileInputId: 'styleFileInput',
    emptyId: 'styleEmptyPrompt',
    previewBoxId: 'stylePreviewBox',
    previewImgId: 'styleRefPreviewImg',
    filenameId: 'styleRefFilename',
    clearBtnId: 'clearStyleRefBtn',
    sliderWrapId: 'styleStrengthWrap',
    sliderId: 'styleStrengthInput',
    sliderValId: 'styleStrengthVal',
    onError
  });

  initReferenceSlot({
    slotKey: 'subjectDataURL',
    dropzoneId: 'subjectDropzone',
    fileInputId: 'subjectFileInput',
    emptyId: 'subjectEmptyPrompt',
    previewBoxId: 'subjectPreviewBox',
    previewImgId: 'subjectRefPreviewImg',
    filenameId: 'subjectRefFilename',
    clearBtnId: 'clearSubjectRefBtn',
    sliderWrapId: 'subjectStrengthWrap',
    sliderId: 'subjectStrengthInput',
    sliderValId: 'subjectStrengthVal',
    onError
  });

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

  const genStyleBtn = document.getElementById('generateStyleFromRefBtn');
  const analyzeSpinner = document.getElementById('analyzeStyleSpinner');
  const analyzeBtnText = document.getElementById('analyzeStyleBtnText');
  genStyleBtn?.addEventListener('click', async () => {
    if (!refState.styleDataURL || !onAnalyzeStyle) return;
    genStyleBtn.disabled = true;
    analyzeSpinner?.classList.remove('hidden');
    if (analyzeBtnText) analyzeBtnText.textContent = 'Analyzing Style...';
    try {
      await onAnalyzeStyle(refState.styleDataURL);
    } finally {
      genStyleBtn.disabled = false;
      analyzeSpinner?.classList.add('hidden');
      if (analyzeBtnText) analyzeBtnText.textContent = '✨ Generate Style';
    }
  });

  randomSeedBtn.addEventListener('click', () => {
    seedInput.value = Math.floor(Math.random() * 2147483647);
  });

  dimButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      dimButtons.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      widthInput.value = btn.dataset.w;
      heightInput.value = btn.dataset.h;
    });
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
  const hasStyleRef = Boolean(refState.styleDataURL);
  const payload = {
    prompt: document.getElementById('promptInput').value.trim(),
    negative_prompt: document.getElementById('negativePromptInput').value.trim(),
    preset_id: hasStyleRef ? 'raw_custom' : presetSelect.value,
    width: parseInt(widthInput.value, 10),
    height: parseInt(heightInput.value, 10),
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

  if (refState.styleDataURL) {
    payload.style_image_data = refState.styleDataURL;
    payload.style_strength = parseFloat(document.getElementById('styleStrengthInput').value);
  }
  if (refState.subjectDataURL) {
    payload.subject_image_data = refState.subjectDataURL;
    payload.subject_strength = parseFloat(document.getElementById('subjectStrengthInput').value);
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

function initReferenceSlot(cfg) {
  const dropzone = document.getElementById(cfg.dropzoneId);
  const fileInput = document.getElementById(cfg.fileInputId);
  const emptyEl = document.getElementById(cfg.emptyId);
  const previewBox = document.getElementById(cfg.previewBoxId);
  const previewImg = document.getElementById(cfg.previewImgId);
  const filenameEl = document.getElementById(cfg.filenameId);
  const clearBtn = document.getElementById(cfg.clearBtnId);
  const sliderWrap = document.getElementById(cfg.sliderWrapId);
  const slider = document.getElementById(cfg.sliderId);
  const sliderVal = document.getElementById(cfg.sliderValId);

  if (!dropzone || !fileInput) return;

  slider?.addEventListener('input', (e) => {
    if (sliderVal) sliderVal.textContent = parseFloat(e.target.value).toFixed(2);
  });

  dropzone.addEventListener('click', () => fileInput.click());
  dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
  });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
  dropzone.addEventListener('drop', async (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    const file = e.dataTransfer?.files?.[0];
    if (file) await applySelectedFile(file);
  });

  fileInput.addEventListener('change', async () => {
    const file = fileInput.files?.[0];
    if (file) await applySelectedFile(file);
  });

  clearBtn?.addEventListener('click', (e) => {
    e.stopPropagation();
    refState[cfg.slotKey] = '';
    fileInput.value = '';
    previewImg.src = '';
    filenameEl.textContent = '';
    emptyEl?.classList.remove('hidden');
    previewBox?.classList.add('hidden');
    clearBtn.classList.add('hidden');
    sliderWrap?.classList.add('hidden');
    updateRefActiveBadge();
  });

  async function applySelectedFile(file) {
    try {
      const normalized = await normalizeImageToJPEGDataURL(file, 1536);
      refState[cfg.slotKey] = normalized;
      previewImg.src = normalized;
      filenameEl.textContent = file.name;
      emptyEl?.classList.add('hidden');
      previewBox?.classList.remove('hidden');
      clearBtn?.classList.remove('hidden');
      sliderWrap?.classList.remove('hidden');
      updateRefActiveBadge();
    } catch (err) {
      if (cfg.onError) cfg.onError(err.message || 'Could not load reference image');
    }
  }
}

function updateRefActiveBadge() {
  const badge = document.getElementById('refActiveBadge');
  const count = (refState.styleDataURL ? 1 : 0) + (refState.subjectDataURL ? 1 : 0);
  if (badge) {
    if (count === 0) {
      badge.classList.add('hidden');
    } else {
      badge.textContent = `${count} Active`;
      badge.classList.remove('hidden');
    }
  }
  syncStylePresetLock();
}

function syncStylePresetLock() {
  const presetSelect = document.getElementById('presetSelect');
  const genStyleBtn = document.getElementById('generateStyleFromRefBtn');
  const formGroup = document.getElementById('presetFormGroup') || presetSelect?.closest('.form-group');
  const isLocked = Boolean(refState.styleDataURL);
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

  if (refState.styleDataURL) {
    presetPreview.textContent = 'Disabled: Style is extracted directly from your Style Reference Image.';
  } else {
    const selected = state.presets.find(p => p.id === presetSelect.value);
    presetPreview.textContent = (selected && selected.positive_suffix)
      ? `Applied suffix: "${selected.positive_suffix}"`
      : '';
  }

  if (negativePreview) {
    const effective = refState.styleDataURL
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
