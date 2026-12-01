import { generateArtStream } from './api.js?v=16';
import { state } from './state.js?v=16';
import { focusModelPanel } from './model_manager.js?v=16';

let loadedLoras = [];

const refState = {
  styleDataURL: '',
  subjectDataURL: ''
};

export function initGenerator(onStart, onProgress, onSuccess, onError) {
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

  presetSelect.addEventListener('change', () => {
    refreshPresetPreviewText();
  });

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    if (state.isGenerating) return;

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
  if (!presetSelect) return;

  const isLocked = Boolean(refState.styleDataURL);
  presetSelect.disabled = isLocked;
  presetSelect.closest('.form-group')?.classList.toggle('preset-group-locked', isLocked);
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
  const select = document.getElementById('presetSelect');
  select.innerHTML = '';
  presets.forEach(p => {
    const opt = document.createElement('option');
    opt.value = p.id;
    opt.textContent = p.name;
    select.appendChild(opt);
  });

  if (presets.length > 0) {
    refreshPresetPreviewText();
  }
}
