import { generateArtStream } from './api.js?v=15';
import { state } from './state.js?v=15';
import { focusModelPanel } from './model_manager.js?v=15';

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
    batch_count: parseInt(document.getElementById('batchCountSelect').value, 10)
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
  if (!presetSelect || !presetPreview) return;

  if (refState.styleDataURL) {
    presetPreview.textContent = 'Disabled: Style is extracted directly from your Style Reference Image.';
    return;
  }
  const selected = state.presets.find(p => p.id === presetSelect.value);
  presetPreview.textContent = (selected && selected.positive_suffix)
    ? `Applied suffix: "${selected.positive_suffix}"`
    : '';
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
