import { editArtStream, fetchEditConfig, fetchEditHistory, uploadEditImage } from './api.js?v=27';
import { state } from './state.js?v=27';

let activeEditImage = null;
let activeHistory = [];
let brushMode = 'brush';
let isDrawing = false;
let lastPoint = null;
let maskUndoStack = [];
let onEditCompleteCallback = null;
let showToastFn = () => {};

export function initImageEditor(showToast, onEditComplete) {
  showToastFn = showToast || (() => {});
  onEditCompleteCallback = onEditComplete || null;

  const brushBtn = document.getElementById('editToolBrush');
  const objEraseBtn = document.getElementById('editToolObjectErase');
  const eraseBtn = document.getElementById('editToolErase');
  const undoBtn = document.getElementById('editMaskUndoBtn');
  const invertBtn = document.getElementById('editMaskInvertBtn');
  const clearBtn = document.getElementById('editMaskClearBtn');
  const brushSlider = document.getElementById('editBrushSizeInput');
  const brushVal = document.getElementById('editBrushSizeVal');
  const denoiseSlider = document.getElementById('editDenoiseSlider');
  const denoiseVal = document.getElementById('editDenoiseVal');
  const modeSelect = document.getElementById('editModeSelect');
  const inpaintAreaGroup = document.getElementById('editInpaintAreaGroup');
  const controlNetGroup = document.getElementById('editControlNetGroup');
  const denoiseGroup = document.getElementById('editDenoiseGroup');
  const cnScaleSlider = document.getElementById('editControlNetScaleSlider');
  const cnScaleVal = document.getElementById('editControlNetScaleVal');
  const cnEndSlider = document.getElementById('editControlNetEndSlider');
  const cnEndVal = document.getElementById('editControlNetEndVal');
  const applyBtn = document.getElementById('applyEditBtn');
  const uploadInput = document.getElementById('editUploadSketchInput');
  const emptyUploadBtn = document.getElementById('editEmptyUploadBtn');
  const toolbarUploadBtn = document.getElementById('editUploadSketchBtn');

  emptyUploadBtn?.addEventListener('click', () => uploadInput?.click());
  toolbarUploadBtn?.addEventListener('click', () => uploadInput?.click());
  uploadInput?.addEventListener('change', handleSketchFileSelected);

  cnScaleSlider?.addEventListener('input', () => {
    if (cnScaleVal) cnScaleVal.textContent = Number(cnScaleSlider.value).toFixed(2);
  });
  cnEndSlider?.addEventListener('input', () => {
    if (cnEndVal) cnEndVal.textContent = Number(cnEndSlider.value).toFixed(2);
  });

  populateControlNetConfig();

  brushBtn?.addEventListener('click', () => {
    setBrushTool('brush');
    if (modeSelect && modeSelect.value !== 'inpaint') {
      modeSelect.value = 'inpaint';
      modeSelect.dispatchEvent(new Event('change'));
    }
  });
  objEraseBtn?.addEventListener('click', () => {
    setBrushTool('object_erase');
    if (modeSelect && modeSelect.value !== 'erase_object') {
      modeSelect.value = 'erase_object';
      modeSelect.dispatchEvent(new Event('change'));
    }
  });
  eraseBtn?.addEventListener('click', () => setBrushTool('erase'));
  undoBtn?.addEventListener('click', undoMaskStroke);
  invertBtn?.addEventListener('click', invertMask);
  clearBtn?.addEventListener('click', clearMaskCanvas);

  brushSlider?.addEventListener('input', () => {
    if (brushVal) brushVal.textContent = brushSlider.value;
  });

  denoiseSlider?.addEventListener('input', () => {
    if (denoiseVal) denoiseVal.textContent = Number(denoiseSlider.value).toFixed(2);
  });

  document.querySelectorAll('.edit-denoise-preset').forEach(btn => {
    btn.addEventListener('click', () => {
      const val = btn.dataset.denoise || '0.65';
      if (denoiseSlider) denoiseSlider.value = val;
      if (denoiseVal) denoiseVal.textContent = Number(val).toFixed(2);
    });
  });

  modeSelect?.addEventListener('change', () => {
    const mode = modeSelect.value;
    const usesMask = mode === 'inpaint' || mode === 'erase_object';
    const isControlNet = mode === 'controlnet';
    inpaintAreaGroup?.classList.toggle('hidden', !usesMask);
    document.getElementById('editMaskCanvas')?.classList.toggle('hidden', !usesMask);
    controlNetGroup?.classList.toggle('hidden', !isControlNet);
    denoiseGroup?.classList.toggle('hidden', isControlNet);

    const promptEl = document.getElementById('editPromptInput');
    if (mode === 'erase_object') {
      if (denoiseSlider) denoiseSlider.value = '0.85';
      if (denoiseVal) denoiseVal.textContent = '0.85';
      if (promptEl) promptEl.placeholder = 'Optional: describe background behind removed object (leave empty for auto-fill)...';
    } else if (isControlNet) {
      if (promptEl) promptEl.placeholder = 'Describe the inked artwork & trigger word (e.g., comic_ink_style, finished black and white ink comic art, dramatic crosshatching)...';
    } else if (promptEl) {
      promptEl.placeholder = 'Describe what should appear or change (e.g., curly hair updo, ornate steel battleaxe, soft bokeh background)...';
    }
  });

  bindCanvasDrawing();
  applyBtn?.addEventListener('click', handleApplyEdit);
}

async function populateControlNetConfig() {
  const select = document.getElementById('editControlNetModelSelect');
  if (!select) return;
  try {
    const cfg = await fetchEditConfig();
    const models = cfg?.models || [];
    select.innerHTML = '';
    models.forEach(m => {
      const opt = document.createElement('option');
      opt.value = m.id;
      opt.textContent = m.label || m.id;
      select.appendChild(opt);
    });
    const scaleSlider = document.getElementById('editControlNetScaleSlider');
    const scaleVal = document.getElementById('editControlNetScaleVal');
    if (cfg?.default_scale && scaleSlider) {
      scaleSlider.value = String(cfg.default_scale);
      if (scaleVal) scaleVal.textContent = Number(cfg.default_scale).toFixed(2);
    }
    const endSlider = document.getElementById('editControlNetEndSlider');
    const endVal = document.getElementById('editControlNetEndVal');
    if (cfg?.default_end && endSlider) {
      endSlider.value = String(cfg.default_end);
      if (endVal) endVal.textContent = Number(cfg.default_end).toFixed(2);
    }
  } catch (err) {
    console.warn('ControlNet config load failed:', err);
  }
}

async function handleSketchFileSelected(e) {
  const file = e.target?.files?.[0];
  if (!file) return;
  e.target.value = '';
  const reader = new FileReader();
  reader.onload = async () => {
    try {
      const uploaded = await uploadEditImage(reader.result, file.name);
      await loadImageIntoEditor(uploaded);
      showToastFn(`Loaded sketch: ${file.name}`, 'success', 4000);
      if (onEditCompleteCallback) await onEditCompleteCallback(uploaded);
    } catch (err) {
      showToastFn(err.message || 'Failed to upload sketch', 'error', 6000);
    }
  };
  reader.readAsDataURL(file);
}

export async function loadImageIntoEditor(img) {
  if (!img || !img.filename) return;
  activeEditImage = img;

  document.getElementById('emptyEditState')?.classList.add('hidden');
  document.getElementById('editWorkspace')?.classList.remove('hidden');

  const baseImg = document.getElementById('editBaseImg');
  const activeFileEl = document.getElementById('editActiveFilename');
  if (activeFileEl) activeFileEl.textContent = img.filename;

  if (baseImg) {
    baseImg.onload = () => {
      syncCanvasToImage(baseImg);
      clearMaskCanvas();
    };
    baseImg.src = img.url;
  }

  try {
    activeHistory = await fetchEditHistory(img.filename);
  } catch {
    activeHistory = [img];
  }
  renderEditHistoryStrip();
}

function syncCanvasToImage(baseImg) {
  const canvas = document.getElementById('editMaskCanvas');
  if (!canvas || !baseImg.naturalWidth || !baseImg.naturalHeight) return;
  canvas.width = baseImg.naturalWidth;
  canvas.height = baseImg.naturalHeight;
}

function setBrushTool(mode) {
  brushMode = mode === 'erase' ? 'erase' : 'brush';
  document.getElementById('editToolBrush')?.classList.toggle('active', mode === 'brush');
  document.getElementById('editToolObjectErase')?.classList.toggle('active', mode === 'object_erase');
  document.getElementById('editToolErase')?.classList.toggle('active', mode === 'erase');
}

function pushMaskSnapshot() {
  const canvas = document.getElementById('editMaskCanvas');
  if (!canvas || !canvas.width || !canvas.height) return;
  const ctx = canvas.getContext('2d');
  maskUndoStack.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
  if (maskUndoStack.length > 20) maskUndoStack.shift();
}

function undoMaskStroke() {
  const canvas = document.getElementById('editMaskCanvas');
  const snap = maskUndoStack.pop();
  if (!canvas || !snap) return;
  canvas.getContext('2d').putImageData(snap, 0, 0);
}

function clearMaskCanvas() {
  const canvas = document.getElementById('editMaskCanvas');
  if (!canvas) return;
  maskUndoStack = [];
  canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
}

function invertMask() {
  const canvas = document.getElementById('editMaskCanvas');
  if (!canvas || !canvas.width || !canvas.height) return;
  pushMaskSnapshot();
  const ctx = canvas.getContext('2d');
  const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const d = imgData.data;
  for (let i = 0; i < d.length; i += 4) {
    const isPainted = d[i + 3] > 20;
    if (isPainted) {
      d[i + 3] = 0;
    } else {
      d[i] = 239;
      d[i + 1] = 68;
      d[i + 2] = 68;
      d[i + 3] = 150;
    }
  }
  ctx.putImageData(imgData, 0, 0);
}

function bindCanvasDrawing() {
  const canvas = document.getElementById('editMaskCanvas');
  if (!canvas) return;

  const getCoords = (e) => {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / Math.max(1, rect.width);
    const scaleY = canvas.height / Math.max(1, rect.height);
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
      scale: Math.max(scaleX, scaleY)
    };
  };

  const drawSegment = (from, to) => {
    const ctx = canvas.getContext('2d');
    const sliderVal = Number(document.getElementById('editBrushSizeInput')?.value || 36);
    const width = sliderVal * to.scale;
    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.lineWidth = width;
    const isErase = brushMode === 'erase';
    ctx.globalCompositeOperation = isErase ? 'destination-out' : 'source-over';
    const color = isErase ? 'rgba(0,0,0,1)' : 'rgba(239, 68, 68, 0.58)';
    ctx.strokeStyle = color;
    ctx.fillStyle = color;

    if (Math.hypot(to.x - from.x, to.y - from.y) < 0.5) {
      ctx.beginPath();
      ctx.arc(from.x, from.y, width / 2, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.beginPath();
      ctx.moveTo(from.x, from.y);
      ctx.lineTo(to.x, to.y);
      ctx.stroke();
    }
    ctx.restore();
  };

  const updateBrushCursor = (e) => {
    const cursor = document.getElementById('editBrushCursor');
    if (!cursor) return;
    const rect = canvas.getBoundingClientRect();
    const size = Number(document.getElementById('editBrushSizeInput')?.value || 36);
    cursor.style.width = `${size}px`;
    cursor.style.height = `${size}px`;
    cursor.style.left = `${e.clientX - rect.left}px`;
    cursor.style.top = `${e.clientY - rect.top}px`;
    cursor.classList.toggle('erase-mode', brushMode === 'erase');
    cursor.classList.remove('hidden');
  };

  canvas.addEventListener('pointerenter', updateBrushCursor);
  canvas.addEventListener('pointerleave', () => {
    document.getElementById('editBrushCursor')?.classList.add('hidden');
  });

  canvas.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    pushMaskSnapshot();
    isDrawing = true;
    canvas.setPointerCapture(e.pointerId);
    lastPoint = getCoords(e);
    drawSegment(lastPoint, lastPoint);
    updateBrushCursor(e);
  });

  canvas.addEventListener('pointermove', (e) => {
    updateBrushCursor(e);
    if (!isDrawing || !lastPoint) return;
    const pt = getCoords(e);
    drawSegment(lastPoint, pt);
    lastPoint = pt;
  });

  const stopDrawing = () => {
    isDrawing = false;
    lastPoint = null;
  };
  canvas.addEventListener('pointerup', stopDrawing);
  canvas.addEventListener('pointercancel', stopDrawing);
}

function exportBinaryMaskDataURL() {
  const canvas = document.getElementById('editMaskCanvas');
  if (!canvas || !canvas.width || !canvas.height) return '';

  const srcCtx = canvas.getContext('2d');
  const srcData = srcCtx.getImageData(0, 0, canvas.width, canvas.height).data;
  const outCanvas = document.createElement('canvas');
  outCanvas.width = canvas.width;
  outCanvas.height = canvas.height;
  const outCtx = outCanvas.getContext('2d');
  const outImg = outCtx.createImageData(canvas.width, canvas.height);
  const dst = outImg.data;

  let hasPainted = false;
  for (let i = 0; i < srcData.length; i += 4) {
    const val = srcData[i + 3] > 16 ? 255 : 0;
    if (val === 255) hasPainted = true;
    dst[i] = val;
    dst[i + 1] = val;
    dst[i + 2] = val;
    dst[i + 3] = 255;
  }
  if (!hasPainted) return '';
  outCtx.putImageData(outImg, 0, 0);
  return outCanvas.toDataURL('image/png');
}

function renderEditHistoryStrip() {
  const strip = document.getElementById('editHistoryStrip');
  if (!strip) return;
  strip.innerHTML = '';

  activeHistory.forEach((ver, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    const isCurrent = activeEditImage && ver.filename === activeEditImage.filename;
    btn.className = `edit-version-chip ${isCurrent ? 'active' : ''}`;
    const label = idx === 0 ? 'Original' : `Edit #${idx}`;
    btn.title = `Switch base image to ${ver.filename}`;
    btn.innerHTML = `<img src="${ver.url}" alt="${label}"><span>${label}</span>`;
    btn.addEventListener('click', () => {
      loadImageIntoEditor(ver);
      showToastFn(`Switched edit base to ${label}`, 'info', 3000);
    });
    strip.appendChild(btn);
  });
}

async function handleApplyEdit() {
  if (!state.status || !state.status.ready) {
    showToastFn('Please load a model first before editing images', 'warning', 4000);
    return;
  }
  if (!activeEditImage?.filename) {
    showToastFn('Select an image to edit first', 'error', 4000);
    return;
  }
  const mode = document.getElementById('editModeSelect')?.value || 'inpaint';
  const prompt = (document.getElementById('editPromptInput')?.value || '').trim();
  if (!prompt && mode !== 'erase_object') {
    showToastFn('Please enter an edit instruction prompt', 'error', 5000);
    return;
  }

  const usesMask = mode === 'inpaint' || mode === 'erase_object';
  const maskDataURL = usesMask ? exportBinaryMaskDataURL() : '';
  if (usesMask && !maskDataURL) {
    showToastFn('Paint the area on the image first, or switch to Full Img2Img mode', 'error', 6000);
    return;
  }

  const applyBtn = document.getElementById('applyEditBtn');
  const overlay = document.getElementById('editProgressOverlay');
  const progText = document.getElementById('editProgressText');
  const progFill = document.getElementById('editProgressFill');
  if (applyBtn) applyBtn.disabled = true;
  overlay?.classList.remove('hidden');
  if (progFill) progFill.style.width = '5%';
  if (progText) progText.textContent = 'Preparing edit...';

  const payload = {
    source_filename: activeEditImage.filename,
    preset_id: document.getElementById('presetSelect')?.value || 'raw_custom',
    lora_id: document.getElementById('loraSelect')?.value || 'none',
    lora_weight: Number(document.getElementById('loraWeightInput')?.value || 0.7),
    prompt,
    negative_prompt: (document.getElementById('editNegativeInput')?.value || '').trim(),
    mode,
    inpaint_area: document.getElementById('editInpaintAreaSelect')?.value || 'only_masked',
    denoise: Number(document.getElementById('editDenoiseSlider')?.value || 0.65),
    steps: Number(document.getElementById('editStepsInput')?.value || 24),
    cfg_scale: Number(document.getElementById('editCfgInput')?.value || 6.5),
    mask_data_url: maskDataURL,
    controlnet_model_id: document.getElementById('editControlNetModelSelect')?.value || '',
    controlnet_preprocessor: document.getElementById('editControlNetPreprocSelect')?.value || 'sketch_invert',
    controlnet_scale: Number(document.getElementById('editControlNetScaleSlider')?.value || 0.75),
    controlnet_end: Number(document.getElementById('editControlNetEndSlider')?.value || 0.85),
    seed: -1
  };

  try {
    await editArtStream(
      payload,
      (prog) => {
        if (progFill) progFill.style.width = `${Math.max(5, prog.percentage || 0)}%`;
        if (progText) progText.textContent = prog.stage_message || `Step ${prog.step || 0}/${prog.total_steps || 0}`;
      },
      async (editedImg, data) => {
        if (editedImg) {
          activeEditImage = editedImg;
          activeHistory = data?.history || [...activeHistory, editedImg];
          await loadImageIntoEditor(editedImg);
          showToastFn(`Saved new edit version: ${editedImg.filename.split('/').pop()}`, 'success', 5000);
          if (onEditCompleteCallback) await onEditCompleteCallback(editedImg);
        }
      },
      (errMsg) => {
        showToastFn(errMsg || 'Image edit failed', 'error', 10000);
      }
    );
  } catch (err) {
    showToastFn(err.message || 'Image edit request failed', 'error', 10000);
  } finally {
    if (applyBtn) applyBtn.disabled = !(state.status && state.status.ready);
    overlay?.classList.add('hidden');
  }
}
