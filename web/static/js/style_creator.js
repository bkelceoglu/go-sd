import { saveStylePreset } from './api.js?v=21';

let onStyleSavedCallback = null;
let notifyCallback = null;

export function initStyleCreator(onStyleSaved, showToastFn) {
  onStyleSavedCallback = onStyleSaved || null;
  notifyCallback = showToastFn || null;

  const modal = document.getElementById('styleCreatorModal');
  const closeBtn = document.getElementById('closeStyleModalBtn');
  const cancelBtn = document.getElementById('cancelStyleModalBtn');
  const form = document.getElementById('styleCreatorForm');
  if (!modal || !form) return;

  const closeModal = () => modal.classList.add('hidden');
  closeBtn?.addEventListener('click', closeModal);
  cancelBtn?.addEventListener('click', closeModal);
  modal.addEventListener('click', (e) => {
    if (e.target === modal) closeModal();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !modal.classList.contains('hidden')) {
      closeModal();
    }
  });

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    await handleSaveSubmit(closeModal);
  });
}

export function openStyleCreatorModal(imageDataURL, analysis) {
  const modal = document.getElementById('styleCreatorModal');
  const previewImg = document.getElementById('styleModalPreviewImg');
  const traitsEl = document.getElementById('styleDetectedTraits');
  const nameInput = document.getElementById('newStyleNameInput');
  const idInput = document.getElementById('newStyleIdInput');
  const posInput = document.getElementById('newStylePositiveInput');
  const negInput = document.getElementById('newStyleNegativeInput');
  if (!modal) return;

  if (previewImg) previewImg.src = imageDataURL || '';
  if (nameInput) nameInput.value = analysis?.name || '';
  if (idInput) idInput.value = analysis?.id || '';
  if (posInput) posInput.value = analysis?.positive_suffix || '';
  if (negInput) negInput.value = analysis?.negative_prompt || '';

  if (traitsEl) {
    traitsEl.innerHTML = '';
    (analysis?.detected_traits || []).forEach((trait) => {
      const pill = document.createElement('span');
      pill.className = 'style-trait-pill';
      pill.textContent = `${trait.category}: ${trait.label}`;
      traitsEl.appendChild(pill);
    });
  }

  modal.classList.remove('hidden');
  nameInput?.focus();
}

async function handleSaveSubmit(closeModal) {
  const saveBtn = document.getElementById('saveStyleBtn');
  const spinner = document.getElementById('saveStyleSpinner');
  const btnText = document.getElementById('saveStyleBtnText');
  const payload = {
    id: document.getElementById('newStyleIdInput')?.value.trim() || '',
    name: document.getElementById('newStyleNameInput')?.value.trim() || '',
    positive_suffix: document.getElementById('newStylePositiveInput')?.value.trim() || '',
    negative_prompt: document.getElementById('newStyleNegativeInput')?.value.trim() || ''
  };

  if (saveBtn) saveBtn.disabled = true;
  spinner?.classList.remove('hidden');
  if (btnText) btnText.textContent = 'Saving...';

  try {
    const saved = await saveStylePreset(payload);
    closeModal();
    if (onStyleSavedCallback) {
      await onStyleSavedCallback(saved);
    }
  } catch (err) {
    if (notifyCallback) {
      notifyCallback(err.message || 'Could not save custom style', 'error', 10000);
    }
  } finally {
    if (saveBtn) saveBtn.disabled = false;
    spinner?.classList.add('hidden');
    if (btnText) btnText.textContent = '💾 Save Style';
  }
}
