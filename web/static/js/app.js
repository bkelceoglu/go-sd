import { fetchStatus, fetchPresets, fetchReferenceConfig, fetchNegativePresets, fetchLoras, fetchGallery, deleteGalleryImages, analyzeStyleFromImage } from './api.js?v=27';
import { state, clearSelection } from './state.js?v=27';
import { initGenerator, populatePresets, populateNegativePresets, populateLoras, selectPresetById, applyReferenceConfig } from './generator.js?v=26';
import { initGallery, switchCenterTab, renderSession, renderGallery, createLiveCard, updateLiveProgress, removeLiveCard } from './gallery.js?v=27';
import { initImageEditor, loadImageIntoEditor } from './image_editor.js?v=27';
import { initExporter, openExportModal } from './exporter.js?v=21';
import { initStyleCreator, openStyleCreatorModal } from './style_creator.js?v=21';
import { initLightbox, openLightbox } from './lightbox.js?v=27';
import { initModelManager, updateModelUI, populateModelsDropdown, refreshModelsList } from './model_manager.js?v=27';
import { initCivitaiManager, onCivitaiTabActivated } from './civitai_manager.js?v=21';
import { initWorkspaceLayout } from './layout.js?v=21';

function bootStudio() {
  console.log('[GO-SD] Initializing studio components...');
  initUIComponents();
  loadInitialData();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bootStudio);
} else {
  bootStudio();
}

async function refreshGalleryFromDisk() {
  const galleryItems = await fetchGallery();
  state.gallery = galleryItems || [];
  state.galleryLoaded = true;
  renderGallery(state.gallery, (img) => openLightbox(img));
}

function initUIComponents() {
  initWorkspaceLayout();

  const handleImagesDeletion = async (filenames) => {
    try {
      const res = await deleteGalleryImages(filenames);
      const deletedSet = new Set(filenames);
      state.sessionImages = state.sessionImages.filter(img => !deletedSet.has(img.filename));
      clearSelection();
      renderSession(state.sessionImages, (img) => openLightbox(img));

      if (state.galleryLoaded || state.activeCenterTab === 'gallery') {
        await refreshGalleryFromDisk();
      }
      showToast(`${res.deleted_count || filenames.length} artwork(s) deleted.`, 'info', 5000);
    } catch (err) {
      console.error('Delete error:', err);
      showToast(err.message || 'Failed to delete images', 'error', 10000);
    }
  };

  initCivitaiManager(
    showToast,
    () => refreshModelsList(),
    () => fetchLoras().then(populateLoras).catch(() => {})
  );

  initModelManager(
    (updatedStatus) => {
      state.status = updatedStatus;
    },
    showToast,
    () => fetchLoras().then(populateLoras).catch(() => {}),
    () => onCivitaiTabActivated()
  );

  const sendToImageEdit = async (img) => {
    if (!state.status || !state.status.ready) {
      showToast('Please load a model first before editing images.', 'warning', 4000);
      return;
    }
    await switchCenterTab('edit');
    await loadImageIntoEditor(img);
  };

  initImageEditor(showToast, async (editedImg) => {
    if (editedImg && editedImg.filename) {
      state.sessionImages = [
        editedImg,
        ...state.sessionImages.filter(i => i.filename !== editedImg.filename)
      ];
      renderSession(state.sessionImages, (img) => openLightbox(img));
    }
    if (state.galleryLoaded) {
      await refreshGalleryFromDisk().catch(() => {});
    }
  });

  initLightbox((filename) => handleImagesDeletion([filename]), sendToImageEdit);

  initGallery(
    (img) => openLightbox(img),
    () => openExportModal(),
    handleImagesDeletion,
    async () => {
      try {
        await refreshGalleryFromDisk();
      } catch (err) {
        console.error('Failed to load gallery:', err);
        showToast('Failed to load gallery images', 'error', 8000);
      }
    },
    sendToImageEdit
  );

  initGenerator(
    (prompt, batchCount) => {
      createLiveCard(prompt, 1, batchCount || 1);
    },
    (progData) => {
      updateLiveProgress(progData);
    },
    async (completedImg, batchMeta) => {
      const isBatchEnd = !batchMeta || batchMeta.is_batch_end || (batchMeta.batch_index === batchMeta.batch_total);

      if (completedImg && completedImg.filename) {
        state.sessionImages = [
          completedImg,
          ...state.sessionImages.filter(i => i.filename !== completedImg.filename)
        ];
      }

      if (isBatchEnd) {
        removeLiveCard();
        renderSession(state.sessionImages, (img) => openLightbox(img));
        if (state.galleryLoaded) {
          refreshGalleryFromDisk().catch(() => {});
        }
        const totalCount = batchMeta ? batchMeta.batch_total : 1;
        showToast(`Artwork generation complete (${totalCount} item(s) saved to ${completedImg?.date_folder || 'output'})!`, 'success', 6000);
      } else {
        renderSession(state.sessionImages, (img) => openLightbox(img));
        const nextIndex = (batchMeta.batch_index || 1) + 1;
        const total = batchMeta.batch_total || 2;
        createLiveCard(completedImg?.prompt || 'Next artwork', nextIndex, total);
        showToast(`Artwork ${batchMeta.batch_index}/${total} finished. Rendering ${nextIndex}/${total}...`, 'info', 4000);
      }
    },
    (errMsg) => {
      removeLiveCard();
      renderSession(state.sessionImages, (img) => openLightbox(img));
      showToast(errMsg, 'error', 15000);
    },
    async (imageDataURL) => {
      try {
        const analysis = await analyzeStyleFromImage(imageDataURL);
        openStyleCreatorModal(imageDataURL, analysis);
      } catch (err) {
        showToast(err.message || 'Style analysis failed', 'error', 12000);
      }
    }
  );

  initStyleCreator(async (savedPreset) => {
    const presets = await fetchPresets();
    state.presets = presets;
    populatePresets(presets);

    fetchReferenceConfig().then(applyReferenceConfig).catch(() => {});
    selectPresetById(savedPreset.id);
    showToast(`Saved style "${savedPreset.name}" to styles/50_user_styles.json`, 'success', 6000);
  }, showToast);

  initExporter(
    (msg) => showToast(msg, 'success', 8000),
    (errMsg) => showToast(errMsg, 'error', 15000)
  );
}

async function loadInitialData() {
  try {
    const status = await fetchStatus();
    state.status = status;
    updateModelUI(status);
    if (status.available_models) {
      populateModelsDropdown(status.available_models);
    }

    const presets = await fetchPresets();
    state.presets = presets;
    populatePresets(presets);

    fetchReferenceConfig().then(applyReferenceConfig).catch(() => {});

    const negativePresets = await fetchNegativePresets();
    populateNegativePresets(negativePresets);

    const loras = await fetchLoras();
    populateLoras(loras);

    // Boot directly into clean Session Canvas (Gallery loads only when Gallery tab is selected)
    renderSession(state.sessionImages, (img) => openLightbox(img));
  } catch (err) {
    console.error('Failed to load initial studio data:', err);
    showToast('Failed to initialize studio connection', 'error', 15000);
  }
}

export function showToast(message, type = 'info', duration = 6000) {
  const container = document.getElementById('toastContainer');
  if (!container) return;

  const toast = document.createElement('div');
  toast.className = `toast ${type}`;

  const msgSpan = document.createElement('span');
  msgSpan.className = 'toast-msg';
  msgSpan.textContent = message;

  const closeBtn = document.createElement('span');
  closeBtn.className = 'toast-close';
  closeBtn.innerHTML = '&times;';
  closeBtn.title = 'Dismiss';

  toast.appendChild(msgSpan);
  toast.appendChild(closeBtn);
  container.appendChild(toast);

  let timer = null;
  const dismiss = () => {
    if (timer) clearTimeout(timer);
    toast.style.opacity = '0';
    toast.style.transform = 'translateY(8px)';
    toast.style.transition = '0.2s ease';
    setTimeout(() => toast.remove(), 250);
  };

  closeBtn.addEventListener('click', dismiss);
  timer = setTimeout(dismiss, duration);
}
