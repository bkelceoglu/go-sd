import { state, toggleSelection, selectAll, clearSelection, subscribe } from './state.js?v=15';

let openLightboxHandler = null;
let requestGalleryLoadHandler = null;

export function initGallery(onOpenLightbox, onOpenExport, onDeleteSelected, onRequestGalleryLoad) {
  openLightboxHandler = onOpenLightbox;
  requestGalleryLoadHandler = onRequestGalleryLoad;

  const tabSessionBtn = document.getElementById('centerTabSession');
  const tabGalleryBtn = document.getElementById('centerTabGallery');
  const selectAllBtn = document.getElementById('selectAllBtn');
  const deselectAllBtn = document.getElementById('deselectAllBtn');
  const deleteBtn = document.getElementById('deleteSelectedBtn');
  const deleteLabel = document.getElementById('deleteBtnLabel');
  const exportBtn = document.getElementById('openExportBtn');
  const exportLabel = document.getElementById('exportBtnLabel');

  tabSessionBtn?.addEventListener('click', () => switchCenterTab('session'));
  tabGalleryBtn?.addEventListener('click', () => switchCenterTab('gallery'));

  selectAllBtn.addEventListener('click', () => {
    const visible = getActiveTabImages();
    selectAll(visible.map(img => img.filename));
  });

  deselectAllBtn.addEventListener('click', () => {
    clearSelection();
  });

  if (deleteBtn) {
    deleteBtn.addEventListener('click', async () => {
      const selected = Array.from(state.selectedFiles);
      if (selected.length === 0) return;

      const confirmMsg = selected.length === 1
        ? 'Are you sure you want to permanently delete this artwork?'
        : `Are you sure you want to permanently delete ${selected.length} selected artworks?`;
      if (!window.confirm(confirmMsg)) return;

      if (onDeleteSelected) {
        deleteBtn.disabled = true;
        if (deleteLabel) deleteLabel.textContent = 'Deleting...';
        try {
          await onDeleteSelected(selected);
        } finally {
          updateSelectionUI(Array.from(state.selectedFiles));
        }
      }
    });
  }

  exportBtn.addEventListener('click', () => {
    if (state.selectedFiles.size > 0) {
      onOpenExport();
    }
  });

  subscribe('selectionChanged', (selectedFiles) => {
    updateSelectionUI(selectedFiles);
  });

  function updateSelectionUI(selected) {
    const count = selected.length;
    exportBtn.disabled = count === 0;
    exportLabel.textContent = `Package Selected (${count})`;

    if (deleteBtn) deleteBtn.disabled = count === 0;
    if (deleteLabel) deleteLabel.textContent = count > 0 ? `Delete (${count})` : 'Delete';

    document.querySelectorAll('.gallery-card[data-filename]').forEach(card => {
      card.classList.toggle('selected', selected.includes(card.dataset.filename));
    });
  }
}

export async function switchCenterTab(tabName) {
  state.activeCenterTab = tabName === 'gallery' ? 'gallery' : 'session';

  const tabSessionBtn = document.getElementById('centerTabSession');
  const tabGalleryBtn = document.getElementById('centerTabGallery');
  const sessionPane = document.getElementById('sessionPane');
  const galleryPane = document.getElementById('galleryPane');

  const isGallery = state.activeCenterTab === 'gallery';
  tabSessionBtn?.classList.toggle('active', !isGallery);
  tabSessionBtn?.setAttribute('aria-selected', String(!isGallery));
  tabGalleryBtn?.classList.toggle('active', isGallery);
  tabGalleryBtn?.setAttribute('aria-selected', String(isGallery));

  sessionPane?.classList.toggle('hidden', isGallery);
  galleryPane?.classList.toggle('hidden', !isGallery);

  if (isGallery && requestGalleryLoadHandler) {
    await requestGalleryLoadHandler();
  }
}

function getFilteredGalleryImages() {
  if (state.selectedDateFolder === 'all') {
    return state.gallery;
  }
  return state.gallery.filter(img => img.date_folder === state.selectedDateFolder);
}

function getActiveTabImages() {
  return state.activeCenterTab === 'gallery'
    ? getFilteredGalleryImages()
    : state.sessionImages;
}

export function renderSession(images, onOpenLightbox = openLightboxHandler) {
  const grid = document.getElementById('sessionGrid');
  const badge = document.getElementById('sessionCountBadge');
  const emptyState = document.getElementById('emptySession');
  const hasLive = Boolean(document.getElementById('liveGeneratingCard'));

  const list = images || [];
  if (badge) badge.textContent = String(list.length);

  if (!grid) return;
  const liveCard = document.getElementById('liveGeneratingCard');
  grid.innerHTML = '';
  if (liveCard) {
    grid.appendChild(liveCard);
  }

  if (list.length === 0 && !hasLive) {
    emptyState?.classList.remove('hidden');
    return;
  }
  emptyState?.classList.add('hidden');
  list.forEach(img => grid.appendChild(buildArtworkCard(img, onOpenLightbox, false)));
}

export function renderGallery(images, onOpenLightbox = openLightboxHandler) {
  const grid = document.getElementById('galleryGrid');
  const badge = document.getElementById('galleryCountBadge');
  const emptyState = document.getElementById('emptyGallery');

  const allItems = images || [];
  if (badge) {
    badge.textContent = String(allItems.length);
    badge.classList.remove('hidden');
  }

  renderDateFilterBar(allItems, onOpenLightbox);
  const filtered = getFilteredGalleryImages();

  if (!grid) return;
  grid.innerHTML = '';

  if (filtered.length === 0) {
    emptyState?.classList.remove('hidden');
    return;
  }
  emptyState?.classList.add('hidden');
  filtered.forEach(img => grid.appendChild(buildArtworkCard(img, onOpenLightbox, true)));
}

function renderDateFilterBar(allItems, onOpenLightbox) {
  const bar = document.getElementById('dateFilterBar');
  if (!bar) return;

  const folders = Array.from(new Set(allItems.map(i => i.date_folder).filter(Boolean)));
  if (folders.length === 0) {
    bar.classList.add('hidden');
    bar.innerHTML = '';
    return;
  }
  if (state.selectedDateFolder !== 'all' && !folders.includes(state.selectedDateFolder)) {
    state.selectedDateFolder = 'all';
  }

  bar.classList.remove('hidden');
  bar.innerHTML = '';

  const allChip = createDateChip(`All Dates (${allItems.length})`, 'all', onOpenLightbox);
  bar.appendChild(allChip);

  folders.forEach(folder => {
    const count = allItems.filter(i => i.date_folder === folder).length;
    bar.appendChild(createDateChip(`📅 ${folder} (${count})`, folder, onOpenLightbox));
  });
}

function createDateChip(label, folderKey, onOpenLightbox) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = `date-chip ${state.selectedDateFolder === folderKey ? 'active' : ''}`;
  btn.textContent = label;
  btn.addEventListener('click', () => {
    state.selectedDateFolder = folderKey;
    renderGallery(state.gallery, onOpenLightbox);
  });
  return btn;
}

function buildArtworkCard(img, onOpenLightbox, showDateBadge) {
  const card = document.createElement('div');
  const filename = img.filename || '';
  card.className = `gallery-card ${state.selectedFiles.has(filename) ? 'selected' : ''}`;
  card.dataset.filename = filename;

  const width = img.width || 1024;
  const height = img.height || 1024;
  const prompt = img.prompt || 'Artwork';
  const url = img.url || '';
  const rightMeta = resolveCardMetaBadge(img, showDateBadge);

  card.innerHTML = `
    <div class="card-img-wrap">
      <div class="card-checkbox" title="Select for packaging">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3">
          <polyline points="20 6 9 17 4 12"></polyline>
        </svg>
      </div>
      <img class="card-img" src="${url}" alt="${prompt}" loading="lazy">
    </div>
    <div class="card-info">
      <div class="card-prompt" title="${prompt}">${prompt}</div>
      <div class="card-meta">
        <span>${width}x${height}</span>
        ${rightMeta}
      </div>
    </div>
  `;

  const checkbox = card.querySelector('.card-checkbox');
  checkbox.addEventListener('click', (e) => {
    e.stopPropagation();
    toggleSelection(filename);
  });

  card.addEventListener('click', () => {
    if (onOpenLightbox) onOpenLightbox(img);
  });
  return card;
}

function resolveCardMetaBadge(img, showDateBadge) {
  if (typeof img.elapsed_seconds === 'number' && !isNaN(img.elapsed_seconds) && img.elapsed_seconds > 0) {
    return `<span>${img.elapsed_seconds.toFixed(1)}s</span>`;
  }
  if (showDateBadge && img.date_folder) {
    return `<span class="card-date-badge">${img.date_folder}</span>`;
  }
  return '<span>Saved</span>';
}

export function createLiveCard(prompt, batchIndex = 1, batchTotal = 1) {
  if (state.activeCenterTab !== 'session') {
    switchCenterTab('session');
  }
  const grid = document.getElementById('sessionGrid');
  const emptyState = document.getElementById('emptySession');
  emptyState?.classList.add('hidden');

  removeLiveCard();

  const card = document.createElement('div');
  card.id = 'liveGeneratingCard';
  card.className = 'gallery-card live-generating';

  const batchLabel = batchTotal > 1 ? ` (${batchIndex}/${batchTotal})` : '';

  card.innerHTML = `
    <div class="live-preview-wrap">
      <img id="liveImg" class="live-preview-img" src="" alt="Live generation preview" style="display: none;">
      <div class="live-overlay">
        <div class="live-badge-top">
          <span id="liveStepBadge" class="live-badge-step">Initializing${batchLabel}...</span>
          <span id="livePctBadge" class="live-badge-pct">0%</span>
        </div>
        <div class="live-progress-container">
          <div id="liveProgressBar" class="live-progress-bar"></div>
        </div>
      </div>
    </div>
    <div class="card-info">
      <div id="livePromptText" class="card-prompt" title="${prompt}">Rendering${batchLabel}: ${prompt}</div>
      <div class="card-meta">
        <span>SDXL Pipeline</span>
        <span id="liveStatusText">${state.status?.device || 'Active Engine'}</span>
      </div>
    </div>
  `;

  grid?.prepend(card);
}

export function updateLiveProgress(data) {
  let card = document.getElementById('liveGeneratingCard');
  if (!card) {
    createLiveCard(data.prompt || 'Artwork', data.batch_index || 1, data.batch_total || 1);
    card = document.getElementById('liveGeneratingCard');
  }

  const stepBadge = document.getElementById('liveStepBadge');
  const pctBadge = document.getElementById('livePctBadge');
  const bar = document.getElementById('liveProgressBar');
  const img = document.getElementById('liveImg');
  const statusText = document.getElementById('liveStatusText');
  const promptText = document.getElementById('livePromptText');

  const batchText = (data.batch_total && data.batch_total > 1)
    ? ` · Item ${data.batch_index}/${data.batch_total}`
    : '';

  if (data.stage_message) {
    if (stepBadge) stepBadge.textContent = data.stage_message;
    if (pctBadge) pctBadge.textContent = `${data.percentage || 0}%`;
    if (bar) bar.style.width = `${Math.max(5, data.percentage || 5)}%`;
    if (statusText) statusText.textContent = data.stage_message;
  } else {
    if (stepBadge) stepBadge.textContent = `Step ${data.step}/${data.total_steps}${batchText}`;
    if (pctBadge) pctBadge.textContent = `${data.percentage}%`;
    if (bar) bar.style.width = `${Math.max(5, data.percentage)}%`;
    if (statusText) statusText.textContent = `Denoising (${data.percentage}%)`;
  }

  if (promptText && data.prompt) {
    const batchLabel = (data.batch_total && data.batch_total > 1)
      ? ` (${data.batch_index}/${data.batch_total})`
      : '';
    promptText.textContent = `Rendering${batchLabel}: ${data.prompt}`;
    promptText.title = data.prompt;
  }

  if (data.preview && img) {
    img.src = data.preview;
    img.style.display = 'block';
  }
}

export function removeLiveCard() {
  const existing = document.getElementById('liveGeneratingCard');
  if (existing) existing.remove();
}
