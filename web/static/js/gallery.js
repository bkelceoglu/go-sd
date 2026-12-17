import { state, toggleSelection, selectAll, clearSelection, subscribe } from './state.js?v=27';

let openLightboxHandler = null;
let requestGalleryLoadHandler = null;
let editImageHandler = null;

export function initGallery(onOpenLightbox, onOpenExport, onDeleteSelected, onRequestGalleryLoad, onEditImage) {
  openLightboxHandler = onOpenLightbox;
  requestGalleryLoadHandler = onRequestGalleryLoad;
  editImageHandler = onEditImage || null;

  const tabSessionBtn = document.getElementById('centerTabSession');
  const tabGalleryBtn = document.getElementById('centerTabGallery');
  const tabEditBtn = document.getElementById('centerTabEdit');
  const selectAllBtn = document.getElementById('selectAllBtn');
  const deselectAllBtn = document.getElementById('deselectAllBtn');
  const deleteBtn = document.getElementById('deleteSelectedBtn');
  const deleteLabel = document.getElementById('deleteBtnLabel');
  const exportBtn = document.getElementById('openExportBtn');
  const exportLabel = document.getElementById('exportBtnLabel');

  tabSessionBtn?.addEventListener('click', () => switchCenterTab('session'));
  tabGalleryBtn?.addEventListener('click', () => switchCenterTab('gallery'));
  tabEditBtn?.addEventListener('click', () => switchCenterTab('edit'));
  document.addEventListener('click', closeCardContextMenu);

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
  state.activeCenterTab = (tabName === 'gallery' || tabName === 'edit') ? tabName : 'session';

  const tabSessionBtn = document.getElementById('centerTabSession');
  const tabGalleryBtn = document.getElementById('centerTabGallery');
  const tabEditBtn = document.getElementById('centerTabEdit');
  const sessionPane = document.getElementById('sessionPane');
  const galleryPane = document.getElementById('galleryPane');
  const editPane = document.getElementById('editPane');

  const isSession = state.activeCenterTab === 'session';
  const isGallery = state.activeCenterTab === 'gallery';
  const isEdit = state.activeCenterTab === 'edit';

  tabSessionBtn?.classList.toggle('active', isSession);
  tabSessionBtn?.setAttribute('aria-selected', String(isSession));
  tabGalleryBtn?.classList.toggle('active', isGallery);
  tabGalleryBtn?.setAttribute('aria-selected', String(isGallery));
  tabEditBtn?.classList.toggle('active', isEdit);
  tabEditBtn?.setAttribute('aria-selected', String(isEdit));

  sessionPane?.classList.toggle('hidden', !isSession);
  galleryPane?.classList.toggle('hidden', !isGallery);
  editPane?.classList.toggle('hidden', !isEdit);

  if (isGallery && requestGalleryLoadHandler) {
    await requestGalleryLoadHandler();
  }
}

function getActiveGalleryFolder() {
  return state.selectedDateFolder && state.selectedDateFolder !== 'all'
    ? state.selectedDateFolder
    : null;
}

function getFilteredGalleryImages() {
  const activeFolder = getActiveGalleryFolder();
  if (!activeFolder) {
    return state.gallery.filter(img => !img.date_folder);
  }
  return state.gallery.filter(img => img.date_folder === activeFolder);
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

  const { folders, rootImages } = groupGalleryByFolder(allItems);
  let activeFolder = getActiveGalleryFolder();
  if (activeFolder && !folders.some(f => f.name === activeFolder)) {
    state.selectedDateFolder = null;
    activeFolder = null;
  }

  renderGalleryNavBar(folders, activeFolder, onOpenLightbox);
  if (!grid) return;
  grid.innerHTML = '';

  if (activeFolder) {
    const folderItems = allItems.filter(img => img.date_folder === activeFolder);
    renderGalleryItems(grid, emptyState, folderItems, onOpenLightbox);
    return;
  }

  renderFolderRootView(grid, emptyState, folders, rootImages, onOpenLightbox);
}

function groupGalleryByFolder(allItems) {
  const folderMap = new Map();
  const rootImages = [];

  allItems.forEach(img => {
    if (!img.date_folder) {
      rootImages.push(img);
      return;
    }
    if (!folderMap.has(img.date_folder)) {
      folderMap.set(img.date_folder, { name: img.date_folder, items: [] });
    }
    folderMap.get(img.date_folder).items.push(img);
  });

  return { folders: Array.from(folderMap.values()), rootImages };
}

function renderGalleryItems(grid, emptyState, items, onOpenLightbox) {
  if (items.length === 0) {
    emptyState?.classList.remove('hidden');
    return;
  }
  emptyState?.classList.add('hidden');
  items.forEach(img => grid.appendChild(buildArtworkCard(img, onOpenLightbox, false)));
}

function renderFolderRootView(grid, emptyState, folders, rootImages, onOpenLightbox) {
  if (folders.length === 0 && rootImages.length === 0) {
    emptyState?.classList.remove('hidden');
    return;
  }
  emptyState?.classList.add('hidden');
  folders.forEach(folder => grid.appendChild(buildFolderCard(folder, onOpenLightbox)));
  rootImages.forEach(img => grid.appendChild(buildArtworkCard(img, onOpenLightbox, false)));
}

function openGalleryFolder(folderName, onOpenLightbox) {
  clearSelection();
  state.selectedDateFolder = folderName;
  renderGallery(state.gallery, onOpenLightbox);
}

function renderGalleryNavBar(folders, activeFolder, onOpenLightbox) {
  const bar = document.getElementById('galleryNavBar');
  if (!bar) return;

  if (folders.length === 0 && !activeFolder) {
    bar.classList.add('hidden');
    bar.innerHTML = '';
    return;
  }

  bar.classList.remove('hidden');
  bar.innerHTML = '';

  const left = document.createElement('div');
  left.className = 'gallery-nav-left';

  if (activeFolder) {
    const backBtn = document.createElement('button');
    backBtn.type = 'button';
    backBtn.className = 'gallery-up-btn';
    backBtn.title = 'Back to folders';
    backBtn.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><polyline points="15 18 9 12 15 6"></polyline></svg><span>Folders</span>`;
    backBtn.addEventListener('click', () => openGalleryFolder(null, onOpenLightbox));
    left.appendChild(backBtn);
  }

  left.appendChild(buildBreadcrumbTrail(activeFolder, onOpenLightbox));
  bar.appendChild(left);

  const summary = document.createElement('div');
  summary.className = 'gallery-nav-summary';
  if (activeFolder) {
    const folder = folders.find(f => f.name === activeFolder);
    const count = folder ? folder.items.length : 0;
    summary.textContent = `${count} ${count === 1 ? 'item' : 'items'}`;
  } else {
    summary.textContent = `${folders.length} ${folders.length === 1 ? 'folder' : 'folders'}`;
  }
  bar.appendChild(summary);
}

function buildBreadcrumbTrail(activeFolder, onOpenLightbox) {
  const nav = document.createElement('nav');
  nav.className = 'gallery-breadcrumbs';
  nav.setAttribute('aria-label', 'Gallery folder path');

  const rootCrumb = document.createElement('button');
  rootCrumb.type = 'button';
  rootCrumb.className = `gallery-crumb ${activeFolder ? 'clickable' : 'current'}`;
  rootCrumb.innerHTML = `<span aria-hidden="true">📁</span><span>output</span>`;
  if (activeFolder) {
    rootCrumb.addEventListener('click', () => openGalleryFolder(null, onOpenLightbox));
  } else {
    rootCrumb.disabled = true;
  }
  nav.appendChild(rootCrumb);

  if (activeFolder) {
    const sep = document.createElement('span');
    sep.className = 'gallery-crumb-sep';
    sep.textContent = '/';
    nav.appendChild(sep);

    const folderCrumb = document.createElement('span');
    folderCrumb.className = 'gallery-crumb current';
    folderCrumb.innerHTML = `<span aria-hidden="true">📂</span><span>${activeFolder}</span>`;
    nav.appendChild(folderCrumb);
  }
  return nav;
}

function buildFolderCard(folder, onOpenLightbox) {
  const card = document.createElement('button');
  card.type = 'button';
  card.className = 'gallery-folder-card';
  card.title = `Open folder ${folder.name}`;

  const previewUrl = folder.items[0]?.url || '';
  const count = folder.items.length;
  const countText = `${count} ${count === 1 ? 'image' : 'images'}`;
  const previewMarkup = previewUrl
    ? `<img class="folder-preview-thumb" src="${previewUrl}" alt="" loading="lazy">`
    : '';

  card.innerHTML = `
    <div class="folder-icon-wrap">
      <div class="folder-tab-shape"></div>
      <div class="folder-body-shape">
        ${previewMarkup}
        <svg class="folder-glyph" width="38" height="38" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6">
          <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"></path>
        </svg>
      </div>
      <span class="folder-count-pill">${count}</span>
    </div>
    <div class="folder-card-info">
      <div class="folder-card-name">${folder.name}</div>
      <div class="folder-card-meta">${countText}</div>
    </div>
  `;

  card.addEventListener('click', () => openGalleryFolder(folder.name, onOpenLightbox));
  return card;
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
      <button type="button" class="card-edit-btn" title="Send to Image Edit">✏️</button>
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

  const editBtn = card.querySelector('.card-edit-btn');
  if (editBtn) {
    const isReady = Boolean(state.status && state.status.ready);
    editBtn.disabled = !isReady;
    editBtn.title = isReady ? 'Send to Image Edit' : 'Load a model first';
    editBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      if (editImageHandler && state.status && state.status.ready) editImageHandler(img);
    });
  }

  card.addEventListener('contextmenu', (e) => {
    e.preventDefault();
    showCardContextMenu(e.clientX, e.clientY, img, onOpenLightbox);
  });

  card.addEventListener('click', () => {
    if (onOpenLightbox) onOpenLightbox(img);
  });
  return card;
}

function closeCardContextMenu() {
  document.getElementById('cardContextMenu')?.remove();
}

function showCardContextMenu(x, y, img, onOpenLightbox) {
  closeCardContextMenu();
  const menu = document.createElement('div');
  menu.id = 'cardContextMenu';
  menu.className = 'card-context-menu';
  menu.style.left = `${Math.min(x, window.innerWidth - 200)}px`;
  menu.style.top = `${Math.min(y, window.innerHeight - 130)}px`;

  const isReady = Boolean(state.status && state.status.ready);
  const editItem = document.createElement('button');
  editItem.type = 'button';
  editItem.className = 'card-context-item';
  editItem.disabled = !isReady;
  editItem.textContent = isReady ? '✏️ Send to Image Edit' : '✏️ Send to Image Edit (Load model first)';
  editItem.addEventListener('click', () => {
    closeCardContextMenu();
    if (editImageHandler && state.status && state.status.ready) editImageHandler(img);
  });

  const viewItem = document.createElement('button');
  viewItem.type = 'button';
  viewItem.className = 'card-context-item';
  viewItem.textContent = '🔍 Open Lightbox';
  viewItem.addEventListener('click', () => {
    closeCardContextMenu();
    if (onOpenLightbox) onOpenLightbox(img);
  });

  menu.appendChild(editItem);
  menu.appendChild(viewItem);
  document.body.appendChild(menu);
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
