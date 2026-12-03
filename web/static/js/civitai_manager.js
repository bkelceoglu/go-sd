import {
  searchCivitaiModels,
  downloadCivitaiModel,
  fetchHFDownloadStatus,
  cancelHFDownload
} from './api.js?v=21';

const TOKEN_STORAGE_KEY = 'gosd_civitai_token';

let civitaiHasLoaded = false;
let currentCursor = '';
let cursorHistory = [];
let nextCursor = '';
let pollTimer = null;
let toastFn = null;
let onLocalRefresh = null;
let onLoraRefresh = null;
let activeTasks = {};

export function initCivitaiManager(showToastFn, onLocalModelsChanged, onLoraDownloaded) {
  toastFn = showToastFn || null;
  onLocalRefresh = onLocalModelsChanged || null;
  onLoraRefresh = onLoraDownloaded || null;

  initTokenControls();
  initSearchControls();
  initChipControls();
  initPaginationControls();
}

export function onCivitaiTabActivated() {
  if (!civitaiHasLoaded) {
    loadCivitaiModels();
  }
}

function getSavedToken() {
  return (document.getElementById('civitaiTokenInput')?.value || localStorage.getItem(TOKEN_STORAGE_KEY) || '').trim();
}

function initTokenControls() {
  const input = document.getElementById('civitaiTokenInput');
  const toggleBtn = document.getElementById('civitaiTokenToggleBtn');
  const clearBtn = document.getElementById('civitaiTokenClearBtn');
  const nsfwCheck = document.getElementById('civitaiNsfwInput');
  if (!input) return;

  input.value = localStorage.getItem(TOKEN_STORAGE_KEY) || '';
  const syncHint = () => {
    const hint = document.getElementById('civitaiTokenHint');
    if (hint) hint.classList.toggle('hidden', !(nsfwCheck?.checked && !getSavedToken()));
  };

  input.addEventListener('input', () => {
    localStorage.setItem(TOKEN_STORAGE_KEY, input.value.trim());
    syncHint();
  });
  toggleBtn?.addEventListener('click', () => {
    input.type = input.type === 'password' ? 'text' : 'password';
  });
  clearBtn?.addEventListener('click', () => {
    input.value = '';
    localStorage.removeItem(TOKEN_STORAGE_KEY);
    syncHint();
  });
  nsfwCheck?.addEventListener('change', () => {
    syncHint();
    resetAndLoad();
  });
  syncHint();
}

function initSearchControls() {
  const searchInput = document.getElementById('civitaiSearchInput');
  const clearBtn = document.getElementById('civitaiClearSearchBtn');
  const searchBtn = document.getElementById('civitaiSearchBtn');
  const targetSelect = document.getElementById('civitaiTargetSelect');
  const baseSelect = document.getElementById('civitaiBaseModelSelect');
  const sortSelect = document.getElementById('civitaiSortSelect');

  searchInput?.addEventListener('input', () => {
    clearBtn?.classList.toggle('hidden', !searchInput.value.trim());
  });
  searchInput?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      resetAndLoad();
    }
  });
  clearBtn?.addEventListener('click', () => {
    if (searchInput) searchInput.value = '';
    clearBtn.classList.add('hidden');
    resetAndLoad();
  });
  searchBtn?.addEventListener('click', () => resetAndLoad());
  targetSelect?.addEventListener('change', () => {
    updateTargetHint(targetSelect.value);
    resetAndLoad();
  });
  baseSelect?.addEventListener('change', () => resetAndLoad());
  sortSelect?.addEventListener('change', () => resetAndLoad());
}

function initChipControls() {
  const container = document.getElementById('civitaiFilterChips');
  if (!container) return;
  container.querySelectorAll('.chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      container.querySelectorAll('.chip').forEach((c) => c.classList.remove('active'));
      chip.classList.add('active');
      const searchInput = document.getElementById('civitaiSearchInput');
      const clearBtn = document.getElementById('civitaiClearSearchBtn');
      const baseSelect = document.getElementById('civitaiBaseModelSelect');
      const q = chip.dataset.query || '';
      if (searchInput) searchInput.value = q;
      clearBtn?.classList.toggle('hidden', !q);
      if (chip.dataset.base && baseSelect) baseSelect.value = chip.dataset.base;
      resetAndLoad();
    });
  });
}

function initPaginationControls() {
  const prevBtn = document.getElementById('civitaiPrevPageBtn');
  const nextBtn = document.getElementById('civitaiNextPageBtn');
  prevBtn?.addEventListener('click', () => {
    if (cursorHistory.length === 0) return;
    currentCursor = cursorHistory.pop();
    loadCivitaiModels();
  });
  nextBtn?.addEventListener('click', () => {
    if (!nextCursor) return;
    cursorHistory.push(currentCursor);
    currentCursor = nextCursor;
    loadCivitaiModels();
  });
}

function updateTargetHint(targetType) {
  const hint = document.getElementById('civitaiStorageHintText');
  if (!hint) return;
  const folder = targetType === 'LORA' ? 'models/Lora/' : 'models/Stable-diffusion/';
  hint.innerHTML = `📁 Target Folder: <code>${folder}</code>`;
}

function resetAndLoad() {
  currentCursor = '';
  cursorHistory = [];
  loadCivitaiModels();
}

async function loadCivitaiModels() {
  const listEl = document.getElementById('civitaiModelList');
  const noticeEl = document.getElementById('civitaiNoticeBanner');
  if (!listEl) return;

  listEl.innerHTML = `<div class="hf-loading-state"><div class="btn-spinner"></div><span>Searching Civitai models...</span></div>`;
  try {
    const res = await searchCivitaiModels({
      q: document.getElementById('civitaiSearchInput')?.value.trim() || '',
      type: document.getElementById('civitaiTargetSelect')?.value || 'Checkpoint',
      baseModel: document.getElementById('civitaiBaseModelSelect')?.value || 'SDXL 1.0',
      sort: document.getElementById('civitaiSortSelect')?.value || 'Most Downloaded',
      nsfw: Boolean(document.getElementById('civitaiNsfwInput')?.checked),
      cursor: currentCursor,
      limit: 10
    }, getSavedToken());

    civitaiHasLoaded = true;
    nextCursor = res.next_cursor || '';
    if (noticeEl) {
      noticeEl.textContent = res.notice || '';
      noticeEl.classList.toggle('hidden', !res.notice);
    }
    updatePaginationUI(res.has_next);
    renderCivitaiItems(res.items || [], listEl);
  } catch (err) {
    listEl.innerHTML = `<div class="hf-loading-state"><span>⚠️ ${escapeHtml(err.message)}</span></div>`;
  }
}

function updatePaginationUI(hasNext) {
  const prevBtn = document.getElementById('civitaiPrevPageBtn');
  const nextBtn = document.getElementById('civitaiNextPageBtn');
  const indicator = document.getElementById('civitaiPageIndicator');
  if (prevBtn) prevBtn.disabled = cursorHistory.length === 0;
  if (nextBtn) nextBtn.disabled = !hasNext || !nextCursor;
  if (indicator) indicator.textContent = `Page ${cursorHistory.length + 1}`;
}

function renderCivitaiItems(items, container) {
  container.innerHTML = '';
  if (items.length === 0) {
    container.innerHTML = `<div class="hf-loading-state"><span>No compatible .safetensors models found. Try broadening Base Model or search terms.</span></div>`;
    return;
  }

  items.forEach((item) => {
    const card = document.createElement('div');
    card.className = 'hf-model-card';
    const firstFile = item.files[0];
    const baseBadgeClass = firstFile?.is_sdxl ? 'sdxl' : 'warn';
    const nsfwBadge = item.nsfw ? `<span class="civitai-base-badge warn">+18</span>` : '';

    const filesHtml = item.files.map((f) => {
      const taskKey = `civitai/${item.id}/${f.filename}`;
      const domId = sanitizeId(taskKey);
      const sizeStr = f.size_gb ? `${f.size_gb.toFixed(2)} GB` : '';
      if (activeTasks[taskKey]?.status === 'downloading') {
        return renderProgressRow(domId, taskKey, f.filename, activeTasks[taskKey]);
      }
      if (f.is_installed) {
        return `<div class="hf-file-row" id="crow_${domId}"><span class="hf-file-name">${escapeHtml(f.filename)} (${sizeStr})</span><span class="hf-installed-badge">✓ Installed</span></div>`;
      }
      return `
        <div class="hf-file-row" id="crow_${domId}">
          <span class="hf-file-name" title="${escapeHtml(f.filename)}">${escapeHtml(f.filename)} ${sizeStr ? `(${sizeStr})` : ''}</span>
          <button type="button" class="btn-hf-download civitai-dl-btn" data-model="${item.id}" data-file="${escapeHtml(f.filename)}">⬇ Download</button>
        </div>`;
    }).join('');

    const triggers = (firstFile?.trained_words || []).slice(0, 5);
    const triggersHtml = triggers.length > 0
      ? `<div class="civitai-triggers-row">${triggers.map((w) => `<span class="civitai-trigger-pill">${escapeHtml(w)}</span>`).join('')}</div>`
      : '';

    card.innerHTML = `
      <div class="hf-card-header">
        <div class="hf-card-title-row">
          <a href="${escapeHtml(item.model_url)}" target="_blank" rel="noopener noreferrer" class="hf-model-title">${escapeHtml(item.name)}</a>
          <span class="civitai-base-badge ${baseBadgeClass}">${escapeHtml(firstFile?.base_model || 'Unknown')}</span>
          ${nsfwBadge}
        </div>
        <div class="hf-card-meta">by ${escapeHtml(item.author)} · ⬇ ${item.downloads.toLocaleString()} · 👍 ${item.likes.toLocaleString()}</div>
      </div>
      ${triggersHtml}
      <div class="hf-files-list">${filesHtml}</div>
    `;

    card.querySelectorAll('.civitai-dl-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const chosen = item.files.find((f) => f.filename === btn.dataset.file);
        if (chosen) startDownload(item, chosen);
      });
    });
    container.appendChild(card);
  });
}

async function startDownload(item, file) {
  const taskKey = `civitai/${item.id}/${file.filename}`;
  try {
    const task = await downloadCivitaiModel({
      model_id: item.id,
      version_id: file.version_id,
      name: item.name,
      filename: file.filename,
      download_url: file.download_url,
      target_type: item.type || 'Checkpoint',
      trained_words: file.trained_words || [],
      tags: item.tags || []
    }, getSavedToken());

    activeTasks[taskKey] = task;
    const row = document.getElementById(`crow_${sanitizeId(taskKey)}`);
    if (row) {
      row.outerHTML = renderProgressRow(sanitizeId(taskKey), taskKey, file.filename, task);
      bindCancel(taskKey);
    }
    if (toastFn) toastFn(`Downloading ${file.filename} from Civitai...`, 'info', 5000);
    startPolling();
  } catch (err) {
    if (toastFn) toastFn(err.message || 'Civitai download failed', 'error', 10000);
  }
}

function renderProgressRow(domId, taskKey, filename, task) {
  const pct = task.percentage || 0;
  return `
    <div class="hf-card-progress" id="crow_${domId}">
      <div class="hf-card-progress-header">
        <span class="hf-file-name">${escapeHtml(filename)}</span>
        <span class="hf-card-progress-pct" id="cpct_${domId}">${pct}%</span>
      </div>
      <div class="hf-card-progress-track">
        <div class="hf-card-progress-fill" id="cbar_${domId}" style="width:${pct}%"></div>
      </div>
      <div class="hf-card-progress-footer">
        <span id="cspeed_${domId}">Connecting...</span>
        <button type="button" class="btn-cancel-dl" data-task="${escapeHtml(taskKey)}">Cancel</button>
      </div>
    </div>`;
}

function bindCancel(taskKey) {
  const row = document.getElementById(`crow_${sanitizeId(taskKey)}`);
  const btn = row?.querySelector('.btn-cancel-dl');
  btn?.addEventListener('click', async () => {
    await cancelHFDownload(taskKey).catch(() => {});
    delete activeTasks[taskKey];
    loadCivitaiModels();
  });
}

function startPolling() {
  if (pollTimer) return;
  pollTimer = setInterval(async () => {
    try {
      const tasks = await fetchHFDownloadStatus();
      let anyActive = false;
      tasks.filter((t) => String(t.id).startsWith('civitai/')).forEach((t) => {
        activeTasks[t.id] = t;
        const domId = sanitizeId(t.id);
        if (t.status === 'downloading') {
          anyActive = true;
          const bar = document.getElementById(`cbar_${domId}`);
          const pct = document.getElementById(`cpct_${domId}`);
          const spd = document.getElementById(`cspeed_${domId}`);
          if (bar) bar.style.width = `${t.percentage}%`;
          if (pct) pct.textContent = `${t.percentage}%`;
          if (spd) {
            const dl = (t.downloaded_bytes / (1024 * 1024)).toFixed(0);
            const tot = t.total_bytes ? (t.total_bytes / (1024 * 1024)).toFixed(0) : '—';
            spd.textContent = `${dl} MB / ${tot} MB · ${t.speed_mbps || 0} MB/s`;
          }
        } else if (t.status === 'completed') {
          const row = document.getElementById(`crow_${domId}`);
          if (row && !row.querySelector('.hf-installed-badge')) {
            row.outerHTML = `<div class="hf-file-row" id="crow_${domId}"><span class="hf-file-name">${escapeHtml(t.filename)}</span><span class="hf-installed-badge">✓ Installed</span></div>`;
            if (toastFn) toastFn(`Downloaded ${t.filename}`, 'success', 7000);
            if (t.engine === 'lora' && onLoraRefresh) onLoraRefresh();
            if (onLocalRefresh) onLocalRefresh();
          }
        } else if (t.status === 'error') {
          const row = document.getElementById(`crow_${domId}`);
          if (row && !row.querySelector('.hf-error-badge')) {
            row.outerHTML = `<div class="hf-file-row" id="crow_${domId}"><span class="hf-file-name">${escapeHtml(t.filename)}</span><span class="hf-error-badge">Error</span></div>`;
            if (toastFn) toastFn(t.error || 'Download failed', 'error', 12000);
          }
        }
      });
      if (!anyActive) {
        clearInterval(pollTimer);
        pollTimer = null;
      }
    } catch {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }, 800);
}

function sanitizeId(raw) {
  return String(raw).replace(/[^a-zA-Z0-9_-]/g, '_');
}

function escapeHtml(text) {
  return String(text || '').replace(/[&<>"']/g, (ch) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[ch]));
}
