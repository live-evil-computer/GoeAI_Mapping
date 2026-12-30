/**
 * GeoAI Rice Mapping - 训练模式前端
 * 
 * 功能:
 *   1. 绘制训练 ROI
 *   2. 预览 TriMask-RVW 伪标签
 *   3. 下载训练数据 (Embedding + 伪标签 → 256×256 patch)
 *   4. 管理已准备的数据集
 */
const API_BASE = (window.location.origin === 'null' || window.location.origin === 'file://')
    ? 'http://localhost:8000'
    : window.location.origin;

// ==================== 登录认证 ====================
// 任何业务接口返回 401 时自动跳转登录页
const _rawFetch = window.fetch.bind(window);
window.fetch = async (...args) => {
    const resp = await _rawFetch(...args);
    const url = typeof args[0] === 'string' ? args[0] : ((args[0] && args[0].url) || '');
    if (resp.status === 401 && !url.includes('/api/auth/')) {
        window.location.href = '/login';
    }
    return resp;
};

// 顶部显示当前用户 + 退出登录按钮
async function initAuthUI() {
    try {
        const res = await fetch('/api/auth/me');
        if (!res.ok) return;
        const data = await res.json();
        if (!data.authenticated) return;
        const badge = document.getElementById('currentUser');
        const btn = document.getElementById('logoutBtn');
        if (badge) {
            badge.textContent = '👤 ' + data.username;
            badge.style.display = '';
        }
        if (btn) {
            btn.style.display = '';
            btn.addEventListener('click', async () => {
                try { await fetch('/api/auth/logout', { method: 'POST' }); } catch (e) { /* ignore */ }
                window.location.href = '/login';
            });
        }
    } catch (e) {
        console.warn('Auth check failed:', e);
    }
}

// ==================== 状态 ====================
let map = null;
let drawnItems = null;
let currentROI = null;
let currentLayer = null;
let baseLayers = {};
let currentBaseLayer = null;
let drawHandler = null;
let labelPreviewLayer = null;
let pollingTimer = null;
let activeTasks = new Set();

// ==================== 地图初始化 ====================
function initMap() {
    map = L.map('map', {
        center: [39.2, -122.0],
        zoom: 12,
        zoomControl: false,
        worldCopyJump: true,
    });

    baseLayers.satellite = L.tileLayer(
        'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
        { attribution: 'Esri', maxZoom: 19 }
    );
    baseLayers.street = L.tileLayer(
        'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
        { attribution: 'OSM', maxZoom: 19 }
    );
    baseLayers.terrain = L.tileLayer(
        'https://server.arcgisonline.com/ArcGIS/rest/services/World_Terrain_Base/MapServer/tile/{z}/{y}/{x}',
        { attribution: 'Esri', maxZoom: 13 }
    );

    currentBaseLayer = baseLayers.satellite;
    currentBaseLayer.addTo(map);

    L.control.zoom({ position: 'bottomright' }).addTo(map);
    L.control.scale({ position: 'bottomright', imperial: false }).addTo(map);

    drawnItems = new L.FeatureGroup();
    map.addLayer(drawnItems);

    map.on('mousemove', function(e) {
        document.getElementById('lngDisplay').textContent = e.latlng.lng.toFixed(4) + '°';
        document.getElementById('latDisplay').textContent = e.latlng.lat.toFixed(4) + '°';
    });
    map.on('zoomend', function() {
        document.getElementById('zoomDisplay').textContent = map.getZoom();
    });
    document.getElementById('zoomDisplay').textContent = map.getZoom();
}

// ==================== ROI 绘制 ====================
function initDrawTools() {
    document.getElementById('drawRectangle').addEventListener('click', function() {
        if (drawHandler) drawHandler.disable();
        drawHandler = new L.Draw.Rectangle(map, {
            shapeOptions: { color: '#e65100', fillColor: '#e65100', fillOpacity: 0.1, weight: 2 }
        });
        drawHandler.enable();
        setActiveDrawBtn(this);
    });

    document.getElementById('drawPolygon').addEventListener('click', function() {
        if (drawHandler) drawHandler.disable();
        drawHandler = new L.Draw.Polygon(map, {
            allowIntersection: false,
            shapeOptions: { color: '#e65100', fillColor: '#e65100', fillOpacity: 0.1, weight: 2 }
        });
        drawHandler.enable();
        setActiveDrawBtn(this);
    });

    document.getElementById('clearDrawing').addEventListener('click', function() {
        clearAll();
    });

    map.on(L.Draw.Event.CREATED, function(e) {
        drawnItems.clearLayers();
        currentLayer = e.layer;
        drawnItems.addLayer(currentLayer);
        currentROI = currentLayer.toGeoJSON().geometry;
        updateROIInfo(currentROI);

        document.getElementById('previewLabelsBtn').disabled = false;
        document.getElementById('prepareDataBtn').disabled = false;
        document.getElementById('actionHint').textContent = '可预览伪标签或下载训练数据';
        document.getElementById('actionHint').style.color = '#aaa';
        document.getElementById('nameGroup').style.display = 'block';

        map.fitBounds(currentLayer.getBounds(), { padding: [80, 80] });
    });
}

function setActiveDrawBtn(activeBtn) {
    document.querySelectorAll('.left-panel .tool-btn').forEach(b => b.classList.remove('active'));
    if (activeBtn) activeBtn.classList.add('active');
}

function clearAll() {
    drawnItems.clearLayers();
    currentROI = null;
    currentLayer = null;
    if (labelPreviewLayer) { map.removeLayer(labelPreviewLayer); labelPreviewLayer = null; }
    document.getElementById('roiSection').style.display = 'none';
    document.getElementById('previewLabelsBtn').disabled = true;
    document.getElementById('prepareDataBtn').disabled = true;
    document.getElementById('actionHint').textContent = '请先绘制训练 ROI 区域';
    document.getElementById('actionHint').style.color = '#aaa';
    document.getElementById('nameGroup').style.display = 'none';
    document.getElementById('labelPreviewSection').classList.add('collapsible-hidden');
    document.getElementById('labelPreviewBox').innerHTML = '';
    document.getElementById('labelStats').innerHTML = '';
    stopPolling();
    if (drawHandler) { drawHandler.disable(); drawHandler = null; }
}

// ==================== ROI 信息 ====================
function updateROIInfo(geojson) {
    const coords = geojson.coordinates[0];
    let lats = coords.map(c => c[1]);
    let lngs = coords.map(c => c[0]);
    const north = Math.max(...lats);
    const south = Math.min(...lats);
    const east = Math.max(...lngs);
    const west = Math.min(...lngs);
    const areaKm2 = calculatePolygonArea(coords);

    document.getElementById('roiSection').style.display = 'block';
    document.getElementById('roiInfo').innerHTML = `
        <div class="info-row"><span class="info-label">北 N</span><span class="info-value">${north.toFixed(4)}°</span></div>
        <div class="info-row"><span class="info-label">南 S</span><span class="info-value">${south.toFixed(4)}°</span></div>
        <div class="info-row"><span class="info-label">东 E</span><span class="info-value">${east.toFixed(4)}°</span></div>
        <div class="info-row"><span class="info-label">西 W</span><span class="info-value">${west.toFixed(4)}°</span></div>
        <div class="info-row"><span class="info-label">面积</span><span class="info-value">${areaKm2.toFixed(2)} km²</span></div>
    `;
}

function calculatePolygonArea(coords) {
    let area = 0;
    const R = 6371;
    for (let i = 0; i < coords.length - 1; i++) {
        const [lng1, lat1] = coords[i];
        const [lng2, lat2] = coords[i + 1];
        area += toRad(lng2 - lng1) * (2 + Math.sin(toRad(lat1)) + Math.sin(toRad(lat2)));
    }
    return Math.abs(area * R * R / 2);
}

function toRad(deg) { return deg * Math.PI / 180; }

// ==================== 底图切换 ====================
function initBasemapSwitch() {
    document.querySelectorAll('input[name="basemap"]').forEach(radio => {
        radio.addEventListener('change', function() {
            map.removeLayer(currentBaseLayer);
            currentBaseLayer = baseLayers[this.value];
            currentBaseLayer.addTo(map);
            if (labelPreviewLayer) labelPreviewLayer.bringToFront();
        });
    });
}

// ==================== 分区折叠 ====================
function initSectionToggles() {
    document.querySelectorAll('.section-header').forEach(header => {
        header.addEventListener('click', function() {
            const section = this.closest('.panel-section');
            if (section && !section.classList.contains('collapsible-hidden')) {
                section.classList.toggle('collapsed');
            }
        });
    });
}

// ==================== 面板切换 ====================
function initPanelToggles() {
    document.getElementById('leftPanelToggle').addEventListener('click', function() {
        document.getElementById('leftPanel').classList.toggle('collapsed');
    });
}

// ==================== 伪标签预览 ====================
function renderLabelPreview(result) {
    const s = result.label_stats;
    document.getElementById('labelStats').innerHTML = `
        <div class="stat-row"><span>水稻 (class=1)</span><span class="stat-val" style="color:#2e7d32;">${(s.rice || 0).toLocaleString()} (${s.rice_pct || 0}%)</span></div>
        <div class="stat-row"><span>不确定 (class=2)</span><span class="stat-val" style="color:#f9a825;">${(s.uncertain || 0).toLocaleString()} (${s.uncertain_pct || 0}%)</span></div>
        <div class="stat-row"><span>非水稻 (class=0)</span><span class="stat-val" style="color:#9e9e9e;">${(s.non_rice || 0).toLocaleString()} (${s.non_rice_pct || 0}%)</span></div>
        <div class="stat-row"><span>总像元</span><span class="stat-val">${(s.total || 0).toLocaleString()}</span></div>
    `;

    if (result.label_image && result.bounds) {
        document.getElementById('labelPreviewBox').innerHTML = `
            <img src="data:image/png;base64,${result.label_image}" alt="伪标签预览" />
        `;

        if (labelPreviewLayer) map.removeLayer(labelPreviewLayer);
        const bounds = [[result.bounds.south, result.bounds.west], [result.bounds.north, result.bounds.east]];
        labelPreviewLayer = L.imageOverlay(`data:image/png;base64,${result.label_image}`, bounds, {
            opacity: 0.7, interactive: false
        }).addTo(map);
        labelPreviewLayer.bringToFront();
    }

    document.getElementById('labelPreviewSection').classList.remove('collapsible-hidden');
    document.getElementById('labelPreviewSection').classList.remove('collapsed');
}

async function previewLabels() {
    if (!currentROI) return;

    const year = parseInt(document.getElementById('yearSelect').value);
    const dateStart = document.getElementById('dateStart').value.trim();
    const dateEnd = document.getElementById('dateEnd').value.trim();
    const sources = getSelectedSources();

    if (!dateStart || !dateEnd) {
        alert('请填写水稻移栽期日期范围');
        return;
    }
    if (sources.length === 0) {
        alert('请至少选择一个卫星源');
        return;
    }

    document.getElementById('tasksSection').classList.remove('collapsible-hidden');
    expandSection('tasks');
    setStatus('working', '提交伪标签预览任务...');

    try {
        const resp = await fetch(`${API_BASE}/api/training/preview-labels`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                geojson: { type: currentROI.type, coordinates: currentROI.coordinates },
                year, date_start: dateStart, date_end: dateEnd, sources
            })
        });

        if (!resp.ok) {
            const err = await resp.json().catch(() => ({}));
            throw new Error(err.detail || `HTTP ${resp.status}`);
        }

        const { task_id } = await resp.json();
        activeTasks.add(task_id);
        startPolling();
        setStatus('working', '计算伪标签...');
    } catch (e) {
        console.error('Preview labels error:', e);
        setStatus('error', '提交预览失败');
        alert(`预览提交失败: ${e.message}`);
    }
}

// ==================== 下载训练数据 ====================
async function prepareTrainingData() {
    if (!currentROI) return;

    const year = parseInt(document.getElementById('yearSelect').value);
    const dateStart = document.getElementById('dateStart').value.trim();
    const dateEnd = document.getElementById('dateEnd').value.trim();
    const sources = getSelectedSources();
    let datasetName = document.getElementById('datasetName').value.trim() || null;
    const trainingImage = document.getElementById('trainingImageSelect')?.value || 'EMBEDDING_V1';

    if (!dateStart || !dateEnd) {
        alert('请填写水稻移栽期日期范围');
        return;
    }
    if (sources.length === 0) {
        alert('请至少选择一个卫星源');
        return;
    }

    expandSection('tasks');
    setStatus('working', '提交数据准备任务...');

    try {
        const resp = await fetch(`${API_BASE}/api/training/prepare-data`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                geojson: { type: currentROI.type, coordinates: currentROI.coordinates },
                year, date_start: dateStart, date_end: dateEnd, sources,
                training_image: trainingImage,
                dataset_name: datasetName
            })
        });

        if (!resp.ok) {
            const err = await resp.json().catch(() => ({}));
            throw new Error(err.detail || `HTTP ${resp.status}`);
        }

        const result = await resp.json();
        activeTasks.add(result.task_id);
        startPolling();
        setStatus('working', '数据准备中...');
        document.getElementById('actionHint').textContent = '训练数据准备中，请等待...';
        document.getElementById('actionHint').style.color = '#ff9800';
    } catch (e) {
        console.error('Prepare data error:', e);
        setStatus('error', '提交失败');
        alert(`提交失败: ${e.message}`);
    }
}

function getSelectedSources() {
    const checks = document.querySelectorAll('.source-check input[type="checkbox"]:checked');
    return Array.from(checks).map(c => c.value);
}

// ==================== 任务轮询 ====================
function startPolling() {
    if (pollingTimer) return;
    pollingTimer = setInterval(pollTasks, 2000);
    pollTasks();
}

function stopPolling() {
    if (pollingTimer) { clearInterval(pollingTimer); pollingTimer = null; }
}

async function pollTasks() {
    try {
        const resp = await fetch(`${API_BASE}/api/tasks`);
        if (!resp.ok) return;
        const data = await resp.json();
        renderTaskList(data.tasks);

        const activeIds = new Set(data.tasks.map(t => t.task_id));
        for (const task of data.tasks) {
            if (activeTasks.has(task.task_id)) {
                if (task.status === 'completed') {
                    activeTasks.delete(task.task_id);
                    onTaskCompleted(task);
                } else if (task.status === 'cancelled') {
                    activeTasks.delete(task.task_id);
                    onTaskCancelled(task);
                } else if (task.status === 'failed' || task.status === 'timeout') {
                    activeTasks.delete(task.task_id);
                    onTaskFailed(task);
                }
            }
        }
        // 清理 activeTasks 中服务端已不存在的任务
        for (const tid of activeTasks) {
            if (!activeIds.has(tid)) {
                if (trainingTaskId === tid) {
                    trainingTaskId = null;
                    document.getElementById('startTrainingBtn').disabled = false;
                    document.getElementById('trainingProgress').style.display = 'none';
                    document.getElementById('trainingMetrics').innerHTML = '';
                }
                activeTasks.delete(tid);
            }
        }
        if (activeTasks.size === 0) stopPolling();
    } catch (e) { console.warn('Poll error:', e); }
}

function onTaskCompleted(task) {
    if (task.task_type === 'training_label_preview' && task.result) {
        renderLabelPreview(task.result);
        setStatus('success', '伪标签预览完成');
    } else if (task.task_type === 'training_data_gen' && task.result) {
        setStatus('success', `完成: ${task.result.num_patches} patches`);
        document.getElementById('actionHint').textContent = `数据已准备: ${task.result.dataset_name}`;
        document.getElementById('actionHint').style.color = '#2e7d32';
        loadDatasetList();
    }
}

function onTaskFailed(task) {
    setStatus('error', task.error || '任务失败');
    document.getElementById('actionHint').textContent = `失败: ${task.error || ''}`;
    document.getElementById('actionHint').style.color = '#c62828';
    alert(`任务失败: ${task.error || '未知错误'}`);
}

function onTaskCancelled(task) {
    setStatus('ready', '就绪');
    document.getElementById('actionHint').textContent = '任务已取消';
    document.getElementById('actionHint').style.color = '#9e9e9e';
    if (trainingTaskId === task.task_id) {
        trainingTaskId = null;
        document.getElementById('startTrainingBtn').disabled = false;
        document.getElementById('trainingProgress').style.display = 'none';
        document.getElementById('trainingMetrics').innerHTML = '';
    }
    // 取消预览/数据准备相关的按钮状态
    document.getElementById('previewLabelsBtn').disabled = true;
    document.getElementById('prepareDataBtn').disabled = true;
}

// ==================== 任务列表渲染 ====================
function renderTaskList(tasks) {
    const container = document.getElementById('taskList');
    if (!tasks || tasks.length === 0) {
        container.innerHTML = '<div class="task-empty">暂无任务</div>';
        return;
    }

    const statusIcons = { pending: '⏳', running: '🔄', completed: '✅', failed: '❌', timeout: '⏱️', cancelled: '🚫' };

    container.innerHTML = tasks.map(task => {
        const icon = statusIcons[task.status] || '❓';
        const pct = Math.round((task.progress || 0) * 100);
        const isActive = task.status === 'pending' || task.status === 'running';
        let bar = '';
        if (task.status === 'running') {
            bar = `<div class="task-progress-bar"><div class="task-progress-fill" style="width:${pct}%"></div></div>
                   <div class="task-progress-text">${task.progress_message || ''}</div>`;
        } else if (task.status === 'failed') {
            bar = `<div class="task-error-text">${task.error || ''}</div>`;
        } else if (task.status === 'cancelled') {
            bar = `<div class="task-cancelled-text">已取消</div>`;
        }
        const actionBtn = isActive
            ? `<button class="task-cancel-btn" onclick="cancelTask('${task.task_id}')" title="取消任务">⏹ 取消</button>`
            : ``;
        return `<div class="task-item task-status-${task.status}">
            <div class="task-item-header">
                <span>${icon}</span><span>${task.description}</span>
                ${actionBtn}
            </div>${bar}
        </div>`;
    }).join('');
}

async function deleteTask(taskId) {
    if (!confirm('确定要删除该任务吗？')) return;
    try {
        const resp = await fetch(`${API_BASE}/api/tasks/${taskId}`, { method: 'DELETE' });
        if (!resp.ok) {
            const err = await resp.json();
            alert('删除失败: ' + (err.detail || '未知错误'));
            return;
        }
        pollTasks();
    } catch (e) {
        alert('删除失败: ' + e.message);
    }
}

async function cancelTask(taskId) {
    if (!confirm('确定要取消该任务吗？')) return;
    try {
        const resp = await fetch(`${API_BASE}/api/tasks/${taskId}/cancel`, { method: 'POST' });
        if (!resp.ok) {
            const err = await resp.json();
            alert('取消失败: ' + (err.detail || '未知错误'));
            return;
        }
        // 不在此处删除 activeTasks — 让 poll 回调 onTaskCancelled 来清理 UI
        if (trainingTaskId === taskId) {
            trainingTaskId = null;
            document.getElementById('startTrainingBtn').disabled = false;
            document.getElementById('trainingProgress').style.display = 'none';
            document.getElementById('trainingMetrics').innerHTML = '';
            document.getElementById('actionHint').textContent = '训练已取消';
            document.getElementById('actionHint').style.color = '#ff9800';
        }
        pollTasks();
    } catch (e) {
        alert('取消失败: ' + e.message);
    }
}

// ==================== 数据集列表 ====================
async function loadDatasetList() {
    try {
        const resp = await fetch(`${API_BASE}/api/training/datasets`);
        const data = await resp.json();
        const container = document.getElementById('datasetList');

        if (!data.datasets || data.datasets.length === 0) {
            container.innerHTML = '<div class="task-empty">暂无已准备数据集</div>';
            return;
        }

        container.innerHTML = data.datasets.map(d => `
            <div class="stored-item">
                <div class="stored-item-info">
                    <span class="stored-item-year">${d.name}</span>
                    <span class="stored-item-stats">${d.num_patches} patches</span>
                    ${d.label_stats ? `<span class="stored-item-stats">水稻: ${(d.label_stats.rice_pct || 0)}% · 不确定: ${(d.label_stats.uncertain_pct || 0)}%</span>` : ''}
                </div>
                <div class="stored-item-actions">
                    <button class="stored-item-btn delete" title="删除" onclick="deleteDataset('${d.name}')">🗑️</button>
                </div>
            </div>
        `).join('');
    } catch (e) { console.warn('Load datasets error:', e); }
}

async function deleteDataset(name) {
    if (!confirm(`确认删除数据集 "${name}"？`)) return;
    try {
        await fetch(`${API_BASE}/api/training/datasets/${encodeURIComponent(name)}`, { method: 'DELETE' });
        loadDatasetList();
        setStatus('success', `已删除 ${name}`);
    } catch (e) {
        alert(`删除失败: ${e.message}`);
    }
}

// ==================== 工具函数 ====================
function expandSection(name) {
    const section = document.querySelector(`.panel-section[data-section="${name}"]`);
    if (section) section.classList.remove('collapsed');
}

function setStatus(status, text) {
    const el = document.getElementById('statusIndicator');
    el.className = `status-badge status-${status}`;
    el.textContent = '● ' + text;
}

// ==================== 训练模型 ====================
let trainingTaskId = null;

async function checkBackendHealth() {
    try {
        const res = await fetch(`${API_BASE}/api/health`);
        if (res.ok) setStatus('ready', '就绪');
    } catch (e) { setStatus('error', '未连接'); }
}

async function loadTrainingDatasets() {
    const sel = document.getElementById('trainDatasetSelect');
    try {
        const resp = await fetch(`${API_BASE}/api/training/datasets`);
        const data = await resp.json();
        sel.innerHTML = '<option value="">-- 选择数据集 --</option>';
        if (data.datasets && data.datasets.length > 0) {
            data.datasets.forEach(d => {
                const opt = document.createElement('option');
                opt.value = d.name;
                opt.textContent = `${d.name} (${d.num_patches} patches)`;
                sel.appendChild(opt);
            });
            document.getElementById('startTrainingBtn').disabled = false;
        } else {
            sel.innerHTML = '<option value="">-- 暂无已准备数据集 --</option>';
            document.getElementById('startTrainingBtn').disabled = true;
        }
    } catch (e) {
        console.warn('Load training datasets error:', e);
        sel.innerHTML = '<option value="">-- 加载失败 --</option>';
    }
}

async function loadBaseWeights() {
    const sel = document.getElementById('baseWeightSelect');
    try {
        const resp = await fetch(`${API_BASE}/api/training/models`);
        const data = await resp.json();
        sel.innerHTML = '<option value="">-- 选择权重 --</option>';
        if (data.models && data.models.length > 0) {
            data.models.forEach(m => {
                const opt = document.createElement('option');
                opt.value = m.path;
                opt.textContent = `${m.name} (${m.size_mb}MB, ${m.arch})`;
                sel.appendChild(opt);
            });
        } else {
            sel.innerHTML = '<option value="">-- 暂无可用权重 --</option>';
        }
    } catch (e) {
        console.warn('Load base weights error:', e);
        sel.innerHTML = '<option value="">-- 加载失败 --</option>';
    }
}

function onTrainModeChange() {
    const mode = document.getElementById('trainModeSelect').value;
    document.getElementById('baseWeightGroup').style.display = mode === 'finetune' ? 'block' : 'none';
}

async function startTraining() {
    const datasetName = document.getElementById('trainDatasetSelect').value;
    if (!datasetName) { alert('请选择训练数据集'); return; }

    const mode = document.getElementById('trainModeSelect').value;
    const baseWeight = document.getElementById('baseWeightSelect').value;

    if (mode === 'finetune' && !baseWeight) { alert('请选择微调用的基础权重'); return; }

    document.getElementById('startTrainingBtn').disabled = true;
    document.getElementById('trainingProgress').style.display = 'block';
    document.getElementById('trainingProgressFill').style.width = '0%';
    document.getElementById('trainingProgressText').textContent = '提交训练任务...';

    const poolChoice = document.getElementById('trainPoolMode')?.value || 'candidate_topk';
    const refinerMode = poolChoice === 'legacy' ? 'legacy' : 'paper';
    const poolMode = poolChoice === 'global_lock' ? 'global_lock' : 'candidate_topk';
    const quantilePool = poolChoice === 'global_lock' ? 'all' : 'train';

    const evalProto = document.getElementById('trainEvalProtocol')?.value || 'q_0.5';
    const probSpace = evalProto.startsWith('p_') ? 'p' : 'q';
    const finalThr = evalProto.endsWith('_li') ? 'li' : '0.5';
    const stabilityEnabled = (document.getElementById('trainStability')?.value === 'true');

    const payload = {
        dataset_name: datasetName,
        arch: document.getElementById('trainArchSelect').value,
        mode: mode,
        base_weight: baseWeight || null,
        rounds: parseInt(document.getElementById('trainRounds').value) || 11,
        epochs: parseInt(document.getElementById('trainEpochs').value) || 9,
        final_epochs: parseInt(document.getElementById('trainFinalEpochs')?.value) || 32,
        batch_size: parseInt(document.getElementById('trainBatchSize').value) || 15,
        lr: parseFloat(document.getElementById('trainLr').value) || 0.0001,
        lr_schedule: document.getElementById('trainLrSchedule')?.value || 'cosine',
        loss_mode: 'paper',
        refiner_mode: refinerMode,
        pool_mode: poolMode,
        quantile_pool: quantilePool,
        untilt: true,
        stability_enabled: stabilityEnabled,
        prob_space: probSpace,
        final_threshold: finalThr,
    };

    try {
        const resp = await fetch(`${API_BASE}/api/training/start`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });
        if (!resp.ok) throw new Error((await resp.json()).detail || `HTTP ${resp.status}`);

        const { task_id } = await resp.json();
        trainingTaskId = task_id;
        activeTasks.add(task_id);
        startPolling();
        setStatus('working', '训练进行中...');
    } catch (e) {
        console.error('Start training error:', e);
        setStatus('error', `训练启动失败: ${e.message}`);
        document.getElementById('startTrainingBtn').disabled = false;
        document.getElementById('trainingProgress').style.display = 'none';
        alert(`训练启动失败: ${e.message}`);
    }
}

// ==================== 任务回调增强 ====================
const origOnTaskCompleted = onTaskCompleted;
onTaskCompleted = function(task) {
    if (task.task_type === 'training' && task.result) {
        const r = task.result;
        document.getElementById('trainingProgressFill').style.width = '100%';
        document.getElementById('trainingProgressText').textContent = '✅ 训练完成';
        document.getElementById('trainingProgressText').style.color = '#2e7d32';

        const m = r.final_metrics || {};
        const fw = r.final_weights || {};
        const diff = r.last_pgplr_diff || {};
        const spaceInfo = `${r.prob_space || 'q'}@${typeof r.final_threshold === 'number' ? r.final_threshold.toFixed(4) : '0.5000'}`;
        const weightInfo = (fw.w_R !== undefined && fw.w_N !== undefined)
            ? `${fw.w_R.toFixed(3)}/${fw.w_N.toFixed(3)}`
            : '-';
        const diffInfo = (diff.change_ratio !== undefined)
            ? `${(diff.change_ratio * 100).toFixed(2)}%`
            : '-';
        document.getElementById('trainingMetrics').innerHTML = `
            <div class="training-metrics-grid">
                <div class="metric-item"><span class="metric-label">Precision</span><span class="metric-value">${(m.precision || 0).toFixed(4)}</span></div>
                <div class="metric-item"><span class="metric-label">Recall</span><span class="metric-value">${(m.recall || 0).toFixed(4)}</span></div>
                <div class="metric-item"><span class="metric-label">F1 (${m.source || 'eval'})</span><span class="metric-value">${(m.f1 || 0).toFixed(4)}</span></div>
                <div class="metric-item"><span class="metric-label">OA / IoU</span><span class="metric-value">${(m.oa || 0).toFixed(3)} / ${(m.iou || m.ioa || 0).toFixed(3)}</span></div>
                <div class="metric-item"><span class="metric-label">空间 &amp; 阈值</span><span class="metric-value">${spaceInfo}</span></div>
                <div class="metric-item"><span class="metric-label">w_R / w_N</span><span class="metric-value">${weightInfo}</span></div>
                <div class="metric-item"><span class="metric-label">末轮变化率</span><span class="metric-value">${diffInfo}</span></div>
                <div class="metric-item"><span class="metric-label">导出权重</span><span class="metric-value" style="font-size:10px;">${r.best_model_path ? r.best_model_path.split(/[/\\]/).pop() : '-'}</span></div>
            </div>`;

        setStatus('success', `训练完成: F1=${(m.f1 || 0).toFixed(4)}`);
        document.getElementById('startTrainingBtn').disabled = false;
        document.getElementById('actionHint').textContent = `训练完成: ${r.best_model_path || ''}`;
        document.getElementById('actionHint').style.color = '#2e7d32';
        loadBaseWeights();
    }
    origOnTaskCompleted(task);
};

const origOnTaskFailed = onTaskFailed;
onTaskFailed = function(task) {
    if (task.task_type === 'training') {
        document.getElementById('trainingProgressFill').style.width = '0%';
        document.getElementById('trainingProgressFill').style.background = '#c62828';
        document.getElementById('trainingProgressText').textContent = `❌ 失败: ${task.error || ''}`;
        document.getElementById('trainingProgressText').style.color = '#c62828';
        document.getElementById('startTrainingBtn').disabled = false;
    }
    origOnTaskFailed(task);
};

// 增强 pollTasks: 训练进度更新
const origRenderTaskList = renderTaskList;
renderTaskList = function(tasks) {
    origRenderTaskList(tasks);

    if (trainingTaskId) {
        const t = tasks.find(x => x.task_id === trainingTaskId);
        if (t && t.status === 'running') {
            const pct = Math.round((t.progress || 0) * 100);
            document.getElementById('trainingProgressFill').style.width = `${pct}%`;
            document.getElementById('trainingProgressText').textContent = t.progress_message || '训练中...';
            document.getElementById('trainingProgressText').style.color = '#ff9800';
            // 从任务列表提取训练指标展示
            if (t.progress_message && t.progress_message.includes('F1=')) {
                const f1Match = t.progress_message.match(/F1=([\d.]+)/);
                if (f1Match) {
                    document.getElementById('trainingMetrics').innerHTML = `
                        <div style="font-size:11px;color:#4fc3f7;">当前 F1: ${f1Match[1]}</div>`;
                }
            }
        }
    }
};

// ==================== 启动 ====================
document.addEventListener('DOMContentLoaded', function() {
    initMap();
    initPanelToggles();
    initSectionToggles();
    initDrawTools();
    initBasemapSwitch();

    document.getElementById('previewLabelsBtn').addEventListener('click', previewLabels);
    document.getElementById('prepareDataBtn').addEventListener('click', prepareTrainingData);

    // 训练相关
    document.getElementById('trainModeSelect').addEventListener('change', onTrainModeChange);
    document.getElementById('startTrainingBtn').addEventListener('click', startTraining);

    checkBackendHealth();
    initAuthUI();
    loadDatasetList();
    loadTrainingDatasets();
    loadBaseWeights();

    console.log('Training mode initialized, API:', API_BASE);
});
