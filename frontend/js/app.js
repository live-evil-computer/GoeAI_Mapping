/**
 * GeoAI Rice Mapping - 前端应用 (GEE 风格)
 * 顶部搜索栏 + 左侧操作面板 + 右侧图层面板 + 全屏地图
 */

// ==================== 配置 ====================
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

// ==================== Toast 通知系统 ====================
let _toastId = 0;

function showToast(type, message, duration) {
    // type: 'success' | 'error' | 'info' | 'warning'
    if (duration === undefined) duration = type === 'error' ? 5000 : 3000;
    
    let container = document.getElementById('toastContainer');
    if (!container) {
        container = document.createElement('div');
        container.id = 'toastContainer';
        container.className = 'toast-container';
        document.body.appendChild(container);
    }
    
    const icons = { success: '✓', error: '✕', info: '●', warning: '⚠' };
    const id = ++_toastId;
    const el = document.createElement('div');
    el.className = `toast toast-${type}`;
    el.dataset.toastId = id;
    el.innerHTML = `<span class="toast-icon">${icons[type] || '●'}</span><span class="toast-body">${message}</span><button class="toast-close" onclick="dismissToast(${id})">×</button>`;
    container.appendChild(el);
    
    setTimeout(() => dismissToast(id), duration);
}

function dismissToast(id) {
    const el = document.querySelector(`[data-toast-id="${id}"]`);
    if (!el) return;
    el.classList.add('toast-leaving');
    setTimeout(() => el.remove(), 300);
}

// ==================== 确认对话框 ====================
function showConfirm(title, message, dangerText) {
    return new Promise(resolve => {
        const overlay = document.createElement('div');
        overlay.className = 'confirm-overlay';
        overlay.innerHTML = `
            <div class="confirm-dialog">
                <div class="confirm-title">${title}</div>
                <div class="confirm-message">${message}</div>
                <div class="confirm-actions">
                    <button class="confirm-btn confirm-btn-cancel" id="confirmCancel">取消</button>
                    <button class="confirm-btn confirm-btn-danger" id="confirmOk">${dangerText || '确定'}</button>
                </div>
            </div>
        `;
        document.body.appendChild(overlay);
        const cleanup = () => overlay.remove();
        overlay.querySelector('#confirmCancel').onclick = () => { cleanup(); resolve(false); };
        overlay.querySelector('#confirmOk').onclick = () => { cleanup(); resolve(true); };
        overlay.querySelector('.confirm-dialog').onclick = e => e.stopPropagation();
    });
}

// ==================== 全局状态 ====================
let map = null;
let drawnItems = null;
let currentROI = null;
let currentLayer = null;
let predictionHeatmapLayer = null;
let predictionBinaryLayer = null;
let embeddingLayer = null;
let baseLayers = {};
let currentBaseLayer = null;
let drawHandler = null;
let searchMarker = null;
let currentDownloadTaskId = null;   // 下载任务的 task_id
let currentPredictTaskId = null;    // 预测任务的 task_id (用于阈值调整)
let hasPredicted = false;           // 是否已执行预测
let currentViewMode = 'heatmap';    // 'heatmap' 或 'binary'
let pollingTimer = null;            // 轮询定时器
let activeTasks = new Set();        // 活跃任务 ID 集合

// ==================== 初始化地图 ====================
function initMap() {
    map = L.map('map', {
        center: [39.2, -122.0],
        zoom: 12,
        zoomControl: false,
        worldCopyJump: true,
        minZoom: 2,
        maxZoom: 18,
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

    map.on('zoomend moveend', function() {
        const z = map.getZoom();
        document.getElementById('zoomDisplay').textContent = z;
        updateScaleDisplay(z);
    });

    document.getElementById('zoomDisplay').textContent = map.getZoom();
    updateScaleDisplay(map.getZoom());
}

function updateScaleDisplay(zoom) {
    const scales = {
        2: '~4000 km', 3: '~2000 km', 4: '~1000 km', 5: '~500 km',
        6: '~200 km', 7: '~100 km', 8: '~50 km', 9: '~25 km',
        10: '~15 km', 11: '~8 km', 12: '~4 km', 13: '~2 km',
        14: '~1 km', 15: '~500 m', 16: '~200 m', 17: '~100 m', 18: '~50 m'
    };
    document.getElementById('scaleDisplay').textContent = scales[zoom] || '~';
}

// ==================== 分区折叠 (GEE 风格) ====================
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

// ==================== 左右面板切换 ====================
function initPanelToggles() {
    document.getElementById('leftPanelToggle').addEventListener('click', function() {
        document.getElementById('leftPanel').classList.toggle('collapsed');
    });

    document.getElementById('rightPanelToggle').addEventListener('click', function() {
        document.getElementById('rightPanel').classList.toggle('collapsed');
    });
}

// ==================== 地理搜索 (Nominatim) ====================
function initGeoSearch() {
    const input = document.getElementById('geoSearchInput');
    const btn = document.getElementById('geoSearchBtn');
    const resultsBox = document.getElementById('searchResults');

    let debounceTimer = null;

    // 输入防抖 (300ms)
    input.addEventListener('input', function() {
        clearTimeout(debounceTimer);
        const q = this.value.trim();
        if (q.length < 2) {
            resultsBox.style.display = 'none';
            return;
        }
        debounceTimer = setTimeout(() => performSearch(q), 300);
    });

    // 回车搜索
    input.addEventListener('keydown', function(e) {
        if (e.key === 'Enter') {
            e.preventDefault();
            clearTimeout(debounceTimer);
            performSearch(this.value.trim());
        }
    });

    // 点击搜索按钮
    btn.addEventListener('click', function() {
        clearTimeout(debounceTimer);
        performSearch(input.value.trim());
    });

    // 点击其他位置关闭下拉
    document.addEventListener('click', function(e) {
        if (!e.target.closest('.search-box') && !e.target.closest('#searchResults')) {
            resultsBox.style.display = 'none';
        }
    });

    async function performSearch(query) {
        if (!query) {
            resultsBox.style.display = 'none';
            return;
        }
        try {
            const url = `https://nominatim.openstreetmap.org/search?format=json&q=${encodeURIComponent(query)}&limit=6&accept-language=zh-CN`;
            const resp = await fetch(url);
            const data = await resp.json();
            displaySearchResults(data);
        } catch (e) {
            console.warn('Search failed:', e);
            resultsBox.innerHTML = '<div class="search-results-empty">搜索失败，请稍后重试</div>';
            resultsBox.style.display = 'block';
        }
    }

    function displaySearchResults(items) {
        if (!items || items.length === 0) {
            resultsBox.innerHTML = '<div class="search-results-empty">未找到匹配地点</div>';
            resultsBox.style.display = 'block';
            return;
        }

        resultsBox.innerHTML = items.map((item, idx) => `
            <div class="search-result-item" data-idx="${idx}">
                <div class="search-result-name">${item.display_name.split(',')[0]}</div>
                <div class="search-result-meta">${item.display_name}</div>
            </div>
        `).join('');

        resultsBox.style.display = 'block';

        resultsBox.querySelectorAll('.search-result-item').forEach((el, idx) => {
            el.addEventListener('click', function() {
                const item = items[idx];
                const lat = parseFloat(item.lat);
                const lon = parseFloat(item.lon);
                const zoom = item.boundingbox
                    ? Math.min(15, Math.max(8, Math.floor(Math.log2(360 / (parseFloat(item.boundingbox[1]) - parseFloat(item.boundingbox[0]))))))
                    : 10;

                // 移除旧搜索标记
                if (searchMarker) map.removeLayer(searchMarker);
                searchMarker = L.marker([lat, lon], {
                    icon: L.divIcon({ html: '📍', className: 'search-marker', iconSize: [24, 24] })
                }).addTo(map);

                map.flyTo([lat, lon], zoom, { duration: 1.2 });
                resultsBox.style.display = 'none';
                input.value = item.display_name.split(',')[0];
            });
        });
    }
}

// ==================== ROI 绘制 ====================
function initDrawTools() {
    document.getElementById('drawRectangle').addEventListener('click', function() {
        if (drawHandler) drawHandler.disable();
        drawHandler = new L.Draw.Rectangle(map, {
            shapeOptions: { color: '#1565c0', fillColor: '#1565c0', fillOpacity: 0.12, weight: 2 }
        });
        drawHandler.enable();
        setActiveDrawBtn(this);
    });

    document.getElementById('drawPolygon').addEventListener('click', function() {
        if (drawHandler) drawHandler.disable();
        drawHandler = new L.Draw.Polygon(map, {
            allowIntersection: false,
            shapeOptions: { color: '#1565c0', fillColor: '#1565c0', fillOpacity: 0.12, weight: 2 }
        });
        drawHandler.enable();
        setActiveDrawBtn(this);
    });

    document.getElementById('clearDrawing').addEventListener('click', function() {
        clearDrawing();
        setActiveDrawBtn(null);
    });

    map.on(L.Draw.Event.CREATED, function(e) {
        const geojson = e.layer.toGeoJSON().geometry;
        applyROIGeometry(geojson, e.layer);
    });

    // 上传 GeoJSON
    document.getElementById('uploadGeoJSONBtn').addEventListener('click', function() {
        document.getElementById('geoJSONInput').click();
    });
    document.getElementById('geoJSONInput').addEventListener('change', handleGeoJSONUpload);
}

function handleGeoJSONUpload(e) {
    const file = e.target.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = function(evt) {
        try {
            const data = JSON.parse(evt.target.result);

            // 提取 geometry（兼容 FeatureCollection 和 Feature）
            let geometry = null;
            if (data.type === 'FeatureCollection' && data.features && data.features.length > 0) {
                geometry = data.features[0].geometry;
            } else if (data.type === 'Feature' && data.geometry) {
                geometry = data.geometry;
            } else if (data.type === 'Polygon' || data.type === 'MultiPolygon') {
                geometry = data;
            }

            if (!geometry || (geometry.type !== 'Polygon' && geometry.type !== 'MultiPolygon')) {
                showToast('error', '无效的 GeoJSON：仅支持 Polygon 或 MultiPolygon 类型');
                return;
            }

            // 校验坐标
            if (!geometry.coordinates || geometry.coordinates.length === 0) {
                showToast('error', '无效的 GeoJSON：缺少坐标数据');
                return;
            }

            applyROIGeometry(geometry);
            showToast('success', `已加载 GeoJSON: ${file.name}`);

        } catch (err) {
            showToast('error', `GeoJSON 解析失败: ${err.message}`);
        }
    };
    reader.readAsText(file);
    // 重置 input 以便重复上传同一文件
    e.target.value = '';
}

// 应用 ROI 区域 (绘图/上传/示例区域共用)，并推进到下一步
function applyROIGeometry(geometry, existingLayer) {
    drawnItems.clearLayers();
    if (existingLayer) {
        currentLayer = existingLayer;
        drawnItems.addLayer(currentLayer);
    } else {
        currentLayer = L.geoJSON(geometry, {
            style: { color: '#22d3ee', fillColor: '#22d3ee', fillOpacity: 0.12, weight: 2 }
        }).addTo(drawnItems);
    }
    currentROI = geometry;
    updateROIInfo(geometry);

    document.getElementById('previewBtn').disabled = false;
    document.getElementById('fetchEmbBtn').disabled = false;
    document.getElementById('predictBtn').disabled = true;
    currentDownloadTaskId = null;
    currentPredictTaskId = null;
    hasPredicted = false;
    document.getElementById('predictHint').textContent = '区域已选好：可以先预览，或直接下载 64 波段数据';
    document.getElementById('predictHint').style.color = '#aaa';

    // 上一轮结果先隐藏
    const resultSection = document.getElementById('resultSection');
    if (resultSection) resultSection.classList.add('collapsible-hidden');
    document.getElementById('saveResultBtn').disabled = true;

    map.fitBounds(currentLayer.getBounds(), { padding: [80, 80] });
    onROIReady();
}

function expandSection(name) {
    const section = document.querySelector(`.panel-section[data-section="${name}"]`);
    if (section) section.classList.remove('collapsed');
}

function setActiveDrawBtn(activeBtn) {
    document.querySelectorAll('.left-panel .tool-btn').forEach(b => b.classList.remove('active'));
    if (activeBtn) activeBtn.classList.add('active');
}

function clearDrawing() {
    // 如果有ROI或结果，先确认
    if (currentROI || predictionHeatmapLayer || predictionBinaryLayer || embeddingLayer) {
        showConfirm('清除研究区域', '确定要清除当前绘制的区域和所有显示结果吗？', '清除')
            .then(confirmed => {
                if (confirmed) _doClearDrawing();
            });
    } else {
        _doClearDrawing();
    }
}

function _doClearDrawing() {
    drawnItems.clearLayers();
    currentROI = null;
    currentLayer = null;
    if (predictionHeatmapLayer) { map.removeLayer(predictionHeatmapLayer); predictionHeatmapLayer = null; }
    if (predictionBinaryLayer) { map.removeLayer(predictionBinaryLayer); predictionBinaryLayer = null; }
    if (embeddingLayer) { map.removeLayer(embeddingLayer); embeddingLayer = null; }
    document.getElementById('roiSection').style.display = 'none';
    document.getElementById('previewBtn').disabled = true;
    document.getElementById('fetchEmbBtn').disabled = true;
    document.getElementById('predictBtn').disabled = true;
    currentDownloadTaskId = null;
    currentPredictTaskId = null;
    hasPredicted = false;
    currentViewMode = 'heatmap';
    setViewMode('heatmap');
    stopPolling();
    document.getElementById('predictHint').textContent = '请先绘制 ROI 区域';
    document.getElementById('predictHint').style.color = '#aaa';
    document.getElementById('resultSection').classList.add('collapsible-hidden');
    document.getElementById('opacitySection').classList.add('collapsible-hidden');
    document.getElementById('overlayList').innerHTML = '<div class="layer-item-empty">暂无图层</div>';
    if (drawHandler) { drawHandler.disable(); drawHandler = null; }
    resetWorkflowState();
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
        <div class="info-row"><span class="info-label">北界 N</span><span class="info-value">${north.toFixed(4)}°</span></div>
        <div class="info-row"><span class="info-label">南界 S</span><span class="info-value">${south.toFixed(4)}°</span></div>
        <div class="info-row"><span class="info-label">东界 E</span><span class="info-value">${east.toFixed(4)}°</span></div>
        <div class="info-row"><span class="info-label">西界 W</span><span class="info-value">${west.toFixed(4)}°</span></div>
        <div class="info-row"><span class="info-label">面积</span><span class="info-value">${areaKm2.toFixed(2)} km²</span></div>
        <div class="info-row"><span class="info-label">类型</span><span class="info-value">${geojson.type}</span></div>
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
            const val = this.value;
            currentBaseLayer = baseLayers[val];
            currentBaseLayer.addTo(map);
            if (embeddingLayer) embeddingLayer.bringToFront();
            if (predictionHeatmapLayer) predictionHeatmapLayer.bringToFront();
            if (predictionBinaryLayer) predictionBinaryLayer.bringToFront();
        });
    });
}

// ==================== 透明度滑块 ====================
function initOpacitySlider() {
    const slider = document.getElementById('opacitySlider');
    const display = document.getElementById('opacityValue');
    const layerSelect = document.getElementById('opacityLayerSelect');

    slider.addEventListener('input', function() {
        const opacity = parseInt(this.value) / 100;
        display.textContent = this.value + '%';
        const target = layerSelect.value;
        if (target === 'embedding' && embeddingLayer) {
            embeddingLayer.setOpacity(opacity);
        } else if (target === 'prediction' && predictionHeatmapLayer) {
            predictionHeatmapLayer.setOpacity(opacity);
        } else if (target === 'binary' && predictionBinaryLayer) {
            predictionBinaryLayer.setOpacity(opacity);
        } else if (target === 'all') {
            if (embeddingLayer) embeddingLayer.setOpacity(opacity);
            if (predictionHeatmapLayer) predictionHeatmapLayer.setOpacity(opacity);
            if (predictionBinaryLayer) predictionBinaryLayer.setOpacity(opacity);
        }
    });

    layerSelect.addEventListener('change', function() {
        const target = this.value;
        let opacity = 0.7;
        if (target === 'embedding' && embeddingLayer) opacity = embeddingLayer.options.opacity || 0.7;
        else if (target === 'prediction' && predictionHeatmapLayer) opacity = predictionHeatmapLayer.options.opacity || 0.7;
        else if (target === 'binary' && predictionBinaryLayer) opacity = predictionBinaryLayer.options.opacity || 0.7;
        const pct = Math.round(opacity * 100);
        slider.value = pct;
        display.textContent = pct + '%';
    });
}

// ==================== 阈值滑块 ====================
function initThresholdSlider() {
    const slider = document.getElementById('thresholdSlider');
    const display = document.getElementById('thresholdValue');
    // 拖动时仅更新显示值
    slider.addEventListener('input', function() {
        display.textContent = parseFloat(this.value).toFixed(2);
    });
    // 松开后触发阈值重新分类 (仅在已预测时)
    slider.addEventListener('change', function() {
        if (hasPredicted && currentPredictTaskId) {
            // 阈值改变后自动切换到二元分类视图
            setViewMode('binary');
            applyThreshold('binary');
        }
    });
}

// ==================== 视图模式切换 ====================
function initViewModeToggle() {
    document.getElementById('viewHeatmapBtn').addEventListener('click', function() {
        if (!hasPredicted) return;
        setViewMode('heatmap');
        applyThreshold('heatmap');
    });
    document.getElementById('viewBinaryBtn').addEventListener('click', function() {
        if (!hasPredicted) return;
        setViewMode('binary');
        applyThreshold('binary');
    });
}

function setViewMode(mode) {
    currentViewMode = mode;
    document.getElementById('viewHeatmapBtn').classList.toggle('active', mode === 'heatmap');
    document.getElementById('viewBinaryBtn').classList.toggle('active', mode === 'binary');
}

// ==================== 应用阈值 (无需重新推理, 非阻塞) ====================
async function applyThreshold(mode) {
    if (!currentPredictTaskId) return;
    const threshold = parseFloat(document.getElementById('thresholdSlider').value);

    // 非阻塞: 仅状态栏 + 阈值旁小 spinner
    const spinner = document.getElementById('thresholdSpinner');
    if (spinner) spinner.style.display = 'inline';
    setStatus('working', mode === 'heatmap' ? '生成热力图...' : `阈值 ${threshold.toFixed(2)}`);

    try {
        const response = await fetch(`${API_BASE}/api/threshold-from-task`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                task_id: currentPredictTaskId,
                threshold: threshold,
                mode: mode
            })
        });

        if (!response.ok) {
            const err = await response.json().catch(() => ({}));
            throw new Error(err.detail || `HTTP ${response.status}`);
        }

        const result = await response.json();
        if (result.status === 'success') {
            if (mode === 'heatmap') {
                // 更新热力图图层 (不变动二元分类图层)
                if (predictionHeatmapLayer) map.removeLayer(predictionHeatmapLayer);
                if (result.prediction_image && result.bounds) {
                    const imageUrl = `data:image/png;base64,${result.prediction_image}`;
                    const bounds = [
                        [result.bounds.south, result.bounds.west],
                        [result.bounds.north, result.bounds.east]
                    ];
                    const opacityVal = parseInt(document.getElementById('opacitySlider').value) / 100;
                    predictionHeatmapLayer = L.imageOverlay(imageUrl, bounds, {
                        opacity: opacityVal,
                        interactive: false
                    }).addTo(map);
                    predictionHeatmapLayer.bringToFront();
                    if (predictionBinaryLayer) predictionBinaryLayer.bringToFront();
                }
            } else {
                // 更新二元分类图层 (不变动热力图图层)
                if (predictionBinaryLayer) map.removeLayer(predictionBinaryLayer);
                if (result.prediction_image && result.bounds) {
                    const imageUrl = `data:image/png;base64,${result.prediction_image}`;
                    const bounds = [
                        [result.bounds.south, result.bounds.west],
                        [result.bounds.north, result.bounds.east]
                    ];
                    const opacityVal = parseInt(document.getElementById('opacitySlider').value) / 100;
                    predictionBinaryLayer = L.imageOverlay(imageUrl, bounds, {
                        opacity: opacityVal,
                        interactive: false
                    }).addTo(map);
                    predictionBinaryLayer.bringToFront();
                }
            }

            updateLayerPanel();
            updateResultStats(result);
            setStatus('success', mode === 'heatmap' ? '热力图' : `阈值 ${threshold.toFixed(2)}`);
        } else {
            throw new Error(result.message || '更新失败');
        }
    } catch (error) {
        console.error('Apply threshold error:', error);
        setStatus('error', '更新失败');
    } finally {
        if (spinner) spinner.style.display = 'none';
    }
}

// ==================== 预览影像 (3波段, 异步任务) ====================
async function previewImagery() {
    if (!currentROI) return;
    const year = parseInt(document.getElementById('yearSelect').value);

    document.getElementById('tasksSection').classList.remove('collapsible-hidden');
    expandSection('actions');
    setStatus('working', '提交预览任务...');

    try {
        const response = await fetch(`${API_BASE}/api/tasks/preview`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                geojson: { type: currentROI.type, coordinates: currentROI.coordinates },
                year: year
            })
        });

        if (!response.ok) {
            const err = await response.json().catch(() => ({}));
            throw new Error(err.detail || `HTTP ${response.status}`);
        }

        const result = await response.json();
        activeTasks.add(result.task_id);
        startPolling();
        setStatus('working', '预览中...');

        document.getElementById('predictHint').textContent = 'RGB 预览获取中...';
        document.getElementById('predictHint').style.color = '#ff9800';
    } catch (error) {
        console.error('Submit preview error:', error);
        setStatus('error', '提交失败');
        showToast('error', `提交预览任务失败: ${error.message}`);
    }
}

// ==================== 下载64波段影像 (异步任务) ====================
async function fetchEmbedding() {
    if (!currentROI) return;
    const year = parseInt(document.getElementById('yearSelect').value);

    // 重置预测状态
    currentDownloadTaskId = null;
    currentPredictTaskId = null;
    hasPredicted = false;
    currentViewMode = 'heatmap';
    setViewMode('heatmap');
    document.getElementById('predictBtn').disabled = true;
    document.getElementById('saveResultBtn').disabled = true;
    if (predictionHeatmapLayer) { map.removeLayer(predictionHeatmapLayer); predictionHeatmapLayer = null; }
    if (predictionBinaryLayer) { map.removeLayer(predictionBinaryLayer); predictionBinaryLayer = null; }

    // 显示任务进度
    document.getElementById('tasksSection').classList.remove('collapsible-hidden');
    expandSection('actions');
    setStatus('working', '提交下载任务...');

    try {
        const response = await fetch(`${API_BASE}/api/tasks/download`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                geojson: { type: currentROI.type, coordinates: currentROI.coordinates },
                year: year
            })
        });

        if (!response.ok) {
            const err = await response.json().catch(() => ({}));
            throw new Error(err.detail || `HTTP ${response.status}`);
        }

        const result = await response.json();
        currentDownloadTaskId = result.task_id;
        activeTasks.add(result.task_id);
        startPolling();
        setStatus('working', '下载中...');

        document.getElementById('predictHint').textContent = '影像下载中，请等待...';
        document.getElementById('predictHint').style.color = '#ff9800';
    } catch (error) {
        console.error('Submit download error:', error);
        setStatus('error', '提交失败');
        showToast('error', `提交下载任务失败: ${error.message}`);
    }
}

// ==================== 预测 (异步任务) ====================
async function runPrediction() {
    if (!currentDownloadTaskId) {
        showToast('warning', '请先下载影像');
        return;
    }

    setStatus('working', '提交预测任务...');
    document.getElementById('predictBtn').classList.remove('cta-attention');
    document.getElementById('tasksSection').classList.remove('collapsible-hidden');
    expandSection('actions');

    try {
        const response = await fetch(`${API_BASE}/api/tasks/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                download_task_id: currentDownloadTaskId
            })
        });

        if (!response.ok) {
            const err = await response.json().catch(() => ({}));
            throw new Error(err.detail || `HTTP ${response.status}`);
        }

        const result = await response.json();
        currentPredictTaskId = result.task_id;
        activeTasks.add(result.task_id);
        startPolling();
        setStatus('working', '预测中...');
    } catch (error) {
        console.error('Submit predict error:', error);
        setStatus('error', '提交失败');
        showToast('error', `提交预测任务失败: ${error.message}`);
    }
}

// ==================== 任务轮询 ====================
function startPolling() {
    if (pollingTimer) return;
    pollingTimer = setInterval(pollTasks, 2000);
    pollTasks();
}

function stopPolling() {
    if (pollingTimer) {
        clearInterval(pollingTimer);
        pollingTimer = null;
    }
}

async function pollTasks() {
    try {
        const response = await fetch(`${API_BASE}/api/tasks`);
        if (!response.ok) return;
        const data = await response.json();

        renderTaskList(data.tasks);

        let stillActive = false;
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
                } else {
                    stillActive = true;
                }
            }
        }
        // 清理 activeTasks 中服务端已不存在的任务（如被其他方式取消）
        for (const tid of activeTasks) {
            if (!activeIds.has(tid)) {
                activeTasks.delete(tid);
            }
        }

        if (activeTasks.size === 0 && !stillActive) {
            stopPolling();
        }
    } catch (e) {
        console.warn('Poll error:', e);
    }
}

function onTaskCompleted(task) {
    if (task.task_type === 'preview') {
        if (task.result && task.result.embedding_image) {
            displayEmbeddingResult(task.result);
        }
        document.getElementById('predictHint').textContent = '预览已显示，请下载64波段影像以进行预测';
        document.getElementById('predictHint').style.color = '#1565c0';
        setStatus('success', '预览完成');
    } else if (task.task_type === 'download') {
        if (task.result && task.result.embedding_image) {
            displayEmbeddingResult(task.result);
        }
        document.getElementById('predictBtn').disabled = false;
        document.getElementById('predictHint').textContent = '影像已下载，现在点击③开始预测';
        document.getElementById('predictHint').style.color = '#2e7d32';
        setStatus('success', '下载完成');
        workflowOnDownloadDone();
    } else if (task.task_type === 'predict') {
        if (task.result) {
            hasPredicted = true;
            currentPredictTaskId = task.task_id;
            currentViewMode = 'heatmap';
            setViewMode('heatmap');
            displayPredictionResult(task.result);
            document.getElementById('saveResultBtn').disabled = false;
            setStatus('success', '预测完成');
            workflowOnPredictDone();
        }
    }
}

function onTaskFailed(task) {
    setStatus('error', task.error || '任务失败');
    const typeLabels = { preview: '预览', download: '下载', predict: '预测' };
    const label = typeLabels[task.task_type] || '任务';
    showToast('error', `${label}失败: ${task.error || '未知错误'}`);
    const hintEl = document.getElementById('predictHint');
    if (hintEl) {
        hintEl.textContent = `${label}失败: ${task.error || ''}`;
        hintEl.style.color = '#c62828';
    }
}

function onTaskCancelled(task) {
    setStatus('ready', '就绪');
    const hintEl = document.getElementById('predictHint');
    if (hintEl) {
        hintEl.textContent = '请先绘制 ROI 区域';
        hintEl.style.color = '#aaa';
    }
    // 重置按钮状态 (ROI 还在时允许用户重试)
    const hasRoi = !!currentROI;
    document.getElementById('previewBtn').disabled = !hasRoi;
    document.getElementById('fetchEmbBtn').disabled = !hasRoi;
    document.getElementById('predictBtn').disabled = true;
    document.getElementById('saveResultBtn').disabled = true;
    // 清除任务相关的 task_id 标记
    if (task.task_type === 'download' && currentDownloadTaskId === task.task_id) {
        currentDownloadTaskId = null;
    }
    if (task.task_type === 'predict' && currentPredictTaskId === task.task_id) {
        currentPredictTaskId = null;
    }
}

// ==================== 任务列表渲染 ====================
function renderTaskList(tasks) {
    const container = document.getElementById('taskList');
    if (!tasks || tasks.length === 0) {
        container.innerHTML = '<div class="task-empty">暂无任务</div>';
        return;
    }

    const statusIcons = {
        pending: '⏳', running: '🔄', completed: '✅',
        failed: '❌', timeout: '⏱️', cancelled: '🚫'
    };
    const typeIcons = { preview: '👁️', download: '📥', predict: '🔬' };

    container.innerHTML = tasks.map(task => {
        const statusClass = `task-status-${task.status}`;
        const statusIcon = statusIcons[task.status] || '❓';
        const typeIcon = typeIcons[task.task_type] || '📋';
        const progressPct = Math.round((task.progress || 0) * 100);
        const isActive = task.status === 'pending' || task.status === 'running';

        let progressHtml = '';
        if (task.status === 'running' || task.status === 'pending') {
            progressHtml = `
                <div class="task-progress-bar">
                    <div class="task-progress-fill" style="width:${progressPct}%"></div>
                </div>
                <div class="task-progress-text">${task.progress_message || ''}</div>
            `;
        } else if (task.status === 'failed' || task.status === 'timeout') {
            progressHtml = `<div class="task-error-text">${task.error || '未知错误'}</div>`;
        } else if (task.status === 'completed') {
            const msg = task.result?.message || '完成';
            progressHtml = `<div class="task-success-text">${msg}</div>`;
        } else if (task.status === 'cancelled') {
            progressHtml = `<div class="task-cancelled-text">已取消</div>`;
        }

        const actionBtn = isActive
            ? `<button class="task-cancel-btn" onclick="cancelTask('${task.task_id}')" title="取消任务">⏹ 取消</button>`
            : '';

        return `
            <div class="task-item ${statusClass}" data-task-id="${task.task_id}">
                <div class="task-item-header">
                    <span class="task-type-icon">${typeIcon}</span>
                    <span class="task-desc">${task.description}</span>
                    ${actionBtn}
                    <span class="task-status-icon">${statusIcon}</span>
                </div>
                ${progressHtml}
            </div>
        `;
    }).join('');
}

async function deleteTask(taskId) {
    if (!confirm('确定要删除该任务吗？')) return;
    try {
        const resp = await fetch(`${API_BASE}/api/tasks/${taskId}`, { method: 'DELETE' });
        if (!resp.ok) {
            const err = await resp.json();
            showToast('error', err.detail || '删除失败');
            return;
        }
        showToast('success', '任务已删除');
        pollTasks();
    } catch (e) {
        showToast('error', `删除失败: ${e.message}`);
    }
}

async function cancelTask(taskId) {
    if (!confirm('确定要取消该任务吗？')) return;
    try {
        const resp = await fetch(`${API_BASE}/api/tasks/${taskId}/cancel`, { method: 'POST' });
        if (!resp.ok) {
            const err = await resp.json();
            showToast('error', err.detail || '取消失败');
            return;
        }
        showToast('success', '任务已取消');
        // 不在此处删除 activeTasks — 让 poll 回调 onTaskCancelled 来清理 UI
        pollTasks();
    } catch (e) {
        showToast('error', `取消失败: ${e.message}`);
    }
}

// ==================== 显示Embedding结果 ====================
function displayEmbeddingResult(result) {
    if (embeddingLayer) map.removeLayer(embeddingLayer);

    if (result.embedding_image && result.bounds) {
        const imageUrl = `data:image/png;base64,${result.embedding_image}`;
        const bounds = [
            [result.bounds.south, result.bounds.west],
            [result.bounds.north, result.bounds.east]
        ];

        embeddingLayer = L.imageOverlay(imageUrl, bounds, {
            opacity: 0.8,
            interactive: false
        }).addTo(map);

        embeddingLayer.bringToFront();
        if (predictionHeatmapLayer) predictionHeatmapLayer.bringToFront();
        if (predictionBinaryLayer) predictionBinaryLayer.bringToFront();
        map.fitBounds(bounds, { padding: [80, 80] });

        updateLayerPanel();
        // 确保右侧面板可见
        document.getElementById('rightPanel').classList.remove('collapsed');
    }
}

// ==================== 显示预测结果 ====================
function displayPredictionResult(result) {
    if (result.embedding_image && result.bounds) {
        if (embeddingLayer) map.removeLayer(embeddingLayer);
        const embUrl = `data:image/png;base64,${result.embedding_image}`;
        const bounds = [
            [result.bounds.south, result.bounds.west],
            [result.bounds.north, result.bounds.east]
        ];
        embeddingLayer = L.imageOverlay(embUrl, bounds, {
            opacity: 0.8,
            interactive: false
        }).addTo(map);
    }

    // 显示热力图图层 (默认)
    if (predictionHeatmapLayer) map.removeLayer(predictionHeatmapLayer);
    predictionHeatmapLayer = null;

    if (result.prediction_image && result.bounds) {
        const imageUrl = `data:image/png;base64,${result.prediction_image}`;
        const bounds = [
            [result.bounds.south, result.bounds.west],
            [result.bounds.north, result.bounds.east]
        ];
        const opacityVal = parseInt(document.getElementById('opacitySlider').value) / 100;
        predictionHeatmapLayer = L.imageOverlay(imageUrl, bounds, {
            opacity: opacityVal,
            interactive: false
        }).addTo(map);
        predictionHeatmapLayer.bringToFront();
        map.fitBounds(bounds, { padding: [80, 80] });
    }

    // 清空旧的二元分类图层 (预测完成后需重新点击分类)
    if (predictionBinaryLayer) { map.removeLayer(predictionBinaryLayer); predictionBinaryLayer = null; }

    updateLayerPanel();
    document.getElementById('rightPanel').classList.remove('collapsed');

    const section = document.getElementById('resultSection');
    section.classList.remove('collapsible-hidden');
    section.classList.remove('collapsed');
    updateResultStats(result);
}

// ==================== 更新结果统计 ====================
function updateResultStats(result) {
    const content = document.getElementById('resultContent');
    let html = '';
    if (result.stats) {
        const s = result.stats;
        const totalAreaKm2 = s.rice_ratio > 0 ? (s.rice_area_km2 / s.rice_ratio) : 0;
        html += `<div class="result-row"><span class="label">总面积</span><span class="val">${totalAreaKm2.toFixed(2)} km²</span></div>`;
        html += `<div class="result-row"><span class="label">总像元</span><span class="val">${s.total_pixels.toLocaleString()}</span></div>`;
        html += `<div class="result-row"><span class="label">水稻面积</span><span class="val highlight">${s.rice_area_km2.toFixed(2)} km²</span></div>`;
        html += `<div class="result-row"><span class="label">水稻像元</span><span class="val highlight">${s.rice_pixels.toLocaleString()}</span></div>`;
        html += `<div class="result-row"><span class="label">水稻占比</span><span class="val highlight">${(s.rice_ratio * 100).toFixed(2)}%</span></div>`;
    }
    content.innerHTML = html;
}

// ==================== 图层面板更新 ====================
function updateLayerPanel() {
    const opacitySection = document.getElementById('opacitySection');
    opacitySection.classList.remove('collapsible-hidden');

    let html = '';

    if (embeddingLayer) {
        html += `
            <label class="layer-item">
                <input type="checkbox" id="toggleEmbedding" checked>
                <span class="layer-name">🛰️ Satellite Embedding</span>
                <span class="layer-desc">A01(R) A16(G) A09(B)</span>
            </label>
        `;
    }

    if (predictionHeatmapLayer) {
        html += `
            <label class="layer-item">
                <input type="checkbox" id="toggleHeatmap" checked>
                <span class="layer-name">🌡️ 概率热力图</span>
                <span class="layer-desc">概率热力图 (蓝→红)</span>
            </label>
        `;
    }

    if (predictionBinaryLayer) {
        html += `
            <label class="layer-item">
                <input type="checkbox" id="toggleBinary" checked>
                <span class="layer-name">🌾 水稻预测结果</span>
                <span class="layer-desc">绿色 = 水稻区域</span>
            </label>
        `;
    }

    if (!embeddingLayer && !predictionHeatmapLayer && !predictionBinaryLayer) {
        html = '<div class="layer-item-empty">暂无图层</div>';
    }

    document.getElementById('overlayList').innerHTML = html;

    if (embeddingLayer) {
        document.getElementById('toggleEmbedding').addEventListener('change', function() {
            if (this.checked) {
                embeddingLayer.addTo(map);
                embeddingLayer.bringToFront();
                if (predictionHeatmapLayer) predictionHeatmapLayer.bringToFront();
                if (predictionBinaryLayer) predictionBinaryLayer.bringToFront();
            } else {
                map.removeLayer(embeddingLayer);
            }
        });
    }

    if (predictionHeatmapLayer) {
        document.getElementById('toggleHeatmap').addEventListener('change', function() {
            if (this.checked) {
                predictionHeatmapLayer.addTo(map);
                predictionHeatmapLayer.bringToFront();
                if (predictionBinaryLayer) predictionBinaryLayer.bringToFront();
            } else {
                map.removeLayer(predictionHeatmapLayer);
            }
        });
    }

    if (predictionBinaryLayer) {
        document.getElementById('toggleBinary').addEventListener('change', function() {
            if (this.checked) {
                predictionBinaryLayer.addTo(map);
                predictionBinaryLayer.bringToFront();
            } else {
                map.removeLayer(predictionBinaryLayer);
            }
        });
    }

    const select = document.getElementById('opacityLayerSelect');
    let options = '<option value="all">全部图层</option>';
    if (embeddingLayer) options += '<option value="embedding">Embedding</option>';
    if (predictionHeatmapLayer) options += '<option value="prediction">概率热力图</option>';
    if (predictionBinaryLayer) options += '<option value="binary">水稻分类</option>';
    select.innerHTML = options;
}

// ==================== 加载遮罩 ====================
function showLoading(text, subtext) {
    document.getElementById('loadingText').textContent = text || '正在处理...';
    document.getElementById('loadingSubtext').textContent = subtext || '';
    document.getElementById('loadingOverlay').style.display = 'flex';
}

function updateLoading(text, subtext) {
    document.getElementById('loadingText').textContent = text || '正在处理...';
    document.getElementById('loadingSubtext').textContent = subtext || '';
}

function hideLoading() {
    document.getElementById('loadingOverlay').style.display = 'none';
}

// ==================== 状态指示 ====================
function setStatus(status, text) {
    const el = document.getElementById('statusIndicator');
    el.className = `status-badge status-${status}`;
    el.textContent = '● ' + text;
}

// ==================== 健康检查 ====================
async function checkBackendHealth() {
    try {
        const res = await fetch(`${API_BASE}/api/health`);
        if (res.ok) {
            setStatus('ready', '就绪');
            console.log('Backend connected');
        }
    } catch (e) {
        setStatus('error', '未连接');
        console.warn('Backend unreachable:', e);
    }
}

// ==================== 模型选择 ====================
async function loadModelList() {
    try {
        const response = await fetch(`${API_BASE}/api/models`);
        if (!response.ok) return;
        const data = await response.json();

        const archSelect = document.getElementById('archSelect');
        const weightSelect = document.getElementById('weightSelect');

        // 填充架构列表
        archSelect.innerHTML = '';
        for (const arch of data.architectures) {
            const opt = document.createElement('option');
            opt.value = arch.name;
            opt.textContent = arch.name;
            archSelect.appendChild(opt);
        }

        // 设置当前架构
        if (data.current && data.current.arch) {
            archSelect.value = data.current.arch;
        }

        // 根据当前架构填充权重列表
        populateWeights(data.architectures, data.current);
    } catch (e) {
        console.warn('Load model list error:', e);
        document.getElementById('archSelect').innerHTML = '<option value="">加载失败</option>';
    }
}

function populateWeights(architectures, current) {
    const weightSelect = document.getElementById('weightSelect');
    const modelHint = document.getElementById('modelHint');
    const currentArch = document.getElementById('archSelect').value;

    weightSelect.innerHTML = '';

    const arch = architectures.find(a => a.name === currentArch);
    if (arch && arch.weights && arch.weights.length > 0) {
        for (const w of arch.weights) {
            const opt = document.createElement('option');
            opt.value = w.filename;
            opt.textContent = `${w.filename} (${w.size_mb}MB)`;
            weightSelect.appendChild(opt);
        }

        // 设置当前权重
        if (current && current.arch === currentArch && current.weight) {
            weightSelect.value = current.weight;
        }

        modelHint.textContent = '选择架构和权重后自动切换';
    } else {
        weightSelect.innerHTML = '<option value="">暂无权重文件</option>';
        modelHint.textContent = '该架构目录下无 .pth 权重文件';
    }
}

async function onArchChange() {
    // 架构切换后，重新获取完整列表以更新权重
    try {
        const response = await fetch(`${API_BASE}/api/models`);
        if (!response.ok) return;
        const data = await response.json();
        populateWeights(data.architectures, data.current);
        // 自动选择
        await selectModel();
    } catch (e) {
        console.warn('Arch change error:', e);
    }
}

async function onWeightChange() {
    await selectModel();
}

async function selectModel() {
    const arch = document.getElementById('archSelect').value;
    const weight = document.getElementById('weightSelect').value;
    if (!arch || !weight) return;

    const modelHint = document.getElementById('modelHint');
    modelHint.textContent = '切换模型中...';
    modelHint.style.color = '#ff9800';

    try {
        const response = await fetch(`${API_BASE}/api/models/select`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ arch, weight })
        });

        if (!response.ok) {
            const err = await response.json().catch(() => ({}));
            throw new Error(err.detail || `HTTP ${response.status}`);
        }

        const result = await response.json();
        if (result.status === 'success') {
            modelHint.textContent = `当前: ${arch}/${weight}`;
            modelHint.style.color = '#2e7d32';
            console.log(`Model switched to: ${arch}/${weight}`);
        }
    } catch (error) {
        console.error('Model select error:', error);
        modelHint.textContent = `切换失败: ${error.message}`;
        modelHint.style.color = '#c62828';
    }
}

// ==================== 预测结果存储 ====================
let storedLayer = null;       // 已存储结果叠加图层
let activeStoredId = null;   // 当前显示的已存储结果 ID

async function savePrediction() {
    if (!currentPredictTaskId) {
        showToast('warning', '请先执行预测');
        return;
    }
    const year = parseInt(document.getElementById('yearSelect').value);
    const threshold = parseFloat(document.getElementById('thresholdSlider').value);

    setStatus('working', '存储中...');

    try {
        const response = await fetch(`${API_BASE}/api/storage/save`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                predict_task_id: currentPredictTaskId,
                year: year,
                threshold: threshold
            })
        });

        if (!response.ok) {
            const err = await response.json().catch(() => ({}));
            throw new Error(err.detail || `HTTP ${response.status}`);
        }

        const result = await response.json();
        if (result.status === 'success') {
            const p = result.prediction;
            setStatus('success', `已存储 ${p.name}`);
            showToast('success', `存储成功: ${p.name}\n水稻 ${p.rice_pixels}/${p.total_pixels} (${(p.rice_ratio * 100).toFixed(1)}%) 面积 ${p.rice_area_km2} km²`);
            loadStoredList();
            document.getElementById('storedSection').classList.remove('collapsible-hidden');
            expandSection('stored');
            workflowOnSaved();
        } else {
            throw new Error(result.detail || '存储失败');
        }
    } catch (error) {
        console.error('Save error:', error);
        setStatus('error', '存储失败');
        showToast('error', `存储失败: ${error.message}`);
    }
}

async function loadStoredList() {
    try {
        const response = await fetch(`${API_BASE}/api/storage`);
        if (!response.ok) return;
        const data = await response.json();

        const countEl = document.getElementById('historyCount');
        if (countEl) countEl.textContent = (data.predictions || []).length;

        const container = document.getElementById('storedList');
        if (!data.predictions || data.predictions.length === 0) {
            container.innerHTML = '<div class="task-empty">暂无存储</div>';
            return;
        }

        // 按年份分组
        const groups = {};
        for (const p of data.predictions) {
            if (!groups[p.year]) groups[p.year] = [];
            groups[p.year].push(p);
        }

        const sortedYears = Object.keys(groups).sort((a, b) => b - a);

        container.innerHTML = sortedYears.map(year => {
            const preds = groups[year];

            const itemsHtml = preds.map(p => `
                <div class="stored-item ${activeStoredId === p.id ? 'active' : ''}" data-stored-id="${p.id}">
                    <div class="stored-item-info" onclick="loadStoredPrediction('${p.id}')">
                        <span class="stored-item-year">${p.name}</span>
                        <span class="stored-item-stats">水稻 ${(p.rice_ratio * 100).toFixed(1)}% · ${p.rice_area_km2} km² · 阈值 ${p.threshold}</span>
                    </div>
                    <div class="stored-item-actions">
                        <button class="stored-item-btn" title="显示" onclick="loadStoredPrediction('${p.id}')">👁️</button>
                        <button class="stored-item-btn" title="下载 GeoTIFF" onclick="downloadPrediction('${p.id}')">⬇️</button>
                        <button class="stored-item-btn delete" title="删除" onclick="deleteStoredPrediction('${p.id}')">🗑️</button>
                    </div>
                </div>
            `).join('');

            return `
                <div class="stored-year-group">
                    <div class="stored-year-header">
                        <span class="stored-year-label">${year} 年 (${preds.length})</span>
                    </div>
                    ${itemsHtml}
                </div>
            `;
        }).join('');
    } catch (e) {
        console.warn('Load stored list error:', e);
    }
}

function downloadPrediction(predId) {
    window.open(`${API_BASE}/api/storage/${predId}/download`, '_blank');
}

async function loadStoredPrediction(predId) {
    try {
        const response = await fetch(`${API_BASE}/api/storage/${predId}`);
        if (!response.ok) {
            const err = await response.json().catch(() => ({}));
            throw new Error(err.detail || `HTTP ${response.status}`);
        }

        const result = await response.json();
        if (result.status !== 'success') {
            throw new Error('加载失败');
        }

        // 移除旧的存储图层
        if (storedLayer) {
            map.removeLayer(storedLayer);
            storedLayer = null;
        }

        // 显示已存储的分类图
        const imageUrl = `data:image/png;base64,${result.image}`;
        const bounds = [
            [result.bounds.south, result.bounds.west],
            [result.bounds.north, result.bounds.east]
        ];
        const opacityVal = parseInt(document.getElementById('opacitySlider').value) / 100;
        storedLayer = L.imageOverlay(imageUrl, bounds, {
            opacity: opacityVal,
            interactive: false
        }).addTo(map);
        storedLayer.bringToFront();

        activeStoredId = predId;
        map.fitBounds(bounds, { padding: [50, 50] });

        // 更新列表高亮
        loadStoredList();
        setStatus('success', `已加载 ${result.year} 年存储结果`);
    } catch (error) {
        console.error('Load stored error:', error);
        showToast('error', `加载失败: ${error.message}`);
    }
}

async function deleteStoredPrediction(predId) {
    const confirmed = await showConfirm('删除存储结果', '确定要删除此存储结果吗？此操作不可恢复。', '删除');
    if (!confirmed) return;

    try {
        const response = await fetch(`${API_BASE}/api/storage/${predId}`, {
            method: 'DELETE'
        });

        if (!response.ok) {
            const err = await response.json().catch(() => ({}));
            throw new Error(err.detail || `HTTP ${response.status}`);
        }

        if (activeStoredId === predId) {
            if (storedLayer) {
                map.removeLayer(storedLayer);
                storedLayer = null;
            }
            activeStoredId = null;
        }

        setStatus('success', '已删除');
        loadStoredList();
    } catch (error) {
        console.error('Delete stored error:', error);
        showToast('error', `删除失败: ${error.message}`);
    }
}

// ==================== 引导式工作流 ====================
const workflowState = {
    currentStep: 1,
    roiDone: false,
    downloadDone: false,
    predictDone: false,
    saved: false,
};

function _getStepCard(n) {
    return document.querySelector(`.step-card[data-step="${n}"]`);
}

function _setStepState(id, text, cls) {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = text;
    el.classList.remove('done', 'active');
    if (cls) el.classList.add(cls);
}

function updateStepper() {
    document.querySelectorAll('#workflowStepper .stepper-item').forEach(item => {
        const step = parseInt(item.dataset.step, 10);
        let done;
        if (step === 1) done = workflowState.roiDone;
        else if (step === 2) done = workflowState.downloadDone || workflowState.predictDone;
        else if (step === 3) done = workflowState.predictDone;
        else done = workflowState.saved;
        // 当前所在的步骤优先显示为"进行中"，不显示完成勾
        const active = step === workflowState.currentStep;
        if (active) done = false;
        item.classList.toggle('done', done);
        item.classList.toggle('active', active);
        const dot = item.querySelector('.stepper-dot');
        if (dot) dot.textContent = done ? '✓' : String(step);
    });
}

function setWorkflowStep(step) {
    const resultSection = document.getElementById('resultSection');
    if (step === 4 && resultSection.classList.contains('collapsible-hidden')) {
        showToast('info', '完成第 3 步预测后就能查看结果了');
        return;
    }
    workflowState.currentStep = step;
    [1, 2, 3, 4].forEach(n => {
        const card = _getStepCard(n);
        if (!card) return;
        if (n === step) {
            card.classList.remove('collapsed');
            if (n === 4) card.classList.remove('collapsible-hidden');
        } else {
            card.classList.add('collapsed');
        }
    });
    updateStepper();
    const target = _getStepCard(step);
    if (target) target.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
}

// ROI 选定后: 标记完成并自动进入第 2 步
function onROIReady() {
    workflowState.roiDone = true;
    workflowState.downloadDone = false;
    workflowState.predictDone = false;
    workflowState.saved = false;
    document.getElementById('roiNextBtn').disabled = false;
    _setStepState('stateRoi', '已选好', 'done');
    _setStepState('statePredict', '等待开始', '');
    _setStepState('stateResult', '待预测', '');
    setWorkflowStep(2);
}

// 64 波段数据下载完成: 提示并强调预测按钮
function workflowOnDownloadDone() {
    workflowState.downloadDone = true;
    _setStepState('statePredict', '数据已就绪', 'done');
    const btn = document.getElementById('predictBtn');
    if (btn && !btn.disabled) btn.classList.add('cta-attention');
}

// 预测完成: 自动进入第 4 步查看结果
function workflowOnPredictDone() {
    workflowState.predictDone = true;
    workflowState.saved = false;
    _setStepState('statePredict', '预测完成', 'done');
    _setStepState('stateResult', '可调整 / 保存', 'active');
    const btn = document.getElementById('predictBtn');
    if (btn) btn.classList.remove('cta-attention');
    setWorkflowStep(4);
}

// 保存到历史记录后
function workflowOnSaved() {
    workflowState.saved = true;
    _setStepState('stateResult', '已保存', 'done');
    updateStepper();
}

// 清除区域时重置整个流程
function resetWorkflowState() {
    workflowState.roiDone = false;
    workflowState.downloadDone = false;
    workflowState.predictDone = false;
    workflowState.saved = false;
    document.getElementById('roiNextBtn').disabled = true;
    _setStepState('stateRoi', '待选择', '');
    _setStepState('statePredict', '未开始', '');
    _setStepState('stateResult', '待预测', '');
    const btn = document.getElementById('predictBtn');
    if (btn) btn.classList.remove('cta-attention');
    setWorkflowStep(1);
}

function initWorkflow() {
    // 步骤条点击跳转
    document.querySelectorAll('#workflowStepper .stepper-item').forEach(item => {
        item.addEventListener('click', () => {
            setWorkflowStep(parseInt(item.dataset.step, 10));
        });
    });

    // 步骤底部的"下一步"按钮
    document.getElementById('roiNextBtn').addEventListener('click', () => setWorkflowStep(2));
    document.getElementById('paramsNextBtn').addEventListener('click', () => setWorkflowStep(3));

    // 一键示例区域（美国加州 Richvale 水稻区，约 0.02°×0.02°）
    document.getElementById('demoRoiBtn').addEventListener('click', () => {
        const w = -121.75, s = 39.48, e = -121.73, n = 39.50;
        applyROIGeometry({
            type: 'Polygon',
            coordinates: [[[w, s], [e, s], [e, n], [w, n], [w, s]]],
        });
        showToast('success', '已加载示例区域（美国加州 Richvale 水稻区），可直接进入下一步');
    });

    // 面板页签: 制图流程 / 历史记录
    document.querySelectorAll('#panelTabs .panel-tab').forEach(tab => {
        tab.addEventListener('click', () => {
            document.querySelectorAll('#panelTabs .panel-tab').forEach(t => t.classList.remove('active'));
            tab.classList.add('active');
            const isHistory = tab.dataset.tab === 'history';
            document.getElementById('workflowView').style.display = isHistory ? 'none' : '';
            document.getElementById('historyView').style.display = isHistory ? '' : 'none';
            if (isHistory) loadStoredList();
        });
    });

    updateStepper();
}

// ==================== 启动 ====================
document.addEventListener('DOMContentLoaded', function() {
    initMap();
    initPanelToggles();
    initSectionToggles();
    initGeoSearch();
    initDrawTools();
    initBasemapSwitch();
    initOpacitySlider();
    initThresholdSlider();
    initViewModeToggle();
    initWorkflow();

    document.getElementById('previewBtn').addEventListener('click', previewImagery);
    document.getElementById('fetchEmbBtn').addEventListener('click', fetchEmbedding);
    document.getElementById('predictBtn').addEventListener('click', runPrediction);
    document.getElementById('saveResultBtn').addEventListener('click', savePrediction);

    checkBackendHealth();
    initAuthUI();
    loadModelList();
    loadStoredList();
    console.log('GeoAI Rice Mapping initialized (GEE layout), API:', API_BASE);
});
