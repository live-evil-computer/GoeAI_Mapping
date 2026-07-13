/**
 * GeoAI Rice Mapping - 前端应用 (GEE 风格)
 * 顶部搜索栏 + 左侧操作面板 + 右侧图层面板 + 全屏地图
 */

// ==================== 配置 ====================
const API_BASE = (window.location.origin === 'null' || window.location.origin === 'file://')
    ? 'http://localhost:8000'
    : window.location.origin;

// ==================== 全局状态 ====================
let map = null;
let drawnItems = null;
let currentROI = null;
let currentLayer = null;
let predictionLayer = null;
let embeddingLayer = null;
let baseLayers = {};
let currentBaseLayer = null;
let drawHandler = null;
let searchMarker = null;
let currentTaskId = null;  // fetch-imagery 返回的 task_id，用于 predict-from-task
let hasPredicted = false;  // 是否已执行预测 (用于阈值调整)
let currentViewMode = 'heatmap';  // 'heatmap' 或 'binary'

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
        drawnItems.clearLayers();
        currentLayer = e.layer;
        drawnItems.addLayer(currentLayer);

        const geojson = currentLayer.toGeoJSON().geometry;
        currentROI = geojson;
        updateROIInfo(geojson);

        document.getElementById('fetchEmbBtn').disabled = false;
        document.getElementById('predictBtn').disabled = true;
        currentTaskId = null;
        document.getElementById('predictHint').textContent = 'ROI已选定，请先下载影像';
        document.getElementById('predictHint').style.color = '#aaa';

        // 展开"操作"分区
        expandSection('actions');
        map.fitBounds(currentLayer.getBounds(), { padding: [80, 80] });
    });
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
    drawnItems.clearLayers();
    currentROI = null;
    currentLayer = null;
    if (predictionLayer) { map.removeLayer(predictionLayer); predictionLayer = null; }
    if (embeddingLayer) { map.removeLayer(embeddingLayer); embeddingLayer = null; }
    document.getElementById('roiSection').style.display = 'none';
    document.getElementById('fetchEmbBtn').disabled = true;
    document.getElementById('predictBtn').disabled = true;
    currentTaskId = null;
    hasPredicted = false;
    currentViewMode = 'heatmap';
    setViewMode('heatmap');
    document.getElementById('predictHint').textContent = '请先绘制 ROI 区域';
    document.getElementById('predictHint').style.color = '#aaa';
    // 隐藏结果分区和透明度分区
    document.getElementById('resultSection').classList.add('collapsible-hidden');
    document.getElementById('opacitySection').classList.add('collapsible-hidden');
    document.getElementById('overlayList').innerHTML = '<div class="layer-item-empty">暂无图层</div>';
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
            if (predictionLayer) predictionLayer.bringToFront();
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
        } else if (target === 'prediction' && predictionLayer) {
            predictionLayer.setOpacity(opacity);
        } else if (target === 'all') {
            if (embeddingLayer) embeddingLayer.setOpacity(opacity);
            if (predictionLayer) predictionLayer.setOpacity(opacity);
        }
    });

    layerSelect.addEventListener('change', function() {
        const target = this.value;
        let opacity = 0.7;
        if (target === 'embedding' && embeddingLayer) opacity = embeddingLayer.options.opacity || 0.7;
        else if (target === 'prediction' && predictionLayer) opacity = predictionLayer.options.opacity || 0.7;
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
        if (hasPredicted && currentTaskId) {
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

// ==================== 应用阈值 (无需重新推理) ====================
async function applyThreshold(mode) {
    if (!currentTaskId) return;
    const threshold = parseFloat(document.getElementById('thresholdSlider').value);

    showLoading(mode === 'heatmap' ? '生成热力图...' : '应用阈值分类...', `阈值: ${threshold.toFixed(2)}`);
    setStatus('working', '更新中...');

    try {
        const response = await fetch(`${API_BASE}/api/threshold-from-task`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                task_id: currentTaskId,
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
            // 更新预测图层 (不重置 embedding)
            if (predictionLayer) map.removeLayer(predictionLayer);
            if (result.prediction_image && result.bounds) {
                const imageUrl = `data:image/png;base64,${result.prediction_image}`;
                const bounds = [
                    [result.bounds.south, result.bounds.west],
                    [result.bounds.north, result.bounds.east]
                ];
                const opacityVal = parseInt(document.getElementById('opacitySlider').value) / 100;
                predictionLayer = L.imageOverlay(imageUrl, bounds, {
                    opacity: opacityVal,
                    interactive: false
                }).addTo(map);
                predictionLayer.bringToFront();
            }
            // 更新统计
            updateResultStats(result);
            setStatus('success', mode === 'heatmap' ? '热力图' : `阈值 ${threshold.toFixed(2)}`);
        } else {
            throw new Error(result.message || '更新失败');
        }
    } catch (error) {
        console.error('Apply threshold error:', error);
        setStatus('error', '更新失败');
    } finally {
        hideLoading();
    }
}

// ==================== 下载64波段影像 ====================
async function fetchEmbedding() {
    if (!currentROI) return;

    const year = parseInt(document.getElementById('yearSelect').value);

    const requestBody = {
        geojson: { type: currentROI.type, coordinates: currentROI.coordinates },
        year: year
    };

    showLoading('正在下载 64 波段影像...', '从 GEE 获取完整 Satellite Embedding (较慢，请耐心等待)');
    setStatus('working', '下载影像中...');

    // 重置预测状态
    currentTaskId = null;
    hasPredicted = false;
    currentViewMode = 'heatmap';
    setViewMode('heatmap');
    document.getElementById('predictBtn').disabled = true;
    if (predictionLayer) { map.removeLayer(predictionLayer); predictionLayer = null; }

    try {
        const response = await fetch(`${API_BASE}/api/fetch-imagery`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(requestBody)
        });

        if (!response.ok) {
            const err = await response.json().catch(() => ({}));
            throw new Error(err.detail || `HTTP ${response.status}`);
        }

        updateLoading('正在生成 RGB 可视化...', '波段: A01(R), A16(G), A09(B)');

        const result = await response.json();

        if (result.status === 'success' && result.task_id) {
            currentTaskId = result.task_id;
            displayEmbeddingResult(result);
            document.getElementById('predictBtn').disabled = false;
            document.getElementById('predictHint').textContent = '影像已下载，可开始预测';
            document.getElementById('predictHint').style.color = '#2e7d32';
            setStatus('success', '影像下载完成');
        } else {
            throw new Error(result.message || '下载失败');
        }
    } catch (error) {
        console.error('Fetch imagery error:', error);
        setStatus('error', '下载失败');
        alert(`下载影像失败: ${error.message}`);
    } finally {
        hideLoading();
    }
}

// ==================== 预测 ====================
async function runPrediction() {
    if (!currentROI || !currentTaskId) {
        alert('请先下载影像');
        return;
    }

    const threshold = parseFloat(document.getElementById('thresholdSlider').value);

    const requestBody = {
        task_id: currentTaskId,
        threshold: threshold
    };

    showLoading('正在进行模型推理...', 'UNet 水稻分类预测中');
    setStatus('working', '预测中...');

    try {
        const response = await fetch(`${API_BASE}/api/predict-from-task`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(requestBody)
        });

        if (!response.ok) {
            const err = await response.json().catch(() => ({}));
            throw new Error(err.detail || `HTTP ${response.status}`);
        }

        const result = await response.json();

        if (result.status === 'success') {
            hasPredicted = true;
            currentViewMode = 'heatmap';
            setViewMode('heatmap');
            displayPredictionResult(result);
            setStatus('success', '预测完成');
        } else {
            throw new Error(result.message || '预测失败');
        }
    } catch (error) {
        console.error('Prediction error:', error);
        setStatus('error', '预测失败');
        alert(`预测失败: ${error.message}`);
    } finally {
        hideLoading();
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
        if (predictionLayer) predictionLayer.bringToFront();
        map.fitBounds(bounds, { padding: [80, 80] });

        updateLayerPanel();
        // 确保右侧面板可见
        document.getElementById('rightPanel').classList.remove('collapsed');
    }
}

// ==================== 显示预测结果 ====================
function displayPredictionResult(result) {
    // 显示Embedding图层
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

    // 显示预测图层 (热力图)
    if (predictionLayer) map.removeLayer(predictionLayer);

    if (result.prediction_image && result.bounds) {
        const imageUrl = `data:image/png;base64,${result.prediction_image}`;
        const bounds = [
            [result.bounds.south, result.bounds.west],
            [result.bounds.north, result.bounds.east]
        ];

        const opacityVal = parseInt(document.getElementById('opacitySlider').value) / 100;

        predictionLayer = L.imageOverlay(imageUrl, bounds, {
            opacity: opacityVal,
            interactive: false
        }).addTo(map);

        predictionLayer.bringToFront();
        map.fitBounds(bounds, { padding: [80, 80] });

        updateLayerPanel();
        document.getElementById('rightPanel').classList.remove('collapsed');
    }

    // 显示预测结果分区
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
        const threshold = parseFloat(document.getElementById('thresholdSlider').value);
        html += `<div class="result-row"><span class="label">水稻像元</span><span class="val">${s.rice_pixels.toLocaleString()}</span></div>`;
        html += `<div class="result-row"><span class="label">总像元</span><span class="val">${s.total_pixels.toLocaleString()}</span></div>`;
        html += `<div class="result-row"><span class="label">水稻占比</span><span class="val highlight">${(s.rice_ratio * 100).toFixed(2)}%</span></div>`;
        html += `<div class="result-row"><span class="label">水稻面积</span><span class="val highlight">${s.rice_area_km2} km²</span></div>`;
        html += `<div class="result-row"><span class="label">阈值</span><span class="val">${threshold.toFixed(2)}</span></div>`;
        html += `<div class="result-row"><span class="label">概率范围</span><span class="val">${((s.min_probability||0)*100).toFixed(1)}% ~ ${((s.max_probability||0)*100).toFixed(1)}%</span></div>`;
        html += `<div class="result-row"><span class="label">平均概率</span><span class="val">${(s.mean_probability * 100).toFixed(1)}%</span></div>`;
    }
    if (result.shape) {
        const sz = result.shape;
        const sizeStr = sz.length === 3 ? `${sz[1]}×${sz[2]}` : `${sz[0]}×${sz[1]}`;
        html += `<div class="result-row"><span class="label">影像尺寸</span><span class="val">${sizeStr}</span></div>`;
    }
    if (result.message) {
        html += `<div class="result-message">${result.message}</div>`;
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

    if (predictionLayer) {
        const predDesc = currentViewMode === 'heatmap'
            ? '概率热力图 (蓝→红)'
            : '绿色 = 水稻区域';
        const predName = currentViewMode === 'heatmap'
            ? '🌡️ 概率热力图'
            : '🌾 水稻预测结果';
        html += `
            <label class="layer-item">
                <input type="checkbox" id="togglePrediction" checked>
                <span class="layer-name">${predName}</span>
                <span class="layer-desc">${predDesc}</span>
            </label>
        `;
    }

    if (!embeddingLayer && !predictionLayer) {
        html = '<div class="layer-item-empty">暂无图层</div>';
    }

    document.getElementById('overlayList').innerHTML = html;

    if (embeddingLayer) {
        document.getElementById('toggleEmbedding').addEventListener('change', function() {
            if (this.checked) {
                embeddingLayer.addTo(map);
                embeddingLayer.bringToFront();
                if (predictionLayer) predictionLayer.bringToFront();
            } else {
                map.removeLayer(embeddingLayer);
            }
        });
    }

    if (predictionLayer) {
        document.getElementById('togglePrediction').addEventListener('change', function() {
            if (this.checked) {
                predictionLayer.addTo(map);
                predictionLayer.bringToFront();
            } else {
                map.removeLayer(predictionLayer);
            }
        });
    }

    const select = document.getElementById('opacityLayerSelect');
    let options = '<option value="all">全部图层</option>';
    if (embeddingLayer) options += '<option value="embedding">Embedding</option>';
    if (predictionLayer) options += '<option value="prediction">预测结果</option>';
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

    document.getElementById('fetchEmbBtn').addEventListener('click', fetchEmbedding);
    document.getElementById('predictBtn').addEventListener('click', runPrediction);

    checkBackendHealth();
    console.log('GeoAI Rice Mapping initialized (GEE layout), API:', API_BASE);
});
