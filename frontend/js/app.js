/**
 * GeoAI Rice Mapping - 前端应用 (GEE风格)
 * 全屏地图 + ROI绘制 + 图层管理 + 透明度控制 + 实时坐标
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
let baseLayers = {};
let currentBaseLayer = null;
let drawHandler = null;

// ==================== 初始化地图 ====================
function initMap() {
    map = L.map('map', {
        center: [35, 0],          // 世界中心
        zoom: 3,                   // 世界级视图
        zoomControl: false,
        worldCopyJump: true,
        minZoom: 2,
        maxZoom: 18,
    });

    // 底图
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

    // 缩放控件 (右下)
    L.control.zoom({ position: 'bottomright' }).addTo(map);

    // 比例尺
    L.control.scale({ position: 'bottomright', imperial: false }).addTo(map);

    // 绘制图层组
    drawnItems = new L.FeatureGroup();
    map.addLayer(drawnItems);

    // ---- 鼠标移动: 实时坐标 ----
    map.on('mousemove', function(e) {
        document.getElementById('lngDisplay').textContent = e.latlng.lng.toFixed(4) + '°';
        document.getElementById('latDisplay').textContent = e.latlng.lat.toFixed(4) + '°';
    });

    // ---- 缩放变化 ----
    map.on('zoomend moveend', function() {
        const z = map.getZoom();
        document.getElementById('zoomDisplay').textContent = z;
        updateScaleDisplay(z);
    });

    // 初始化状态栏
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

// ==================== Tab 切换 ====================
function initTabs() {
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.addEventListener('click', function() {
            const tabId = this.dataset.tab;
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            this.classList.add('active');
            document.getElementById('tab-' + tabId).classList.add('active');
        });
    });
}

// ==================== 面板折叠 ====================
function initPanelToggle() {
    document.getElementById('panelToggle').addEventListener('click', function() {
        document.getElementById('sidePanel').classList.toggle('collapsed');
    });
}

// ==================== ROI 绘制 ====================
function initDrawTools() {
    // 矩形
    document.getElementById('drawRectangle').addEventListener('click', function() {
        if (drawHandler) drawHandler.disable();
        drawHandler = new L.Draw.Rectangle(map, {
            shapeOptions: { color: '#1565c0', fillColor: '#1565c0', fillOpacity: 0.12, weight: 2 }
        });
        drawHandler.enable();
        setActiveDrawBtn(this);
    });

    // 多边形
    document.getElementById('drawPolygon').addEventListener('click', function() {
        if (drawHandler) drawHandler.disable();
        drawHandler = new L.Draw.Polygon(map, {
            allowIntersection: false,
            shapeOptions: { color: '#1565c0', fillColor: '#1565c0', fillOpacity: 0.12, weight: 2 }
        });
        drawHandler.enable();
        setActiveDrawBtn(this);
    });

    // 清除
    document.getElementById('clearDrawing').addEventListener('click', function() {
        clearDrawing();
        setActiveDrawBtn(null);
    });

    // 绘制完成
    map.on(L.Draw.Event.CREATED, function(e) {
        drawnItems.clearLayers();
        currentLayer = e.layer;
        drawnItems.addLayer(currentLayer);

        const geojson = currentLayer.toGeoJSON().geometry;
        currentROI = geojson;
        updateROIInfo(geojson);

        // 启用预测按钮
        document.getElementById('predictBtn').disabled = false;
        document.getElementById('predictHint').textContent = 'ROI已选定，可开始预测';
        document.getElementById('predictHint').style.color = '#2e7d32';

        // 切到预测Tab
        switchTab('predict');

        // 适配视图
        map.fitBounds(currentLayer.getBounds(), { padding: [80, 80] });
    });
}

function setActiveDrawBtn(activeBtn) {
    document.querySelectorAll('#tab-roi .tool-btn').forEach(b => b.classList.remove('active'));
    if (activeBtn) activeBtn.classList.add('active');
}

function switchTab(tabName) {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
    document.querySelector(`[data-tab="${tabName}"]`).classList.add('active');
    document.getElementById('tab-' + tabName).classList.add('active');
}

function clearDrawing() {
    drawnItems.clearLayers();
    currentROI = null;
    currentLayer = null;
    if (predictionLayer) {
        map.removeLayer(predictionLayer);
        predictionLayer = null;
    }
    document.getElementById('roiSection').style.display = 'none';
    document.getElementById('predictBtn').disabled = true;
    document.getElementById('predictHint').textContent = '请先绘制ROI区域';
    document.getElementById('predictHint').style.color = '#aaa';
    document.getElementById('resultSection').style.display = 'none';
    document.getElementById('opacitySection').style.display = 'none';
    document.getElementById('overlayList').innerHTML = '<div class="layer-item-empty">暂无预测结果</div>';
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
            // 如果有预测图层，确保在底图上方
            if (predictionLayer) {
                predictionLayer.bringToFront();
            }
        });
    });
}

// ==================== 透明度滑块 ====================
function initOpacitySlider() {
    const slider = document.getElementById('opacitySlider');
    const display = document.getElementById('opacityValue');

    slider.addEventListener('input', function() {
        const opacity = parseInt(this.value) / 100;
        display.textContent = this.value + '%';
        if (predictionLayer) {
            predictionLayer.setOpacity(opacity);
        }
    });
}

// ==================== 阈值滑块 ====================
function initThresholdSlider() {
    const slider = document.getElementById('thresholdSlider');
    const display = document.getElementById('thresholdValue');
    slider.addEventListener('input', function() {
        display.textContent = parseFloat(this.value).toFixed(2);
    });
}

// ==================== 预测 ====================
async function runPrediction() {
    if (!currentROI) return;

    const year = parseInt(document.getElementById('yearSelect').value);
    const threshold = parseFloat(document.getElementById('thresholdSlider').value);

    const requestBody = {
        geojson: { type: currentROI.type, coordinates: currentROI.coordinates },
        year: year
    };

    showLoading('正在获取GEE卫星数据...', '从 Satellite Embedding V1 下载影像');
    setStatus('working', '处理中...');

    try {
        const response = await fetch(`${API_BASE}/api/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(requestBody)
        });

        if (!response.ok) {
            const err = await response.json().catch(() => ({}));
            throw new Error(err.detail || `HTTP ${response.status}`);
        }

        updateLoading('正在进行模型推理...', 'UNet 水稻分类预测中');

        const result = await response.json();

        if (result.status === 'success') {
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

// ==================== 显示预测结果 ====================
function displayPredictionResult(result) {
    // 移除旧图层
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

        // 更新图层管理面板
        document.getElementById('opacitySection').style.display = 'block';
        document.getElementById('overlayList').innerHTML = `
            <label class="layer-item">
                <input type="checkbox" id="togglePrediction" checked>
                <span class="layer-name">水稻预测结果</span>
            </label>
        `;
        document.getElementById('togglePrediction').addEventListener('change', function() {
            if (this.checked) {
                predictionLayer.addTo(map);
                predictionLayer.bringToFront();
            } else {
                map.removeLayer(predictionLayer);
            }
        });

        // 切到图层Tab
        switchTab('layers');
    }

    // 结果面板
    const section = document.getElementById('resultSection');
    const content = document.getElementById('resultContent');
    section.style.display = 'block';

    let html = '';
    if (result.stats) {
        const s = result.stats;
        html += `<div class="result-row"><span class="label">水稻像元</span><span class="val">${s.rice_pixels.toLocaleString()}</span></div>`;
        html += `<div class="result-row"><span class="label">总像元</span><span class="val">${s.total_pixels.toLocaleString()}</span></div>`;
        html += `<div class="result-row"><span class="label">水稻占比</span><span class="val highlight">${(s.rice_ratio * 100).toFixed(2)}%</span></div>`;
        html += `<div class="result-row"><span class="label">水稻面积</span><span class="val highlight">${s.rice_area_km2} km²</span></div>`;
        html += `<div class="result-row"><span class="label">平均概率</span><span class="val">${(s.mean_probability * 100).toFixed(1)}%</span></div>`;
    }
    if (result.shape) {
        html += `<div class="result-row"><span class="label">影像尺寸</span><span class="val">${result.shape[1]}×${result.shape[2]}</span></div>`;
    }
    if (result.message) {
        html += `<div class="result-message">${result.message}</div>`;
    }
    content.innerHTML = html;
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
    initTabs();
    initPanelToggle();
    initDrawTools();
    initBasemapSwitch();
    initOpacitySlider();
    initThresholdSlider();

    document.getElementById('predictBtn').addEventListener('click', runPrediction);

    checkBackendHealth();
    console.log('GeoAI Rice Mapping initialized, API:', API_BASE);
});
