/**
 * AgroVision AI - Results Dashboard Manager
 * Handles results presentation, statistics display, table rendering, search/sort, and annotated image export
 */

const ResultsManager = (() => {
    let currentDetections = [];
    let filteredDetections = [];
    let currentFilterClass = 'all';
    let searchQuery = '';
    let sortOrder = 'desc'; // 'desc' or 'asc' for confidence

    // DOM Elements
    let totalObjectsEl, weedsCountEl, cornCountEl, avgConfidenceEl, statusBadgeEl;
    let tableBodyEl, searchInputEl, sortSelectEl, downloadBtnEl, resetBtnEl;

    function init() {
        totalObjectsEl = document.getElementById('statTotalObjects');
        weedsCountEl = document.getElementById('statWeedsCount');
        cornCountEl = document.getElementById('statCornCount');
        avgConfidenceEl = document.getElementById('statAvgConfidence');
        statusBadgeEl = document.getElementById('statStatusBadge');

        tableBodyEl = document.getElementById('detectionTableBody');
        searchInputEl = document.getElementById('tableSearchInput');
        sortSelectEl = document.getElementById('tableSortSelect');
        downloadBtnEl = document.getElementById('downloadResultBtn');
        resetBtnEl = document.getElementById('resetDetectionBtn');

        if (searchInputEl) {
            searchInputEl.addEventListener('input', (e) => {
                searchQuery = e.target.value.toLowerCase();
                renderTable();
            });
        }

        if (sortSelectEl) {
            sortSelectEl.addEventListener('change', (e) => {
                sortOrder = e.target.value;
                renderTable();
            });
        }

        if (downloadBtnEl) {
            downloadBtnEl.addEventListener('click', downloadAnnotatedResult);
        }

        const pdfBtn = document.getElementById('downloadPdfBtn');
        const csvBtn = document.getElementById('downloadCsvBtn');
        const sid = () => (DetectionManager.getResultData() || {}).session_id;
        if (pdfBtn) pdfBtn.addEventListener('click', () => { if (sid()) window.open(AgroAPI.pdfUrl(sid()), '_blank'); });
        if (csvBtn) csvBtn.addEventListener('click', () => { if (sid()) window.open(AgroAPI.csvUrl(sid()), '_blank'); });

        if (resetBtnEl) {
            resetBtnEl.addEventListener('click', () => {
                UploadManager.clearImage();
                DetectionManager.clearResult();
                document.getElementById('resultsContainer').classList.remove('active');
                document.getElementById('uploadContainer').style.display = 'block';
                App.showToast('Reset Complete', 'Upload a new field image to perform detection.', 'info');
            });
        }
    }

    /**
     * Renders summary statistics card and triggers details table render
     * @param {Object} data API detection payload
     */
    function renderResults(data) {
        if (!data || !data.summary) return;

        currentDetections = Array.isArray(data.detections) ? data.detections : [];
        currentFilterClass = 'all';
        searchQuery = '';
        if (searchInputEl) searchInputEl.value = '';
        document.querySelectorAll('.filter-tab').forEach(tab => tab.classList.toggle('active', tab.dataset.filter === 'all'));
        filteredDetections = [...currentDetections];

        // Summary Card Stats
        totalObjectsEl.textContent = data.summary.total_objects;
        weedsCountEl.textContent = data.summary.weeds_detected;
        cornCountEl.textContent = data.summary.corn_detected;
        avgConfidenceEl.textContent = data.summary.average_confidence + '%';
        statusBadgeEl.textContent = data.summary.status || 'Completed';

        // Dynamic insight (object-count based, NOT land coverage) and filter tab counts
        const sm = data.summary;
        const insightEl = document.getElementById('fieldInsightText');
        if (insightEl) {
            if (!sm.total_objects) {
                insightEl.innerHTML = 'No corn or weeds were detected. Try a closer, well-lit field image.';
            } else {
                const worst = {};
                currentDetections.filter(d => d.class === 'weed').forEach(d => { worst[d.location] = (worst[d.location] || 0) + 1; });
                const top = Object.entries(worst).sort((a, b) => b[1] - a[1]).slice(0, 2).map(e => e[0]);
                insightEl.innerHTML = `Weed count share is <strong>${sm.weed_percentage}%</strong> of detected plants (object-count based, not land area).` +
                    (top.length ? ` Most weeds in: ${top.join(', ')}.` : '') +
                    (sm.status === 'Uncertain' ? ' <em>Low-confidence result - verify manually.</em>' : '');
            }
        }
        const tabs = document.querySelectorAll('.filter-tab');
        tabs.forEach(t => {
            const f = t.dataset.filter;
            const n = f === 'all' ? sm.total_objects : (f === 'weed' ? sm.weeds_detected : sm.corn_detected);
            t.textContent = (f === 'all' ? 'All' : f === 'weed' ? 'Weed Only' : 'Corn Only') + ` (${n})`;
        });
        const dim = document.getElementById('statInference');
        if (dim) dim.textContent = data.inference_time || '-';

        renderTable();
    }

    /**
     * Applies filter tab selection ('all', 'weed', 'corn')
     */
    function applyFilter(filterClass) {
        currentFilterClass = filterClass;
        renderTable();
    }

    /**
     * Renders detection details table rows dynamically
     */
    function renderTable() {
        if (!tableBodyEl) return;

        // 1. Filter Detections
        filteredDetections = currentDetections.filter(item => {
            const matchesClass = (currentFilterClass === 'all' || item.class === currentFilterClass);
            const matchesSearch = String(item.class || '').toLowerCase().includes(searchQuery) || 
                                  String(item.location || '').toLowerCase().includes(searchQuery) ||
                                  (item.confidence * 100).toFixed(1).includes(searchQuery);
            return matchesClass && matchesSearch;
        });

        // 2. Sort Detections
        filteredDetections.sort((a, b) => {
            return sortOrder === 'desc' ? b.confidence - a.confidence : a.confidence - b.confidence;
        });

        tableBodyEl.innerHTML = '';

        if (filteredDetections.length === 0) {
            tableBodyEl.innerHTML = `
                <tr>
                    <td colspan="4" style="text-align: center; padding: 2rem; color: var(--text-muted);">
                        No matching detections. If the image shows no corn or weeds, none were found above the confidence threshold.
                    </td>
                </tr>
            `;
            return;
        }

        filteredDetections.forEach((det, idx) => {
            const tr = document.createElement('tr');
            tr.dataset.id = det.id;

            const isWeed = det.class === 'weed';
            const badgeClass = isWeed ? 'badge-weed' : 'badge-corn';

            tr.innerHTML = `
                <td><strong>#${idx + 1}</strong></td>
                <td><span class="badge ${badgeClass}">${det.class.toUpperCase()}</span></td>
                <td><span class="font-mono">${(det.confidence * 100).toFixed(1)}%</span></td>
                <td><span style="color: var(--text-muted);">${det.location || '-'}</span></td>
            `;

            tr.addEventListener('mouseenter', () => {
                tr.classList.add('highlighted');
                DetectionManager.setHoveredBox(det.id);
            });

            tr.addEventListener('mouseleave', () => {
                tr.classList.remove('highlighted');
                DetectionManager.setHoveredBox(null);
            });

            tableBodyEl.appendChild(tr);
        });
    }

    function highlightTableRow(id) {
        if (!tableBodyEl) return;
        const rows = tableBodyEl.querySelectorAll('tr');
        rows.forEach(r => {
            if (id && r.dataset.id == id) {
                r.classList.add('highlighted');
                r.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            } else {
                r.classList.remove('highlighted');
            }
        });
    }

    /**
     * Downloads an offscreen canvas rendering with high resolution source image & overlaid bounding boxes
     */
    function downloadAnnotatedResult() {
        const resultData = DetectionManager.getResultData();
        const imgEl = document.getElementById('resultImage');
        if (!resultData || !imgEl) return;

        const offscreenCanvas = document.createElement('canvas');
        const origW = resultData.image_dimensions.width || imgEl.naturalWidth;
        const origH = resultData.image_dimensions.height || imgEl.naturalHeight;

        offscreenCanvas.width = origW;
        offscreenCanvas.height = origH;
        const ctx = offscreenCanvas.getContext('2d');

        // Draw Full Image
        ctx.drawImage(imgEl, 0, 0, origW, origH);

        // Draw Bounding Boxes
        resultData.detections.forEach(det => {
            const isWeed = det.class === 'weed';
            const strokeColor = isWeed ? '#e11d48' : '#10b981';

            ctx.fillStyle = isWeed ? 'rgba(225, 29, 72, 0.18)' : 'rgba(16, 185, 129, 0.18)';
            ctx.fillRect(det.x, det.y, det.width, det.height);

            ctx.lineWidth = 4;
            ctx.strokeStyle = strokeColor;
            ctx.strokeRect(det.x, det.y, det.width, det.height);

            // Draw Badge
            const labelText = `${det.class.toUpperCase()} ${(det.confidence * 100).toFixed(1)}%`;
            ctx.font = 'bold 18px "JetBrains Mono", monospace';
            const textWidth = ctx.measureText(labelText).width;
            const badgeH = 30;

            const badgeY = det.y > badgeH ? det.y - badgeH : det.y;
            ctx.fillStyle = strokeColor;
            ctx.fillRect(det.x, badgeY, textWidth + 20, badgeH);

            ctx.fillStyle = '#ffffff';
            ctx.fillText(labelText, det.x + 10, badgeY + 22);
        });

        // Trigger Download
        const link = document.createElement('a');
        link.download = `AgroVision_Detection_Result_${Date.now()}.png`;
        link.href = offscreenCanvas.toDataURL('image/png');
        link.click();

        App.showToast('Download Started', 'Exported annotated high-resolution detection image.', 'info');
    }

    return {
        init,
        renderResults,
        applyFilter,
        highlightTableRow
    };
})();
