/**
 * AgroVision AI - Bounding Box Visualizer & Detection Logic
 * Renders scaled bounding boxes over cornfield image dynamically with Canvas 2D
 */

const DetectionManager = (() => {
    let currentResultData = null;
    let imageElement = null;
    let canvasElement = null;
    let ctx = null;
    let hoveredBoxId = null;
    let activeClassFilter = 'all'; // 'all', 'weed', 'corn'
    let showLabels = true;

    function init() {
        imageElement = document.getElementById('resultImage');
        canvasElement = document.getElementById('boundingCanvas');
        if (canvasElement) {
            ctx = canvasElement.getContext('2d');
        }

        setupCanvasInteractivity();
        setupResizeObserver();
        setupFilterTabs();
    }

    function setupResizeObserver() {
        if (!imageElement) return;
        const resizeObserver = new ResizeObserver(() => {
            if (currentResultData && imageElement.complete) {
                renderBoundingBoxes();
            }
        });
        resizeObserver.observe(imageElement);
    }

    function setupFilterTabs() {
        const tabs = document.querySelectorAll('.filter-tab');
        tabs.forEach(tab => {
            tab.addEventListener('click', (e) => {
                tabs.forEach(t => t.classList.remove('active'));
                e.currentTarget.classList.add('active');
                activeClassFilter = e.currentTarget.dataset.filter;
                renderBoundingBoxes();
                ResultsManager.applyFilter(activeClassFilter);
            });
        });

        const toggleLabelsBtn = document.getElementById('toggleLabelsBtn');
        if (toggleLabelsBtn) {
            toggleLabelsBtn.addEventListener('click', () => {
                showLabels = !showLabels;
                toggleLabelsBtn.classList.toggle('active', showLabels);
                renderBoundingBoxes();
            });
        }
    }

    function setupCanvasInteractivity() {
        if (!canvasElement) return;

        canvasElement.addEventListener('mousemove', (e) => {
            if (!currentResultData || !currentResultData.detections) return;

            const rect = canvasElement.getBoundingClientRect();
            const canvasX = e.clientX - rect.left;
            const canvasY = e.clientY - rect.top;
            let foundId = null;

            const imgRect = imageElement.getBoundingClientRect();
            const imgWidth = currentResultData.image_dimensions.width;
            const imgHeight = currentResultData.image_dimensions.height;
            const scaleX = imgRect.width / imgWidth;
            const scaleY = imgRect.height / imgHeight;
            const offsetX = imgRect.left - rect.left;
            const offsetY = imgRect.top - rect.top;

            for (const d of currentResultData.detections) {
                if (activeClassFilter !== 'all' && d.class !== activeClassFilter) continue;

                const bx = offsetX + d.x * scaleX;
                const by = offsetY + d.y * scaleY;
                const bw = d.width * scaleX;
                const bh = d.height * scaleY;

                if (canvasX >= bx && canvasX <= bx + bw && canvasY >= by && canvasY <= by + bh) {
                    foundId = d.id;
                    break;
                }
            }

            if (foundId !== hoveredBoxId) {
                hoveredBoxId = foundId;
                renderBoundingBoxes();
                ResultsManager.highlightTableRow(hoveredBoxId);
            }
        });

        canvasElement.addEventListener('mouseleave', () => {
            if (hoveredBoxId !== null) {
                hoveredBoxId = null;
                renderBoundingBoxes();
                ResultsManager.highlightTableRow(null);
            }
        });
    }

    /**
     * Executes the detection process on the uploaded image
     */
    async function startDetection() {
        const imageState = UploadManager.getImageState();
        if (!imageState.src) {
            App.showToast('No Image Selected', 'Please upload or select a cornfield image first.', 'warning');
            return;
        }

        // 1. Switch UI to Processing State
        App.navigateTo('detectionView');
        document.getElementById('uploadContainer').style.display = 'none';
        document.getElementById('processingState').classList.add('active');
        document.getElementById('resultsContainer').classList.remove('active');

        try {
            // 2. Real model inference through the backend
            const resultData = await AgroAPI.detectImage(imageState.file || imageState);
            currentResultData = resultData;

            // 3. Update Results View DOM & Canvas Visualizer
            document.getElementById('processingState').classList.remove('active');
            document.getElementById('resultsContainer').classList.add('active');

            const renderUI = () => {
                renderBoundingBoxes();
                ResultsManager.renderResults(resultData);
            };

            imageElement.src = imageState.src;
            if (imageElement.complete && imageElement.naturalWidth > 0) {
                renderUI();
            } else {
                imageElement.onload = renderUI;
            }

            const sm = resultData.summary;
            if (sm.total_objects === 0) {
                App.showToast('No Corn or Weeds Found', resultData.message || 'Nothing was detected above the confidence threshold.', 'warning');
            } else if (sm.status === 'Uncertain') {
                App.showToast('Uncertain Result', 'Detections were found but with low confidence. Verify manually.', 'warning');
            } else {
                App.showToast('Detection Complete', `Identified ${sm.weeds_detected} weeds and ${sm.corn_detected} corn plants in ${resultData.inference_time}.`, 'info');
            }
            HistoryManager.refresh();
            if (window.DashboardManager) DashboardManager.refresh();
        } catch (err) {
            console.error(err);
            document.getElementById('processingState').classList.remove('active');
            document.getElementById('uploadContainer').style.display = 'block';
            App.showToast('Detection Failed', err.message || 'Something went wrong while analyzing the image.', 'error');
        }
    }

    /**
     * Renders bounding box overlays on Canvas 2D according to calculated dimensions
     */
    function renderBoundingBoxes() {
        if (!canvasElement || !imageElement || !currentResultData) return;

        // Match Canvas dimensions to image display container
        const viewport = canvasElement.parentElement;
        const canvasRect = viewport.getBoundingClientRect();
        const imageRect = imageElement.getBoundingClientRect();
        if (!canvasRect.width || !canvasRect.height || !imageRect.width || !imageRect.height) return;

        const pixelRatio = window.devicePixelRatio || 1;
        canvasElement.width = Math.round(canvasRect.width * pixelRatio);
        canvasElement.height = Math.round(canvasRect.height * pixelRatio);
        canvasElement.style.width = `${canvasRect.width}px`;
        canvasElement.style.height = `${canvasRect.height}px`;
        ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);

        ctx.clearRect(0, 0, canvasElement.width, canvasElement.height);

        const origW = currentResultData.image_dimensions.width;
        const origH = currentResultData.image_dimensions.height;

        // Calculate aspect ratio fit inside viewport container
        const scaleX = imageRect.width / origW;
        const scaleY = imageRect.height / origH;
        const offsetX = imageRect.left - canvasRect.left;
        const offsetY = imageRect.top - canvasRect.top;

        currentResultData.detections.forEach(det => {
            if (activeClassFilter !== 'all' && det.class !== activeClassFilter) return;

            const isHovered = det.id === hoveredBoxId;

            const x = offsetX + det.x * scaleX;
            const y = offsetY + det.y * scaleY;
            const w = det.width * scaleX;
            const h = det.height * scaleY;

            const isWeed = det.class === 'weed';

            // Styling Parameters
            const strokeColor = isWeed ? '#e11d48' : '#10b981';
            const fillColor = isWeed 
                ? (isHovered ? 'rgba(225, 29, 72, 0.35)' : 'rgba(225, 29, 72, 0.15)')
                : (isHovered ? 'rgba(16, 185, 129, 0.35)' : 'rgba(16, 185, 129, 0.15)');

            // 1. Draw Translucent Fill Box
            ctx.fillStyle = fillColor;
            ctx.fillRect(x, y, w, h);

            // 2. Draw Crisp Bounding Box Stroke
            ctx.lineWidth = isHovered ? 3 : 2;
            ctx.strokeStyle = strokeColor;
            ctx.strokeRect(x, y, w, h);

            // 3. Draw Corner Accents for Futuristic Edge Look
            const cornerLen = Math.min(w, h, 12);
            ctx.lineWidth = isHovered ? 4 : 3;
            ctx.beginPath();
            // Top-left corner
            ctx.moveTo(x, y + cornerLen); ctx.lineTo(x, y); ctx.lineTo(x + cornerLen, y);
            // Top-right corner
            ctx.moveTo(x + w - cornerLen, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + cornerLen);
            // Bottom-left corner
            ctx.moveTo(x, y + h - cornerLen); ctx.lineTo(x, y + h); ctx.lineTo(x + cornerLen, y + h);
            // Bottom-right corner
            ctx.moveTo(x + w - cornerLen, y + h); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w, y + h - cornerLen);
            ctx.stroke();

            // 4. Draw Label Badge with Class Name & Confidence
            if (showLabels) {
                const labelText = `${det.class.toUpperCase()} ${(det.confidence * 100).toFixed(1)}%`;
                ctx.font = '600 11px "JetBrains Mono", monospace';
                const textWidth = ctx.measureText(labelText).width;
                const badgePaddingH = 6;
                const badgeHeight = 20;

                const badgeX = x;
                const badgeY = y > badgeHeight ? y - badgeHeight : y;

                ctx.fillStyle = strokeColor;
                ctx.fillRect(badgeX, badgeY, textWidth + badgePaddingH * 2, badgeHeight);

                ctx.fillStyle = '#ffffff';
                ctx.fillText(labelText, badgeX + badgePaddingH, badgeY + 14);
            }
        });
    }

    function setHoveredBox(id) {
        if (hoveredBoxId !== id) {
            hoveredBoxId = id;
            renderBoundingBoxes();
        }
    }

    function getResultData() {
        return currentResultData;
    }

    function clearResult() {
        currentResultData = null;
        hoveredBoxId = null;
        if (ctx && canvasElement) ctx.clearRect(0, 0, canvasElement.width, canvasElement.height);
        const processing = document.getElementById('processingState');
        const results = document.getElementById('resultsContainer');
        if (processing) processing.classList.remove('active');
        if (results) results.classList.remove('active');
    }

    function showSavedResult(imageSrc, resultData) {
        if (!resultData || !resultData.summary || !Array.isArray(resultData.detections)) return false;
        currentResultData = resultData;
        App.navigateTo('detectionView');
        document.getElementById('uploadContainer').style.display = 'none';
        document.getElementById('processingState').classList.remove('active');
        document.getElementById('resultsContainer').classList.add('active');
        imageElement.onload = () => {
            renderBoundingBoxes();
            ResultsManager.renderResults(resultData);
        };
        imageElement.src = imageSrc;
        if (imageElement.complete && imageElement.naturalWidth) {
            renderBoundingBoxes();
            ResultsManager.renderResults(resultData);
        }
        return true;
    }

    return {
        init,
        startDetection,
        renderBoundingBoxes,
        setHoveredBox,
        getResultData,
        clearResult,
        showSavedResult
    };
})();
