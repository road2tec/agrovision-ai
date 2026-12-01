/**
 * AgroVision AI - API client for the FastAPI backend (real model inference; no mock data).
 * Same-origin by default (Vite proxies /api in dev; FastAPI serves the build in production).
 * Override with window.AGRO_API_BASE = 'http://host:8000' before the app loads.
 */
const AgroAPI = (() => {
    const BASE = (window.AGRO_API_BASE || '').replace(/\/$/, '');

    async function request(path, options = {}) {
        let res;
        try {
            res = await fetch(BASE + path, options);
        } catch (e) {
            throw new Error('Cannot reach the AgroVision backend. Is it running? (' + e.message + ')');
        }
        if (!res.ok) {
            let detail = `HTTP ${res.status}`;
            try { const j = await res.json(); detail = j.detail || detail; } catch (_) { /* non-JSON error */ }
            throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
        }
        return res;
    }

    const json = async (path, options) => (await request(path, options)).json();
    const url = (p) => (p ? BASE + p : p);

    /** Image detection. Returns the backend payload (summary, detections[], annotated_url, session_id ...). */
    async function detectImage(imageInput, options = {}) {
        const file = imageInput instanceof Blob ? imageInput : imageInput && imageInput.file;
        if (!file) throw new Error('No image file selected');
        const fd = new FormData();
        fd.append('image', file, file.name || 'image.jpg');
        const q = options.conf ? `?conf=${encodeURIComponent(options.conf)}` : '';
        return json('/api/detect/image' + q, { method: 'POST', body: fd });
    }

    async function startVideo(file) {
        const fd = new FormData();
        fd.append('video', file, file.name);
        return json('/api/detect/video', { method: 'POST', body: fd });
    }

    const videoStatus = (id) => json(`/api/detect/video/${id}/status`);
    const health = () => json('/api/health');
    const modelInfo = () => json('/api/model/info');
    const statistics = () => json('/api/detections/statistics');
    const history = (params = {}) => json('/api/detections/history?' + new URLSearchParams(params).toString());
    const getSession = (id) => json(`/api/detections/${id}`);
    const deleteSession = (id) => json(`/api/detections/${id}`, { method: 'DELETE' });
    const clearHistory = () => json('/api/detections/history', { method: 'DELETE' });
    const pdfUrl = (id) => `${BASE}/api/reports/pdf?id=${encodeURIComponent(id)}`;
    const csvUrl = (id) => `${BASE}/api/reports/csv${id ? '?id=' + encodeURIComponent(id) : ''}`;

    function liveSocket() {
        const origin = BASE || window.location.origin;
        return new WebSocket(origin.replace(/^http/, 'ws') + '/api/detect/live');
    }

    return { detectImage, startVideo, videoStatus, health, modelInfo, statistics, history, getSession, deleteSession,
             clearHistory, pdfUrl, csvUrl, liveSocket, url, isMockMode: () => false };
})();
