/**
 * AgroVision AI - Live camera detection (browser camera -> WebSocket -> model -> boxes).
 * One frame in flight at a time (no frame queue): the next frame is sent only after the previous result arrives.
 */
const LiveManager = (() => {
    let stream = null, ws = null, running = false, inflight = false, raf = null;
    let fpsEma = null;
    const $ = (id) => document.getElementById(id);
    const grab = document.createElement('canvas');
    const MAX_W = 640;
    let lastDets = [], lastDims = null;

    function init() {
        if (!$('liveStartBtn')) return;
        $('liveStartBtn').addEventListener('click', start);
        $('liveStopBtn').addEventListener('click', stop);
        $('liveCameraSelect').addEventListener('change', () => { if (running) switchCamera(); });
        $('liveConf').addEventListener('input', () => {
            $('liveConfVal').textContent = Number($('liveConf').value).toFixed(2);
            if (ws && ws.readyState === 1) ws.send(JSON.stringify({ action: 'config', conf: Number($('liveConf').value) }));
        });
        window.addEventListener('beforeunload', stop);
        document.addEventListener('visibilitychange', () => { if (document.hidden && running) stop(); });
        listCameras();
    }

    async function listCameras() {
        if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
        try {
            const devs = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'videoinput');
            const sel = $('liveCameraSelect');
            const cur = sel.value;
            sel.innerHTML = devs.length ? devs.map((d, i) => `<option value="${d.deviceId}">${d.label || 'Camera ' + (i + 1)}</option>`).join('')
                : '<option value="">Default camera</option>';
            if (cur) sel.value = cur;
        } catch (e) { /* ignore */ }
    }

    function setStatus(text, kind) {
        const el = $('liveStatus');
        el.textContent = text;
        el.className = 'badge ' + (kind === 'error' ? 'badge-weed' : kind === 'ok' ? 'badge-primary' : 'badge-neutral');
    }

    async function openCamera() {
        const id = $('liveCameraSelect').value;
        const constraints = { video: id ? { deviceId: { exact: id }, width: { ideal: 1280 } } : { facingMode: 'environment', width: { ideal: 1280 } }, audio: false };
        stream = await navigator.mediaDevices.getUserMedia(constraints);
        const v = $('liveVideo');
        v.srcObject = stream;
        await v.play();
        listCameras();   // labels become available after permission
    }

    function closeCamera() {
        if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }   // release camera
        const v = $('liveVideo'); if (v) v.srcObject = null;
    }

    async function start() {
        if (running) return;
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            return App.showToast('Camera Unsupported', 'This browser cannot access a camera (use HTTPS or localhost).', 'error');
        }
        $('liveStartBtn').disabled = true;
        setStatus('Requesting camera...', 'info');
        try { await openCamera(); }
        catch (e) {
            $('liveStartBtn').disabled = false;
            const msg = e.name === 'NotAllowedError' ? 'Camera permission was denied. Allow camera access in the browser and try again.'
                : e.name === 'NotFoundError' ? 'No camera was found on this device.'
                : e.name === 'NotReadableError' ? 'The camera is in use by another application.' : e.message;
            setStatus('Camera unavailable', 'error');
            return App.showToast('Camera Error', msg, 'error');
        }
        ws = AgroAPI.liveSocket();
        ws.binaryType = 'arraybuffer';
        ws.onopen = () => { ws.send(JSON.stringify({ action: 'config', conf: Number($('liveConf').value) })); };
        ws.onmessage = onMessage;
        ws.onerror = () => { App.showToast('Connection Error', 'Live connection to the backend failed.', 'error'); stop(); };
        ws.onclose = () => { if (running) { App.showToast('Disconnected', 'The backend closed the live connection.', 'warning'); stop(); } };
        running = true; inflight = false; fpsEma = null; lastDets = [];
        $('liveStopBtn').disabled = false;
        $('liveStartBtn').style.display = 'none'; $('liveStopBtn').style.display = '';
        stream.getVideoTracks()[0].addEventListener('ended', () => { if (running) { App.showToast('Camera Disconnected', 'The camera was disconnected.', 'error'); stop(); } });
        setStatus('Live', 'ok');
        loop();
    }

    async function switchCamera() {
        closeCamera();
        try { await openCamera(); } catch (e) { App.showToast('Camera Error', e.message, 'error'); stop(); }
    }

    function loop() {
        if (!running) return;
        const v = $('liveVideo');
        if (!inflight && ws && ws.readyState === 1 && v.videoWidth) {
            const s = Math.min(1, MAX_W / v.videoWidth);
            grab.width = Math.round(v.videoWidth * s); grab.height = Math.round(v.videoHeight * s);
            grab.getContext('2d').drawImage(v, 0, 0, grab.width, grab.height);
            inflight = true;
            grab.toBlob((b) => { if (b && ws && ws.readyState === 1) ws.send(b); else inflight = false; }, 'image/jpeg', 0.75);
        }
        draw();
        raf = requestAnimationFrame(loop);
    }

    function onMessage(ev) {
        let m; try { m = JSON.parse(ev.data); } catch (e) { return; }
        if (m.type === 'error') { App.showToast('Live Error', m.message, 'error'); inflight = false; return; }
        if (m.type !== 'result') return;
        inflight = false;
        lastDets = m.detections; lastDims = m.image_dimensions;
        const f = m.fps; if (f) fpsEma = fpsEma ? fpsEma * 0.8 + f * 0.2 : f;
        $('liveCorn').textContent = m.current.corn; $('liveWeed').textContent = m.current.weed;
        $('liveUCorn').textContent = m.unique_estimate.corn; $('liveUWeed').textContent = m.unique_estimate.weed;
        $('liveFps').textContent = fpsEma ? fpsEma.toFixed(1) : '-';
        $('liveMs').textContent = m.inference_ms + ' ms';
    }

    function draw() {
        const v = $('liveVideo'), c = $('liveCanvas');
        const r = v.getBoundingClientRect();
        if (c.width !== Math.round(r.width) || c.height !== Math.round(r.height)) { c.width = Math.round(r.width); c.height = Math.round(r.height); }
        const g = c.getContext('2d'); g.clearRect(0, 0, c.width, c.height);
        if (!lastDims || !v.videoWidth) return;
        // video element uses object-fit: contain -> compute letterbox
        const sc = Math.min(c.width / lastDims.width, c.height / lastDims.height);
        const ox = (c.width - lastDims.width * sc) / 2, oy = (c.height - lastDims.height * sc) / 2;
        g.font = '600 11px "JetBrains Mono", monospace';
        lastDets.forEach(d => {
            const col = d.class === 'weed' ? '#e11d48' : '#10b981';
            const x = ox + d.x * sc, y = oy + d.y * sc, w = d.width * sc, h = d.height * sc;
            g.lineWidth = 2; g.strokeStyle = col; g.strokeRect(x, y, w, h);
            const t = `${d.class.toUpperCase()} ${(d.confidence * 100).toFixed(0)}%`;
            const tw = g.measureText(t).width + 8;
            g.fillStyle = col; g.fillRect(x, Math.max(y - 16, 0), tw, 16);
            g.fillStyle = '#fff'; g.fillText(t, x + 4, Math.max(y - 4, 12));
        });
    }

    function stop() {
        const was = running;
        running = false; inflight = false;
        if (raf) cancelAnimationFrame(raf);
        if (ws) { try { if (ws.readyState === 1) ws.send(JSON.stringify({ action: 'stop' })); ws.onclose = null; ws.close(); } catch (e) { /* ignore */ } ws = null; }
        closeCamera();
        lastDets = [];
        const c = $('liveCanvas'); if (c) c.getContext('2d').clearRect(0, 0, c.width, c.height);
        if ($('liveStartBtn')) { $('liveStartBtn').disabled = false; $('liveStartBtn').style.display = ''; $('liveStopBtn').style.display = 'none'; }
        if (was) { setStatus('Stopped', 'info'); setTimeout(() => { HistoryManager.refresh(); DashboardManager.refresh(); }, 600); }
    }

    return { init, start, stop };
})();
