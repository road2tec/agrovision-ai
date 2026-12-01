/**
 * AgroVision AI - Video detection: upload, progress polling, annotated video, timeline, reports.
 */
const VideoManager = (() => {
    let file = null, pollTimer = null, chart = null, sessionId = null;
    const $ = (id) => document.getElementById(id);
    const MAX_MB = 500;

    function init() {
        const input = $('videoFileInput'), drop = $('videoDropzone');
        if (!input) return;
        $('videoBrowseBtn').addEventListener('click', (e) => { e.stopPropagation(); input.click(); });
        drop.addEventListener('click', () => input.click());
        ['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('dragover'); }));
        ['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('dragover'); }));
        drop.addEventListener('drop', (e) => { if (e.dataTransfer.files[0]) select(e.dataTransfer.files[0]); });
        input.addEventListener('change', () => { if (input.files[0]) select(input.files[0]); });
        $('videoStartBtn').addEventListener('click', start);
        $('videoResetBtn').addEventListener('click', reset);
        $('videoPdfBtn').addEventListener('click', () => sessionId && window.open(AgroAPI.pdfUrl(sessionId), '_blank'));
        $('videoCsvBtn').addEventListener('click', () => sessionId && window.open(AgroAPI.csvUrl(sessionId), '_blank'));
    }

    function select(f) {
        const ext = (f.name.split('.').pop() || '').toLowerCase();
        if (!['mp4', 'avi', 'mov', 'mkv', 'webm'].includes(ext)) return App.showToast('Invalid File Type', 'Use MP4, AVI, MOV, MKV or WEBM.', 'error');
        if (f.size > MAX_MB * 1024 * 1024) return App.showToast('File Too Large', `Maximum video size is ${MAX_MB} MB.`, 'error');
        file = f;
        $('videoPickedName').textContent = `${f.name} (${(f.size / 1048576).toFixed(1)} MB)`;
        $('videoPicked').style.display = 'flex';
        $('videoStartBtn').disabled = false;
    }

    async function start() {
        if (!file) return;
        $('videoStartBtn').disabled = true;
        $('videoProgressBox').style.display = 'block';
        $('videoResult').style.display = 'none';
        setProgress(0, 'Uploading...');
        try {
            const r = await AgroAPI.startVideo(file);
            sessionId = r.session_id;
            poll();
        } catch (e) {
            App.showToast('Upload Failed', e.message, 'error');
            $('videoProgressBox').style.display = 'none';
            $('videoStartBtn').disabled = false;
        }
    }

    function setProgress(p, label) {
        $('videoProgressBar').style.width = (p || 0) + '%';
        $('videoProgressLabel').textContent = label;
    }

    function poll() {
        clearTimeout(pollTimer);
        pollTimer = setTimeout(async () => {
            try {
                const s = await AgroAPI.videoStatus(sessionId);
                if (s.status === 'error') {
                    App.showToast('Video Failed', s.error || 'Processing failed', 'error');
                    $('videoProgressBox').style.display = 'none'; $('videoStartBtn').disabled = false; return;
                }
                if (s.status === 'done' && s.result) {
                    setProgress(100, 'Done');
                    showResult(s.result);
                    HistoryManager.refresh(); DashboardManager.refresh();
                    App.showToast('Video Processed', `${s.result.summary.corn_detected} corn / ${s.result.summary.weeds_detected} weeds (unique tracked).`, 'success');
                    return;
                }
                setProgress(s.progress, s.progress != null ? `Processing... ${s.progress}%` : `Processing... frame ${s.frames || 0}`);
            } catch (e) { App.showToast('Status Error', e.message, 'error'); return; }
            poll();
        }, 1000);
    }

    function showResult(r) {
        sessionId = r.session_id;
        $('videoUploadBox').style.display = 'none';
        $('videoProgressBox').style.display = 'none';
        $('videoResult').style.display = 'block';
        const vid = $('videoPlayer');
        vid.src = AgroAPI.url(r.annotated_url);
        const ex = r.extra || {};
        const set = (id, v) => { $(id).textContent = v; };
        set('vidCorn', r.summary.corn_detected); set('vidWeed', r.summary.weeds_detected);
        set('vidPct', r.summary.total_objects ? r.summary.weed_percentage + '%' : '-');
        set('vidFrames', `${ex.frames_processed ?? '-'} / ${ex.frames_total ?? '-'}`);
        set('vidFps', ex.avg_fps != null ? ex.avg_fps + ' FPS' : '-');
        set('vidTime', ex.processing_seconds != null ? ex.processing_seconds + ' s' : '-');
        set('vidPeak', `${ex.peak_corn_in_frame ?? '-'} corn / ${ex.peak_weed_in_frame ?? '-'} weed`);
        $('videoDownloadBtn').href = AgroAPI.url(r.annotated_url);
        $('videoDownloadBtn').download = `AgroVision_${(r.filename || 'video').replace(/\.[^.]+$/, '')}_annotated.mp4`;
        const tl = ex.timeline || [];
        if (window.Chart && tl.length) {
            if (chart) chart.destroy();
            chart = new Chart($('videoTimeline'), {
                type: 'line',
                data: { labels: tl.map(t => t.t + 's'), datasets: [
                    { label: 'Corn (in frame)', data: tl.map(t => t.corn), borderColor: '#10b981', tension: .25, pointRadius: 0 },
                    { label: 'Weed (in frame)', data: tl.map(t => t.weed), borderColor: '#e11d48', tension: .25, pointRadius: 0 }] },
                options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: 'bottom' } },
                    scales: { x: { ticks: { maxTicksLimit: 10 }, grid: { display: false } }, y: { beginAtZero: true } } }
            });
        }
        if (App.setMode) App.setMode('video');
    }

    function reset() {
        file = null; sessionId = null; clearTimeout(pollTimer);
        $('videoFileInput').value = '';
        $('videoPicked').style.display = 'none';
        $('videoStartBtn').disabled = true;
        $('videoResult').style.display = 'none';
        $('videoUploadBox').style.display = 'block';
        const v = $('videoPlayer'); if (v) { v.pause(); v.removeAttribute('src'); v.load(); }
    }

    return { init, showResult, reset };
})();
