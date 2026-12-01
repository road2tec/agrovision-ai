/**
 * AgroVision AI - Dashboard: model status, real evaluation metrics (from models/model_info.json), recent activity.
 */
const DashboardManager = (() => {
    const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    const pct = (v) => (typeof v === 'number' ? (v * 100).toFixed(1) + '%' : 'n/a');

    async function refresh() {
        let health = null, info = null, st = null;
        try { health = await AgroAPI.health(); } catch (e) { /* backend offline */ }
        const pill = document.getElementById('footerModelPill');
        const badge = document.getElementById('modelStatusBadge');
        if (!health) {
            if (pill) pill.innerHTML = '<i class="fa-solid fa-circle-xmark"></i> Backend offline';
            if (badge) { badge.textContent = 'Backend offline'; badge.className = 'badge badge-weed'; }
            set('heroMap', 'n/a'); set('heroLatency', 'n/a');
            return;
        }
        if (health.model_loaded) {
            try { info = await AgroAPI.modelInfo(); } catch (e) { /* ignore */ }
        }
        if (pill) pill.innerHTML = health.model_loaded ? `<i class="fa-solid fa-microchip"></i> ${info && info.version ? info.version : 'Model'} ready (${health.device})`
            : '<i class="fa-solid fa-triangle-exclamation"></i> Model not loaded';
        if (badge) { badge.textContent = health.model_loaded ? 'Model online' : 'Model unavailable'; badge.className = 'badge ' + (health.model_loaded ? 'badge-primary' : 'badge-weed'); }
        if (info) {
            const ev = info.evaluation || {};
            set('heroMap', ev.map50 != null ? pct(ev.map50) : 'n/a');
            set('heroLatency', info.cpu_latency_ms != null ? `${info.cpu_latency_ms} ms` : 'n/a');
            set('modelVersion', info.version || '-');
            set('modelArch', info.architecture || '-');
            set('modelParams', info.parameters ? (info.parameters / 1e6).toFixed(2) + ' M' : '-');
            set('modelSize', info.weights_mb ? info.weights_mb + ' MB' : '-');
            set('modelPrecision', pct(ev.precision)); set('modelRecall', pct(ev.recall));
            set('modelMap50', pct(ev.map50)); set('modelMap5095', pct(ev.map50_95));
            set('modelEvalNote', ev.split ? `Measured on the held-out ${ev.split} split (${ev.images} images).` : 'No evaluation recorded.');
        }
        try {
            st = await AgroAPI.statistics();
            set('dashSessions', st.total_sessions); set('dashCorn', st.total_corn); set('dashWeed', st.total_weed);
            set('dashAvgConf', st.average_confidence != null ? st.average_confidence + '%' : '-');
            set('dashWeedPct', st.total_objects ? st.weed_count_percentage + '%' : '-');
            const rec = document.getElementById('dashRecent');
            if (rec) rec.innerHTML = st.recent.length ? st.recent.map(r => `<li><strong>${r.filename}</strong> <span class="badge badge-weed">${r.weeds} weed</span> <span class="badge badge-corn">${r.corn} corn</span></li>`).join('')
                : '<li style="color:var(--text-muted)">No activity yet.</li>';
        } catch (e) { /* ignore */ }
    }

    return { init: refresh, refresh };
})();
window.DashboardManager = DashboardManager;
