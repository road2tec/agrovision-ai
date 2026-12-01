/**
 * AgroVision AI - Detection History (MongoDB-backed through the API).
 * Search, filter by type, sort, view, delete, clear, and export PDF / CSV.
 */
const HistoryManager = (() => {
    let items = [];
    let total = 0;
    const state = { q: '', type: '', sort: 'date', order: 'desc' };
    let timer = null;

    const esc = (s) => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    const fmtDate = (iso) => new Date(iso).toLocaleString('en-GB', { day: '2-digit', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' });

    function init() {
        const q = document.getElementById('historySearch');
        const type = document.getElementById('historyType');
        const sort = document.getElementById('historySort');
        if (q) q.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(() => { state.q = q.value.trim(); refresh(); }, 250); });
        if (type) type.addEventListener('change', () => { state.type = type.value; refresh(); });
        if (sort) sort.addEventListener('change', () => { const [s, o] = sort.value.split(':'); state.sort = s; state.order = o; refresh(); });
        const csv = document.getElementById('historyCsvBtn');
        if (csv) csv.addEventListener('click', () => window.open(AgroAPI.csvUrl(''), '_blank'));
        const clr = document.getElementById('historyClearBtn');
        if (clr) clr.addEventListener('click', async () => {
            if (!items.length || !window.confirm('Delete ALL detection history and stored images? This cannot be undone.')) return;
            try { const r = await AgroAPI.clearHistory(); App.showToast('History Cleared', `${r.deleted} sessions deleted.`, 'success'); refresh(); DashboardManager.refresh(); }
            catch (e) { App.showToast('Clear Failed', e.message, 'error'); }
        });
        refresh();
    }

    async function refresh() {
        try {
            const r = await AgroAPI.history({ ...state, limit: 200 });
            items = r.items; total = r.total;
            render();
        } catch (e) {
            const body = document.getElementById('historyTableBody');
            if (body) body.innerHTML = `<tr><td colspan="8" style="text-align:center;padding:2rem;color:var(--weed-color);">Could not load history: ${esc(e.message)}</td></tr>`;
        }
    }

    function render() {
        const body = document.getElementById('historyTableBody');
        if (!body) return;
        const count = document.getElementById('historyCount');
        if (count) count.textContent = `${total} session${total === 1 ? '' : 's'}`;
        if (!items.length) {
            body.innerHTML = `<tr><td colspan="8" style="text-align:center;padding:2rem;color:var(--text-muted);">No detection history yet. Run a detection to see it here.</td></tr>`;
            return;
        }
        body.innerHTML = '';
        items.forEach(it => {
            const tr = document.createElement('tr');
            const thumb = it.thumbnail_url ? `<img src="${AgroAPI.url(it.thumbnail_url)}" style="width:36px;height:36px;border-radius:6px;object-fit:cover;" alt="thumbnail">`
                : `<div style="width:36px;height:36px;border-radius:6px;background:var(--bg-subtle);display:grid;place-items:center;color:var(--primary);"><i class="fa-solid ${it.type === 'video' ? 'fa-film' : 'fa-video'}"></i></div>`;
            tr.innerHTML = `
                <td><span style="font-size:.85rem;color:var(--text-muted);">${fmtDate(it.created_at)}</span></td>
                <td><div style="display:flex;align-items:center;gap:.75rem;">${thumb}
                    <div><strong style="color:var(--dark-green);">${esc(it.filename)}</strong><div style="font-size:.72rem;color:var(--text-muted);text-transform:uppercase;">${esc(it.type)}${it.type !== 'image' ? ' (unique tracked)' : ''}</div></div></div></td>
                <td><span class="badge badge-weed">${it.weeds} Weeds</span></td>
                <td><span class="badge badge-corn">${it.corn} Corn</span></td>
                <td><span class="font-mono">${it.avg_confidence != null ? it.avg_confidence + '%' : '-'}</span></td>
                <td><span class="badge badge-primary">${esc(it.status)}</span></td>
                <td style="white-space:nowrap;">
                    <button class="btn btn-sm btn-outline h-view" title="View"><i class="fas fa-eye"></i></button>
                    <button class="btn btn-sm btn-outline h-pdf" title="PDF report"><i class="fas fa-file-pdf"></i></button>
                    <button class="btn btn-sm btn-outline h-csv" title="CSV"><i class="fas fa-file-csv"></i></button>
                    <button class="btn btn-sm btn-danger h-del" title="Delete"><i class="fas fa-trash-can"></i></button>
                </td>`;
            tr.querySelector('.h-view').addEventListener('click', () => view(it));
            tr.querySelector('.h-pdf').addEventListener('click', () => window.open(AgroAPI.pdfUrl(it.id), '_blank'));
            tr.querySelector('.h-csv').addEventListener('click', () => window.open(AgroAPI.csvUrl(it.id), '_blank'));
            tr.querySelector('.h-del').addEventListener('click', async () => {
                if (!window.confirm(`Delete "${it.filename}" from history?`)) return;
                try { await AgroAPI.deleteSession(it.id); App.showToast('Deleted', 'Session removed.', 'success'); refresh(); DashboardManager.refresh(); }
                catch (e) { App.showToast('Delete Failed', e.message, 'error'); }
            });
            body.appendChild(tr);
        });
    }

    async function view(it) {
        try {
            const full = await AgroAPI.getSession(it.id);
            if (full.type === 'image') {
                if (DetectionManager.showSavedResult(AgroAPI.url(full.original_url), full)) {
                    App.showToast('Session Restored', `Showing saved analysis for ${full.filename}`, 'success');
                }
            } else if (full.type === 'video') {
                App.navigateTo('detectionView');
                VideoManager.showResult(full);
            } else {
                App.showToast('Live Session', `${full.summary.corn_detected} corn / ${full.summary.weeds_detected} weeds (unique tracked estimate), ` +
                    `${full.extra.frames_processed} frames over ${full.extra.duration_seconds}s.`, 'info');
            }
        } catch (e) { App.showToast('Load Failed', e.message, 'error'); }
    }

    return { init, refresh, renderHistoryTable: render };
})();
