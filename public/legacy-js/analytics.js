/**
 * AgroVision AI - Analytics (Chart.js) driven by /api/detections/statistics. No hardcoded numbers.
 */
const AnalyticsManager = (() => {
    let distributionChart = null, confidenceChart = null, trendChart = null;

    const setText = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };

    function init() { refresh(); }

    async function refresh() {
        let st;
        try { st = await AgroAPI.statistics(); }
        catch (e) { setText('kpiImages', '-'); return; }
        setText('kpiImages', st.total_sessions);
        setText('kpiImagesLabel', `Sessions (${st.images_analyzed} images, ${st.videos_analyzed} videos, ${st.live_sessions} live)`);
        setText('kpiWeeds', st.total_weed);
        setText('kpiCorn', st.total_corn);
        setText('kpiConf', st.average_confidence != null ? st.average_confidence + '%' : '-');
        setText('kpiWeedPct', st.total_objects ? st.weed_count_percentage + '%' : '-');
        setText('kpiLatency', st.average_inference_ms != null ? st.average_inference_ms + ' ms' : '-');
        const empty = document.getElementById('analyticsEmpty');
        if (empty) empty.style.display = st.total_sessions ? 'none' : 'block';
        draw(st);
    }

    function draw(st) {
        if (!window.Chart) return;
        const distCtx = document.getElementById('distributionChart');
        const confCtx = document.getElementById('confidenceChart');
        const trendCtx = document.getElementById('trendChart');
        const font = { family: 'Plus Jakarta Sans', size: 12, weight: '600' };

        if (distCtx) {
            if (distributionChart) distributionChart.destroy();
            const tot = st.total_corn + st.total_weed;
            distributionChart = new Chart(distCtx, {
                type: 'doughnut',
                data: { labels: ['Corn (Crops)', 'Weed (Invasive)'], datasets: [{ data: [st.total_corn, st.total_weed], backgroundColor: ['#10b981', '#e11d48'], borderWidth: 0, hoverOffset: 6 }] },
                options: { responsive: true, maintainAspectRatio: false, cutout: '70%',
                    plugins: { legend: { position: 'bottom', labels: { font, padding: 20 } },
                        tooltip: { callbacks: { label: (c) => ` ${c.label}: ${c.raw} (${tot ? (c.raw / tot * 100).toFixed(1) : 0}%)` } } } }
            });
        }
        if (confCtx) {
            if (confidenceChart) confidenceChart.destroy();
            const h = st.confidence_histogram;
            confidenceChart = new Chart(confCtx, {
                type: 'bar',
                data: { labels: h.map(b => b.label), datasets: [
                    { label: 'Corn Detections', data: h.map(b => b.corn), backgroundColor: '#10b981', borderRadius: 6 },
                    { label: 'Weed Detections', data: h.map(b => b.weed), backgroundColor: '#e11d48', borderRadius: 6 }] },
                options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: 'bottom', labels: { font } } },
                    scales: { x: { grid: { display: false } }, y: { grid: { color: '#f1f5f9' }, beginAtZero: true } } }
            });
        }
        if (trendCtx) {
            if (trendChart) trendChart.destroy();
            const t = st.trend;
            trendChart = new Chart(trendCtx, {
                type: 'line',
                data: { labels: t.map(d => d.day), datasets: [
                    { label: 'Corn', data: t.map(d => d.corn), borderColor: '#10b981', backgroundColor: 'rgba(16,185,129,.12)', tension: .3, fill: true },
                    { label: 'Weed', data: t.map(d => d.weed), borderColor: '#e11d48', backgroundColor: 'rgba(225,29,72,.10)', tension: .3, fill: true }] },
                options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: 'bottom', labels: { font } } },
                    scales: { x: { grid: { display: false } }, y: { grid: { color: '#f1f5f9' }, beginAtZero: true } } }
            });
        }
    }

    return { init, refresh, renderCharts: refresh };
})();
