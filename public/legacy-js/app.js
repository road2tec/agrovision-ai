/**
 * AgroVision AI - Core App Controller & Router
 * Manages view switching, navbar state, toasts, and modal dialogs
 */

const MODEL_MODAL_HTML = `
    <p style="margin-bottom:1rem;"><strong>YOLOv8-MLD</strong> is a lightweight YOLOv8 variant for weed detection in cornfields.</p>
    <div style="background-color:var(--bg-subtle);padding:1rem;border-radius:var(--radius-md);font-family:'JetBrains Mono',monospace;font-size:.85rem;margin-bottom:1rem;">
        Key components:<br>
        &bull; C2f-ML: C2f with Mixed Local Channel Attention (MLCA)<br>
        &bull; ML-BiFPN: bidirectional feature pyramid with learnable fusion weights and P2/P3 interaction<br>
        &bull; TDADH: Task Dynamically Aligned Detection Head (shared convs, DCNv2)<br>
        &bull; MPDIoU: Minimum Point Distance IoU box loss<br>
        &bull; LAMP channel pruning + knowledge distillation
    </div>
    <p style="font-size:.9rem;color:var(--text-muted);">The model actually deployed in this app, and its measured metrics, are shown on the Dashboard (Model card).</p>`;
const API_MODAL_HTML = `
    <p style="margin-bottom:1rem;">The frontend talks to a local FastAPI backend (same origin; Vite proxies <code>/api</code> in development).</p>
    <div style="background-color:#0f172a;color:#a7f3d0;padding:1rem;border-radius:var(--radius-md);font-family:'JetBrains Mono',monospace;font-size:.8rem;overflow-x:auto;line-height:1.7;">
        GET&nbsp;&nbsp;/api/health<br>GET&nbsp;&nbsp;/api/model/info<br>POST /api/detect/image&nbsp;&nbsp;(multipart: image)<br>
        POST /api/detect/video&nbsp;&nbsp;(multipart: video)<br>WS&nbsp;&nbsp;&nbsp;/api/detect/live<br>
        GET&nbsp;&nbsp;/api/detections/history<br>GET&nbsp;&nbsp;/api/detections/statistics<br>
        GET&nbsp;&nbsp;/api/reports/pdf?id=&lt;session&gt;<br>GET&nbsp;&nbsp;/api/reports/csv[?id=&lt;session&gt;]<br>DELETE /api/detections/history<br><br>
        Interactive docs: <a href="/docs" target="_blank" style="color:#6ee7b7;">/docs</a>
    </div>`;

const App = (() => {
    let currentView = 'dashboardView';

    function init() {
        setupNavigation();
        setupModals();
        
        // Initialize Modules
        UploadManager.init();
        DetectionManager.init();
        ResultsManager.init();
        AnalyticsManager.init();
        HistoryManager.init();
        VideoManager.init();
        LiveManager.init();
        DashboardManager.init();
        setupModeTabs();

        // Handle initial URL hash routing
        handleHashChange();
        window.addEventListener('hashchange', handleHashChange);
    }

    function setMode(mode) {
        document.querySelectorAll('.mode-tab').forEach(t => t.classList.toggle('active', t.dataset.mode === mode));
        const map = { image: 'imageMode', video: 'videoMode', live: 'liveMode' };
        Object.entries(map).forEach(([k, id]) => { const el = document.getElementById(id); if (el) el.style.display = k === mode ? '' : 'none'; });
        if (mode !== 'live') LiveManager.stop();   // release the camera when leaving live mode
    }

    function setupModeTabs() {
        document.querySelectorAll('.mode-tab').forEach(t => t.addEventListener('click', () => setMode(t.dataset.mode)));
        setMode('image');
    }

    function setupNavigation() {
        const navLinks = document.querySelectorAll('.nav-link');
        navLinks.forEach(link => {
            link.addEventListener('click', (e) => {
                const targetView = link.getAttribute('data-view');
                if (targetView) {
                    e.preventDefault();
                    navigateTo(targetView);
                    window.location.hash = targetView.replace('View', '').toLowerCase();
                }
            });
        });

        // Mobile Menu Toggle
        const navToggle = document.getElementById('navToggle');
        const navLinksContainer = document.getElementById('navLinks');
        if (navToggle && navLinksContainer) {
            navToggle.addEventListener('click', () => {
                navLinksContainer.classList.toggle('active');
            });
        }
    }

    function handleHashChange() {
        const hash = window.location.hash.replace('#', '').toLowerCase();
        const routes = {
            'dashboard': 'dashboardView',
            'detection': 'detectionView',
            'analytics': 'analyticsView',
            'history': 'historyView',
            'about': 'aboutView',
            'help': 'helpView'
        };

        if (routes[hash]) {
            navigateTo(routes[hash]);
        } else {
            navigateTo('dashboardView');
        }
    }

    function navigateTo(viewId) {
        const views = document.querySelectorAll('.view-section');
        views.forEach(v => v.classList.remove('active'));

        const targetEl = document.getElementById(viewId);
        if (targetEl) {
            targetEl.classList.add('active');
            currentView = viewId;
            window.scrollTo({ top: 0, behavior: 'smooth' });
        }

        // Update Navbar Active State
        const navLinks = document.querySelectorAll('.nav-link');
        navLinks.forEach(link => {
            const linkView = link.getAttribute('data-view');
            if (linkView === viewId) {
                link.classList.add('active');
            } else {
                link.classList.remove('active');
            }
        });

        // Close Mobile Nav if open
        const navLinksContainer = document.getElementById('navLinks');
        if (navLinksContainer) navLinksContainer.classList.remove('active');

        if (viewId !== 'detectionView' && window.LiveManager) LiveManager.stop();
        if (viewId === 'analyticsView') AnalyticsManager.refresh();
        if (viewId === 'dashboardView' && window.DashboardManager) DashboardManager.refresh();
        if (viewId === 'historyView' && window.HistoryManager) HistoryManager.refresh();
    }

    function showToast(title, message, type = 'info') {
        let container = document.getElementById('toastContainer');
        if (!container) {
            container = document.createElement('div');
            container.id = 'toastContainer';
            container.className = 'toast-container';
            document.body.appendChild(container);
        }

        const icons = {
            info: 'fa-circle-info',
            error: 'fa-circle-exclamation',
            warning: 'fa-triangle-exclamation',
            success: 'fa-circle-check'
        };

        const toast = document.createElement('div');
        toast.className = `toast toast-${type}`;
        toast.innerHTML = `
            <i class="fas ${icons[type] || 'fa-info-circle'} toast-icon"></i>
            <div class="toast-content">
                <div class="toast-title">${title}</div>
                <div class="toast-message">${message}</div>
            </div>
        `;

        container.appendChild(toast);

        setTimeout(() => {
            toast.style.opacity = '0';
            toast.style.transform = 'translateY(10px)';
            setTimeout(() => toast.remove(), 300);
        }, 4000);
    }

    function setupModals() {
        const backdrop = document.getElementById('modalBackdrop');
        const closeBtns = document.querySelectorAll('.close-modal-btn');

        if (!backdrop) return;

        closeBtns.forEach(btn => {
            btn.addEventListener('click', () => {
                backdrop.classList.remove('show');
            });
        });

        backdrop.addEventListener('click', (e) => {
            if (e.target === backdrop) {
                backdrop.classList.remove('show');
            }
        });

        const openPaperModalBtn = document.getElementById('openPaperModalBtn');
        if (openPaperModalBtn) {
            openPaperModalBtn.addEventListener('click', () => {
                document.getElementById('modalTitle').textContent = 'YOLOv8-MLD Model Architecture';
                document.getElementById('modalBodyContent').innerHTML = MODEL_MODAL_HTML;
                backdrop.classList.add('show');
            });
        }

        const openApiModalBtn = document.getElementById('openApiModalBtn');
        if (openApiModalBtn) {
            openApiModalBtn.addEventListener('click', () => {
                document.getElementById('modalTitle').textContent = 'Backend API';
                document.getElementById('modalBodyContent').innerHTML = API_MODAL_HTML;
                backdrop.classList.add('show');
            });
        }
    }

    return {
        init,
        navigateTo,
        showSection: navigateTo,
        setMode,
        showToast
    };
})();

window.App = App;
