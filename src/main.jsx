import React from 'react';
import { createRoot } from 'react-dom/client';
import { Chart, registerables } from 'chart.js';
import '@fortawesome/fontawesome-free/css/all.min.css';
import AgroVisionApp from './App.jsx';
import './react-shell.css';

// Chart.js is bundled (no CDN) so the app works offline; legacy modules use the global `Chart`.
Chart.register(...registerables);
window.Chart = Chart;

createRoot(document.getElementById('root')).render(<AgroVisionApp />);
