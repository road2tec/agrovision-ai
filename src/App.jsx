import React, { useEffect, useRef } from 'react';
import { legacyMarkup } from './legacyMarkup.js';

const modules = ['api.js','upload.js','detection.js','results.js','analytics.js','history.js','dashboard.js','video.js','live.js','app.js'];
function loadScript(src) {
  return new Promise((resolve, reject) => {
    const script = document.createElement('script'); script.src = src; script.async = false;
    script.onload = resolve; script.onerror = () => reject(new Error(`Could not load ${src}`));
    document.body.appendChild(script);
  });
}

/** React owns the application mount lifecycle. The original feature modules are retained
 * as compatibility modules so the existing UI interactions and visual design stay intact. */
export default function AgroVisionApp() {
  const initialized = useRef(false);
  useEffect(() => {
    let cancelled = false;
    (async () => {
      for (const file of modules) { await loadScript(`/legacy-js/${file}`); if (cancelled) return; }
      if (!cancelled && !initialized.current && window.App?.init) { initialized.current = true; window.App.init(); }
    })().catch(err => { console.error(err); const el=document.getElementById('toastContainer'); if(el) el.textContent='Some interface modules could not be loaded. Refresh the page.'; });
    return () => { cancelled = true; };
  }, []);
  return <div className="react-app" dangerouslySetInnerHTML={{ __html: legacyMarkup }} />;
}
