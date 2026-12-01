"""PDF and CSV report generation from stored detection data (never from static samples)."""
import csv
import io
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from . import config

GREEN = colors.HexColor("#166534")
LIMITS = (
    "Counts are object-count based: the weed percentage is Weed / (Corn + Weed) and is NOT weed-covered land area. "
    "The model was trained on maize/weed imagery from a public dataset (CornWeed, Zenodo) and may be less reliable for "
    "other crops, growth stages, lighting or camera angles, under heavy occlusion, or for plants unlike the training data. "
    "Verify results in the field before taking spraying decisions."
)


def _fit_image(path, max_w, max_h):
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    s = min(max_w / w, max_h / h)
    return Image(str(path), width=w * s, height=h * s)


def session_pdf(s: dict, model_meta: dict) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                            title=f"AgroVision AI Report {s['id']}")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=GREEN, fontSize=20, alignment=0)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=GREEN, fontSize=12.5, spaceBefore=10)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("s", parent=body, fontSize=8, textColor=colors.HexColor("#475569"))
    tot = s["corn_count"] + s["weed_count"]
    pct = f"{s['weed_count'] / tot * 100:.1f}%" if tot else "n/a (no detections)"
    st = []
    st += [Paragraph("AgroVision AI - Corn &amp; Weed Detection Report", h1),
           Paragraph(f"Report ID: <b>{s['id']}</b> &nbsp;|&nbsp; Detected: {s['created_at'].replace('T', ' ')[:19]} UTC "
                     f"&nbsp;|&nbsp; Type: {s['type']}", body), Spacer(1, 6)]

    def table(rows, widths, header=False):
        t = Table(rows, colWidths=widths)
        style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")), ("FONTSIZE", (0, 0), (-1, -1), 9),
                 ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f0fdf4"))]
        if header:
            style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                     ("BACKGROUND", (0, 0), (-1, 0), GREEN), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                     ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")])]
        t.setStyle(TableStyle(style))
        return t

    st.append(Paragraph("Input", h2))
    st.append(table([["File", s.get("filename") or "-"], ["Dimensions", f"{s.get('width')} x {s.get('height')} px"
                                                          if s.get("width") else "-"]], [40 * mm, 130 * mm]))
    for label, key in (("Original image", "original_path"), ("Annotated detection result", "output_path")):
        p = s.get(key)
        if p and Path(p).exists() and Path(p).suffix.lower() in {".jpg", ".jpeg", ".png"}:
            st += [Paragraph(label, h2), _fit_image(p, 170 * mm, 85 * mm)]
    ex = s.get("extra") or {}
    st.append(Paragraph("Summary", h2))
    rows = [["Corn count (current/total detections)", str(s["corn_count"])], ["Weed count", str(s["weed_count"])],
            ["Total objects", str(tot)], ["Weed count percentage (object-count based)", pct],
            ["Average confidence", f"{s['avg_confidence'] * 100:.1f}%" if s.get("avg_confidence") is not None else "-"],
            ["Status", s.get("status", "")], ["Processing time", f"{s['inference_ms']:.1f} ms" if s.get("inference_ms") else "-"]]
    if s["type"] == "video":
        rows += [["Frames processed / total", f"{ex.get('frames_processed')} / {ex.get('frames_total')}"],
                 ["Average inference FPS", str(ex.get("avg_fps"))],
                 ["Estimated unique corn / weed plants (tracking)", f"{ex.get('unique_corn')} / {ex.get('unique_weed')}"],
                 ["Total processing time", f"{ex.get('processing_seconds')} s"]]
    st.append(table(rows, [85 * mm, 85 * mm]))
    st.append(Paragraph("Model", h2))
    st.append(table([["Model version", s.get("model_version") or model_meta.get("version", "-")],
                     ["Architecture", model_meta.get("architecture", "-")],
                     ["Weights", model_meta.get("weights_file", "-")],
                     ["Confidence / IoU thresholds", f"{model_meta.get('conf_threshold')} / {model_meta.get('iou_threshold')}"]],
                    [40 * mm, 130 * mm]))
    st.append(Paragraph("Individual detections", h2))
    dets = s.get("detections", [])
    if dets:
        rows = [["#", "Class", "Confidence", "x", "y", "w", "h", "Zone"]]
        for d in dets[:300]:
            rows.append([d["det_index"], d["cls"], f"{d['confidence'] * 100:.1f}%", f"{d['x']:.0f}", f"{d['y']:.0f}",
                         f"{d['w']:.0f}", f"{d['h']:.0f}", d.get("location") or ""])
        st.append(table(rows, [10 * mm, 22 * mm, 26 * mm, 18 * mm, 18 * mm, 18 * mm, 18 * mm, 30 * mm], header=True))
        if len(dets) > 300:
            st.append(Paragraph(f"Showing first 300 of {len(dets)} detections; see CSV export for all.", small))
    else:
        st.append(Paragraph("No corn or weeds were detected above the confidence threshold.", body))
    st += [Paragraph("Limitations", h2), Paragraph(LIMITS, small)]
    doc.build(st)
    return buf.getvalue()


def sessions_csv(rows: list) -> str:
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["session_id", "type", "filename", "created_at_utc", "corn", "weed", "total", "weed_count_percentage",
                "avg_confidence_pct", "inference_ms", "model_version", "status"])
    for s in rows:
        tot = s["corn_count"] + s["weed_count"]
        w.writerow([s["id"], s["type"], s.get("filename"), s["created_at"], s["corn_count"], s["weed_count"], tot,
                    round(s["weed_count"] / tot * 100, 1) if tot else 0,
                    round(s["avg_confidence"] * 100, 1) if s.get("avg_confidence") is not None else "",
                    round(s["inference_ms"], 1) if s.get("inference_ms") else "", s.get("model_version"), s.get("status")])
    return out.getvalue()


def detections_csv(s: dict) -> str:
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["session_id", "index", "class", "confidence", "x", "y", "width", "height", "zone"])
    for d in s.get("detections", []):
        w.writerow([s["id"], d["det_index"], d["cls"], d["confidence"], d["x"], d["y"], d["w"], d["h"], d.get("location")])
    return out.getvalue()
