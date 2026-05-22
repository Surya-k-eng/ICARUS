######################################################################
# RUN ID      : 20260423_004626_D527D427
# DATETIME    : 2026-04-23 00:46:26
# EXPERIMENT  : pi5_orb_baseline
# SOURCE FILE : /home/admin/Desktop/cam/Benchmarker/test_cpu.py
######################################################################

#!/usr/bin/env python3
"""
PI 5 ORB DETECTION BENCHMARK — ROI-CONSTRAINED (KCF-style optimization)
========================================================================
CHANGES FROM BASELINE:
  - TrackingState machine: SEARCHING -> LOCKED -> LOST
  - LOCKED state: template match runs only on ROI around last known position
    instead of full frame → ~50x less template work
  - LOST state: re-expands ROI before falling back to full frame search
  - KCF tracker runs in parallel during LOCKED state as a cheap position
    predictor — it predicts next ROI center, template+ORB still does the
    actual confirmation (accuracy unchanged)
  - Full-frame search only happens in SEARCHING state or after track loss
  - Everything else (ORB confirm gate, PDF report, snapshots, playback)
    is identical to baseline — accuracy not touched

STATES:
  SEARCHING  : no lock yet   → full frame template match every FRAME_STEP
  LOCKED     : confirmed lock → ROI-only template match, KCF predicts center
  LOST       : ROI miss       → expanding ROI search, then full fallback

CONFIG additions (detection block):
  roi_pad          : pixels around last bbox for constrained search (default 120)
  lost_expand      : how many LOST frames before full-frame fallback (default 3)
  kcf_enabled      : true/false (default true)
"""

import cv2
import numpy as np
import time
import os
import sys
import json
import platform
import multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from io import StringIO
from enum import Enum, auto
import statistics
import uuid

CONFIG_PATH  = "config.json"
THIS_FILE    = os.path.abspath(__file__)
SNAPSHOT_DIR = "code_snapshots"
MASTER_FILE  = "master_snapshots.txt"

# ──────────────────────────── TRACKING STATE ────────────────────────────────
class TrackState(Enum):
    SEARCHING = auto()   # no lock, full frame scan
    LOCKED    = auto()   # confirmed lock, ROI scan + KCF predict
    LOST      = auto()   # KCF/ROI failed, expanding search before full fallback

@dataclass
class TrackContext:
    state:        TrackState = TrackState.SEARCHING
    last_bbox:    tuple      = None   # (x1, y1, x2, y2) of last confirmed detection
    last_center:  tuple      = None   # (cx, cy)
    lost_count:   int        = 0
    kcf_tracker:  object     = None   # cv2.TrackerKCF instance or None
    kcf_bbox:     tuple      = None   # KCF predicted (x, y, w, h)

# ──────────────────────────── RUN ID ────────────────────────────────────────
def make_run_id(dt: datetime) -> str:
    return f"{dt.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8].upper()}"

# ──────────────────────────── SNAPSHOT ──────────────────────────────────────
def save_code_snapshots(run_id: str, run_dt: datetime, cfg: dict):
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    try:
        with open(THIS_FILE, 'r') as f:
            source = f.read()
    except Exception as e:
        print(f"  [SNAPSHOT] WARNING: Could not read source file: {e}")
        source = "# Source could not be read at runtime\n"

    exp_name = cfg.get('run_meta', {}).get('experiment_name', 'unnamed')
    header = (
        f"{'#'*70}\n"
        f"# RUN ID      : {run_id}\n"
        f"# DATETIME    : {run_dt.strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"# EXPERIMENT  : {exp_name}\n"
        f"# SOURCE FILE : {THIS_FILE}\n"
        f"{'#'*70}\n\n"
    )
    snap_path = os.path.join(SNAPSHOT_DIR, f"{run_id}.py")
    with open(snap_path, 'w') as f:
        f.write(header + source)
    print(f"  [SNAPSHOT] Code snapshot saved -> {snap_path}")

    with open(MASTER_FILE, 'a') as f:
        f.write(f"\n\n{'='*70}\n{header}{source}")
    print(f"  [SNAPSHOT] Appended to master  -> {os.path.abspath(MASTER_FILE)}")
    return snap_path

# ──────────────────────────── LOAD CONFIG ───────────────────────────────────
DEFAULT_ROI_CFG = {
    "roi_pad":    120,
    "lost_expand": 3,
    "kcf_enabled": True,
}

def load_config(path: str) -> dict:
    if not Path(path).is_file():
        print(f"ERROR: config not found -> {path}")
        sys.exit(1)
    with open(path) as f:
        cfg = json.load(f)
    # inject defaults for new keys so old config.json still works
    for k, v in DEFAULT_ROI_CFG.items():
        cfg['detection'].setdefault(k, v)
    print(f"  Config loaded from: {path}\n")
    return cfg

# ──────────────────────────── TIMING STORE ──────────────────────────────────
@dataclass
class FrameTiming:
    frame_idx:      int
    decode_ms:      float = 0.0
    grayscale_ms:   float = 0.0
    template_ms:    float = 0.0
    orb_ms:         float = 0.0
    total_ms:       float = 0.0
    template_score: float = 0.0
    orb_matches:    int   = 0
    confirmed:      bool  = False
    search_mode:    str   = "FULL"   # "FULL" | "ROI" | "ROI_EXPAND"

# ──────────────────────────── WORKER GLOBALS ────────────────────────────────
_TEMPLATE_THRESHOLD    = None
_ORB_CONFIRM_THRESHOLD = None
_ORB_RATIO_TEST        = None
_ORB_FEATURES          = None
_ZOOM_PAD              = None

def init_worker(tmpl_thresh, orb_confirm, orb_ratio, orb_feat, zoom_pad):
    global _TEMPLATE_THRESHOLD, _ORB_CONFIRM_THRESHOLD
    global _ORB_RATIO_TEST, _ORB_FEATURES, _ZOOM_PAD
    _TEMPLATE_THRESHOLD    = tmpl_thresh
    _ORB_CONFIRM_THRESHOLD = orb_confirm
    _ORB_RATIO_TEST        = orb_ratio
    _ORB_FEATURES          = orb_feat
    _ZOOM_PAD              = zoom_pad

# ──────────────────────────── CORE DETECTION (unchanged accuracy) ────────────
def process_frame_bench(frame_gray, ref_gray, des_ref, scaled_templates,
                        frame_idx, search_region=None):
    """
    search_region: (rx1, ry1, rx2, ry2) to restrict template search,
                   or None for full frame.
    Returns same interface as baseline + search_mode string.
    """
    ref_h, ref_w = ref_gray.shape
    fh, fw       = frame_gray.shape

    # ── crop frame to search region if provided ──────────────────────────────
    if search_region is not None:
        sr_x1, sr_y1, sr_x2, sr_y2 = search_region
        sr_x1 = max(0, sr_x1); sr_y1 = max(0, sr_y1)
        sr_x2 = min(fw, sr_x2); sr_y2 = min(fh, sr_y2)
        search_gray  = frame_gray[sr_y1:sr_y2, sr_x1:sr_x2]
        offset       = (sr_x1, sr_y1)
        search_mode  = "ROI"
    else:
        search_gray  = frame_gray
        offset       = (0, 0)
        search_mode  = "FULL"

    best_score, best_pt, best_scale = 0.0, None, 1.0

    t0 = time.perf_counter()
    for scale, tmpl in scaled_templates:
        th, tw = tmpl.shape
        if search_gray.shape[0] < th or search_gray.shape[1] < tw:
            continue   # ROI too small for this scale, skip
        res = cv2.matchTemplate(search_gray, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > best_score:
            best_score, best_pt, best_scale = max_val, max_loc, scale
    template_ms = (time.perf_counter() - t0) * 1000

    # translate best_pt back to full-frame coords
    if best_pt is not None:
        best_pt = (best_pt[0] + offset[0], best_pt[1] + offset[1])

    orb_matches, roi_rect = 0, None
    t1 = time.perf_counter()

    if best_score > _TEMPLATE_THRESHOLD and best_pt is not None:
        x, y = best_pt
        sw   = int(ref_w * best_scale)
        sh   = int(ref_h * best_scale)
        rx1  = max(0, x - _ZOOM_PAD)
        ry1  = max(0, y - _ZOOM_PAD)
        rx2  = min(fw, x + sw + _ZOOM_PAD)
        ry2  = min(fh, y + sh + _ZOOM_PAD)
        roi  = frame_gray[ry1:ry2, rx1:rx2]
        roi_rect = (rx1, ry1, rx2, ry2)

        orb = cv2.ORB_create(nfeatures=_ORB_FEATURES)
        _, des_roi = orb.detectAndCompute(roi, None)
        if des_roi is not None and len(des_roi) > 0:
            bf      = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            matches = bf.knnMatch(des_ref, des_roi, k=2)
            for pair in matches:
                if len(pair) == 2:
                    m, n = pair
                    if m.distance < _ORB_RATIO_TEST * n.distance:
                        orb_matches += 1

    orb_ms = (time.perf_counter() - t1) * 1000
    return frame_idx, {
        'best_score':  best_score,
        'orb_matches': orb_matches,
        'confirmed':   orb_matches >= _ORB_CONFIRM_THRESHOLD,
        'roi_rect':    roi_rect,
        'search_mode': search_mode,
    }, template_ms, orb_ms

# ──────────────────────────── ROI HELPER ────────────────────────────────────
def bbox_to_search_region(bbox, pad, frame_shape):
    """
    bbox: (x1, y1, x2, y2) of last confirmed detection
    Returns expanded search region (x1, y1, x2, y2) clamped to frame.
    """
    fh, fw = frame_shape
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    return (
        max(0,  cx - pad),
        max(0,  cy - pad),
        min(fw, cx + pad),
        min(fh, cy + pad),
    )

def kcf_bbox_to_search_region(kcf_bbox, pad, frame_shape):
    """
    kcf_bbox: (x, y, w, h) from KCF tracker update
    Returns search region centered on KCF prediction.
    """
    fh, fw = frame_shape
    x, y, w, h = [int(v) for v in kcf_bbox]
    cx = x + w // 2
    cy = y + h // 2
    return (
        max(0,  cx - pad),
        max(0,  cy - pad),
        min(fw, cx + pad),
        min(fh, cy + pad),
    )

def roi_rect_to_kcf_bbox(roi_rect):
    """Convert (x1,y1,x2,y2) detection bbox to KCF (x,y,w,h)."""
    x1, y1, x2, y2 = roi_rect
    return (x1, y1, x2 - x1, y2 - y1)

# ──────────────────────────── TEXT REPORT BUILDER ───────────────────────────
def build_report_text(cfg, timings, total_wall, total_frames, processed_frames,
                      video_fps, video_duration, run_dt, lock_count, run_id,
                      roi_stats=None) -> str:
    buf = StringIO()
    def p(*a, **kw): print(*a, **kw, file=buf)

    det, proc = cfg['detection'], cfg['processing']
    paths, meta = cfg['paths'], cfg.get('run_meta', {})
    sep  = "=" * 70
    sep2 = "-" * 70

    def ms_stats(vals):
        if not vals: return "N/A"
        avg = statistics.mean(vals)
        sd  = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return (f"avg={avg:.2f}ms  min={min(vals):.2f}ms  "
                f"max={max(vals):.2f}ms  stdev={sd:.2f}ms")

    decode_vals  = [t.decode_ms     for t in timings]
    gray_vals    = [t.grayscale_ms  for t in timings]
    tmpl_vals    = [t.template_ms   for t in timings]
    orb_vals     = [t.orb_ms        for t in timings]
    total_vals   = [t.total_ms      for t in timings]
    confirmed    = [t for t in timings if t.confirmed]
    scores       = [t.template_score for t in timings if t.template_score > 0]
    matches_list = [t.orb_matches    for t in timings if t.orb_matches    > 0]

    full_frames = [t for t in timings if t.search_mode == "FULL"]
    roi_frames  = [t for t in timings if t.search_mode == "ROI"]

    eff_fps    = processed_frames / total_wall if total_wall > 0 else 0
    throughput = total_frames     / total_wall if total_wall > 0 else 0

    p(f"\n{sep}")
    p(f"  PI 5 ORB DETECTION BENCHMARK REPORT  [ROI-CONSTRAINED]")
    p(f"{sep}")
    p(f"\n  RUN INFO\n{sep2}")
    p(f"  Run ID        : {run_id}")
    p(f"  Experiment    : {meta.get('experiment_name', 'unnamed')}")
    p(f"  Notes         : {meta.get('notes', '')}")
    p(f"  Run datetime  : {run_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    p(f"\n  CONFIG USED\n{sep2}")
    p(f"  video_path           : {paths['video_path']}")
    p(f"  ref_path             : {paths['ref_path']}")
    p(f"  template_threshold   : {det['template_threshold']}")
    p(f"  orb_confirm_thresh   : {det['orb_confirm_threshold']}")
    p(f"  orb_ratio_test       : {det['orb_ratio_test']}")
    p(f"  orb_features         : {det['orb_features']}")
    p(f"  scales               : {det['scales']}")
    p(f"  zoom_pad             : {det['zoom_pad']}")
    p(f"  roi_pad              : {det['roi_pad']}")
    p(f"  lost_expand          : {det['lost_expand']}")
    p(f"  kcf_enabled          : {det['kcf_enabled']}")
    p(f"  frame_step           : {proc['frame_step']}")
    p(f"  max_workers          : {proc['max_workers']}")
    p(f"\n  VIDEO\n{sep2}")
    p(f"  Duration      : {video_duration:.2f}s  |  FPS: {video_fps:.2f}")
    p(f"  Total frames  : {total_frames}  |  Processed: {processed_frames}")
    p(f"\n  THROUGHPUT\n{sep2}")
    p(f"  Wall time         : {total_wall:.2f}s")
    p(f"  Effective FPS     : {eff_fps:.2f} fps")
    p(f"  Equiv. full FPS   : {throughput:.2f} fps")
    p(f"  Time vs realtime  : {(total_wall/video_duration)*100:.1f}%  "
      f"({'FASTER' if total_wall < video_duration else 'SLOWER'} than realtime)")
    p(f"\n  ROI OPTIMIZATION STATS\n{sep2}")
    p(f"  Full-frame searches : {len(full_frames)} / {processed_frames}  "
      f"({100*len(full_frames)/processed_frames:.1f}%)")
    p(f"  ROI searches        : {len(roi_frames)} / {processed_frames}  "
      f"({100*len(roi_frames)/processed_frames:.1f}%)")
    if roi_frames and full_frames:
        avg_full = statistics.mean([t.template_ms for t in full_frames])
        avg_roi  = statistics.mean([t.template_ms for t in roi_frames])
        p(f"  Avg template ms FULL: {avg_full:.2f}ms")
        p(f"  Avg template ms ROI : {avg_roi:.2f}ms")
        p(f"  Speedup from ROI    : {avg_full/avg_roi:.1f}x")
    p(f"\n  PER-OPERATION TIMING  (over {processed_frames} frames)\n{sep2}")
    p(f"  Frame decode   : {ms_stats(decode_vals)}")
    p(f"  Grayscale cvt  : {ms_stats(gray_vals)}")
    p(f"  Template match : {ms_stats(tmpl_vals)}")
    p(f"  ORB detect     : {ms_stats(orb_vals)}")
    p(f"  Total/frame    : {ms_stats(total_vals)}")
    p(f"\n  DETECTION RESULTS\n{sep2}")
    p(f"  Template hits (>{det['template_threshold']}) : {len(scores)} / {processed_frames}  "
      f"({100*len(scores)/processed_frames:.1f}%)")
    if scores:
        p(f"  Template score    : avg={statistics.mean(scores):.3f}  "
          f"max={max(scores):.3f}  min={min(scores):.3f}")
    p(f"  ORB confirmed     : {len(confirmed)} / {processed_frames}  "
      f"({100*len(confirmed)/processed_frames:.1f}%)")
    if matches_list:
        p(f"  ORB matches       : avg={statistics.mean(matches_list):.1f}  "
          f"max={max(matches_list)}  min={min(matches_list)}")
    p(f"  Screenshots saved : {lock_count}")
    p(f"\n  BOTTLENECK ANALYSIS\n{sep2}")
    if total_vals:
        avg_t = statistics.mean(total_vals)
        ops = {
            "Frame decode  ": statistics.mean(decode_vals),
            "Grayscale cvt ": statistics.mean(gray_vals),
            "Template match": statistics.mean(tmpl_vals),
            "ORB detect    ": statistics.mean(orb_vals),
        }
        for name, val in sorted(ops.items(), key=lambda x: -x[1]):
            bar = "X" * int(40 * val / avg_t)
            p(f"  {name} : {val:6.2f}ms  {100*val/avg_t:5.1f}%  {bar}")
    p(f"\n  TOP 5 SLOWEST FRAMES\n{sep2}")
    for t in sorted(timings, key=lambda t: -t.total_ms)[:5]:
        p(f"  Frame {t.frame_idx:5d} : total={t.total_ms:.2f}ms  "
          f"tmpl={t.template_ms:.2f}ms  orb={t.orb_ms:.2f}ms  "
          f"score={t.template_score:.3f}  matches={t.orb_matches}  "
          f"mode={t.search_mode}  {'LOCK' if t.confirmed else 'NO LOCK'}")
    p(f"\n  VERDICT\n{sep2}")
    if eff_fps >= video_fps:
        p(f"  Pi 5 handles FRAME_STEP={proc['frame_step']} in real-time "
          f"({eff_fps:.1f} fps >= {video_fps:.1f} fps source)")
    else:
        needed = int(video_fps / eff_fps) + 1
        p(f"  Pi 5 at {eff_fps:.1f} fps below source {video_fps:.1f} fps. "
          f"Increase FRAME_STEP to ~{needed} for real-time.")
    p(f"\n{sep}\n")
    return buf.getvalue()

# ──────────────────────────── UNIFIED PDF REPORT ────────────────────────────
def generate_unified_pdf(run_id, run_dt, cfg, ref_path, lock_paths,
                         timings_confirmed, report_text, log_folder):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.units import cm
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                        Image, Table, TableStyle, PageBreak,
                                        HRFlowable, Preformatted)
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.enums import TA_CENTER
    except ImportError:
        print("  [PDF] reportlab not installed — pip install reportlab --break-system-packages")
        return None

    exp_name = cfg.get('run_meta', {}).get('experiment_name', 'unnamed')
    pdf_path = os.path.join(log_folder, f"{run_id}_{exp_name}_report.pdf")

    PAGE_W, PAGE_H = A4
    MARGIN   = 1.8 * cm
    usable_w = PAGE_W - 2 * MARGIN

    doc = SimpleDocTemplate(
        pdf_path, pagesize=A4,
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=MARGIN,  bottomMargin=MARGIN,
    )

    styles   = getSampleStyleSheet()
    C_DARK, C_RED, C_GREY, C_LGREY = '#1a1a2e', '#c0392b', '#555555', '#666666'

    s_title = ParagraphStyle('T', parent=styles['Title'],   fontSize=17, spaceAfter=4,  textColor=colors.HexColor(C_DARK))
    s_runid = ParagraphStyle('R', parent=styles['Normal'],  fontSize=8,  fontName='Courier', textColor=colors.HexColor(C_GREY))
    s_sec   = ParagraphStyle('S', parent=styles['Heading2'],fontSize=11, spaceBefore=10,spaceAfter=4, textColor=colors.HexColor(C_RED))
    s_cap   = ParagraphStyle('C', parent=styles['Normal'],  fontSize=8,  alignment=TA_CENTER, textColor=colors.HexColor(C_LGREY))
    s_lbl   = ParagraphStyle('L', parent=styles['Normal'],  fontSize=7,  leading=9, alignment=TA_CENTER, textColor=colors.HexColor('#333333'))
    s_mono  = ParagraphStyle('M', parent=styles['Code'],    fontSize=6.5,leading=9, fontName='Courier',
                              textColor=colors.HexColor(C_DARK), backColor=colors.HexColor('#f8f8f8'),
                              leftIndent=4, rightIndent=4, spaceBefore=2, spaceAfter=2)

    det  = cfg['detection']
    proc = cfg['processing']
    tmp_files = []

    def make_tmp_jpg(src, max_w, max_h):
        img = cv2.imread(src)
        if img is None: return None
        h, w = img.shape[:2]
        scale   = min(max_w / w, max_h / h, 1.0)
        resized = cv2.resize(img, (int(w * scale), int(h * scale)))
        tmp     = src + "_tmppdf.jpg"
        cv2.imwrite(tmp, resized, [cv2.IMWRITE_JPEG_QUALITY, 88])
        tmp_files.append(tmp)
        return tmp

    story = []

    # Page 1
    story.append(Paragraph("MISSILE LOCK BENCHMARK  [ROI-CONSTRAINED]", s_title))
    story.append(Paragraph(f"Run ID: {run_id}", s_runid))
    story.append(Paragraph(f"Experiment: {exp_name}   |   {run_dt.strftime('%Y-%m-%d %H:%M:%S')}", s_runid))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor(C_RED), spaceAfter=8))
    story.append(Paragraph("Run Configuration", s_sec))

    tdata = [
        ["Parameter",           "Value"],
        ["template_threshold",  str(det['template_threshold'])],
        ["orb_confirm_thresh",  str(det['orb_confirm_threshold'])],
        ["orb_ratio_test",      str(det['orb_ratio_test'])],
        ["orb_features",        str(det['orb_features'])],
        ["scales",              str(det['scales'])],
        ["zoom_pad",            str(det['zoom_pad'])],
        ["roi_pad",             str(det['roi_pad'])],
        ["lost_expand",         str(det['lost_expand'])],
        ["kcf_enabled",         str(det['kcf_enabled'])],
        ["frame_step",          str(proc['frame_step'])],
        ["max_workers",         str(proc['max_workers'])],
    ]
    ct = Table(tdata, colWidths=[6 * cm, 9 * cm])
    ct.setStyle(TableStyle([
        ('BACKGROUND',     (0, 0), (-1, 0),  colors.HexColor(C_DARK)),
        ('TEXTCOLOR',      (0, 0), (-1, 0),  colors.white),
        ('FONTNAME',       (0, 0), (-1, 0),  'Helvetica-Bold'),
        ('FONTSIZE',       (0, 0), (-1, -1), 8),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#f5f5f5'), colors.white]),
        ('GRID',           (0, 0), (-1, -1), 0.4, colors.HexColor('#cccccc')),
        ('LEFTPADDING',    (0, 0), (-1, -1), 6),
        ('RIGHTPADDING',   (0, 0), (-1, -1), 6),
        ('TOPPADDING',     (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING',  (0, 0), (-1, -1), 3),
    ]))
    story.append(ct)
    story.append(Spacer(1, 12))
    story.append(Paragraph("Reference (Seed) Image", s_sec))
    story.append(Paragraph("The target template the detector searches for in every frame.", s_cap))
    story.append(Spacer(1, 6))
    seed_tmp = make_tmp_jpg(ref_path, 900, 600)
    if seed_tmp:
        si = cv2.imread(seed_tmp)
        sh, sw = si.shape[:2]
        w_pt = usable_w * 0.6
        h_pt = w_pt * sh / sw
        ri = Image(seed_tmp, width=w_pt, height=h_pt)
        ri.hAlign = 'CENTER'
        story.append(ri)
        story.append(Spacer(1, 4))
        story.append(Paragraph(f"Path: {ref_path}", s_cap))

    # Page 2
    story.append(PageBreak())
    story.append(Paragraph("Performance Analysis Report", s_title))
    story.append(Paragraph(f"Run ID: {run_id}", s_runid))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor(C_RED), spaceAfter=10))
    story.append(Preformatted(report_text, s_mono))

    # Page 3+
    story.append(PageBreak())
    n = len(lock_paths)
    story.append(Paragraph(f"Confirmed Lock Screenshots — Collage ({n} frames)", s_title))
    story.append(Paragraph(f"Run ID: {run_id}", s_runid))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor(C_RED), spaceAfter=10))

    if n == 0:
        story.append(Spacer(1, 20))
        story.append(Paragraph("No confirmed locks detected in this run.", styles['Normal']))
    else:
        COLS   = 3
        CELL_W = (usable_w - (COLS - 1) * 3) / COLS
        CELL_H = CELL_W * 0.5625
        t_lookup  = {t.frame_idx: t for t in timings_confirmed}
        grid_rows = []
        imgs_row  = []
        lbls_row  = []
        for i, lp in enumerate(sorted(lock_paths)):
            fidx, score, matches = 0, 0.0, 0
            try:
                fidx = int(os.path.basename(lp).split('_frame')[1].split('_')[0])
                t    = t_lookup.get(fidx)
                if t: score, matches = t.template_score, t.orb_matches
            except Exception:
                pass
            tmp = make_tmp_jpg(lp, int(CELL_W * 3.8), int(CELL_H * 3.8))
            if tmp is None: continue
            imgs_row.append(Image(tmp, width=CELL_W, height=CELL_H))
            lbls_row.append(Paragraph(
                f"Frame {fidx}<br/>Score:{score:.3f}  Matches:{matches}", s_lbl))
            if len(imgs_row) == COLS or i == n - 1:
                while len(imgs_row) < COLS:
                    imgs_row.append(Paragraph("", styles['Normal']))
                    lbls_row.append(Paragraph("", styles['Normal']))
                grid_rows.append(imgs_row)
                grid_rows.append(lbls_row)
                imgs_row, lbls_row = [], []
        if grid_rows:
            gt = Table(grid_rows, colWidths=[CELL_W] * COLS, hAlign='CENTER')
            gt.setStyle(TableStyle([
                ('ALIGN',         (0, 0), (-1, -1), 'CENTER'),
                ('VALIGN',        (0, 0), (-1, -1), 'MIDDLE'),
                ('TOPPADDING',    (0, 0), (-1, -1), 4),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
                ('LEFTPADDING',   (0, 0), (-1, -1), 3),
                ('RIGHTPADDING',  (0, 0), (-1, -1), 3),
                ('ROWBACKGROUNDS',(0, 0), (-1, -1), [colors.HexColor('#f9f9f9'), colors.white]),
                ('BOX',           (0, 0), (-1, -1), 0.3, colors.HexColor('#dddddd')),
            ]))
            story.append(gt)

    doc.build(story)
    for tmp in tmp_files:
        try: os.remove(tmp)
        except Exception: pass

    print(f"  [PDF] Unified report saved -> {pdf_path}")
    return pdf_path

# ──────────────────────────── MAIN ──────────────────────────────────────────
def main():
    cfg    = load_config(CONFIG_PATH)
    run_dt = datetime.now()
    run_id = make_run_id(run_dt)

    print("=" * 70)
    print("  PI 5 ORB BENCHMARK — ROI-CONSTRAINED [KCF-style]")
    print("=" * 70)
    print(f"  Run ID     : {run_id}")
    print(f"  Experiment : {cfg.get('run_meta', {}).get('experiment_name', 'unnamed')}")
    print(f"  Run time   : {run_dt.strftime('%Y-%m-%d %H:%M:%S')}\n")

    save_code_snapshots(run_id, run_dt, cfg)
    print()

    paths = cfg['paths']
    det   = cfg['detection']
    proc  = cfg['processing']
    disp  = cfg['display']

    VIDEO_PATH            = paths['video_path']
    REF_PATH              = paths['ref_path']
    OUTPUT_FOLDER         = paths['output_folder']
    LOG_FOLDER            = paths.get('log_folder', 'run_logs')
    TEMPLATE_THRESHOLD    = det['template_threshold']
    ORB_CONFIRM_THRESHOLD = det['orb_confirm_threshold']
    ORB_RATIO_TEST        = det['orb_ratio_test']
    ORB_FEATURES          = det['orb_features']
    SCALES                = det['scales']
    ZOOM_PAD              = det['zoom_pad']
    ROI_PAD               = det['roi_pad']
    LOST_EXPAND           = det['lost_expand']
    KCF_ENABLED           = det['kcf_enabled']
    FRAME_STEP            = proc['frame_step']
    MAX_WORKERS           = proc['max_workers']
    DISPLAY_SCALE         = disp['display_scale']
    REF_DISPLAY_WIDTH     = disp['ref_display_width']
    LOCK_COLOR            = tuple(disp['lock_color'])
    SEARCH_COLOR          = tuple(disp['search_color'])

    if not Path(REF_PATH).is_file():
        print(f"ERROR: ref image not found -> {REF_PATH}"); sys.exit(1)

    ref_bgr  = cv2.imread(REF_PATH)
    ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    ref_h, ref_w = ref_gray.shape
    orb_ref = cv2.ORB_create(nfeatures=ORB_FEATURES)
    _, des_ref = orb_ref.detectAndCompute(ref_gray, None)
    if des_ref is None or len(des_ref) == 0:
        print("ERROR: No ORB features in ref"); sys.exit(1)

    scaled_templates = [
        (s, cv2.resize(ref_gray, (int(ref_w * s), int(ref_h * s)))) for s in SCALES
    ]
    ref_small = cv2.resize(ref_bgr, (
        REF_DISPLAY_WIDTH,
        int(REF_DISPLAY_WIDTH * ref_bgr.shape[0] / ref_bgr.shape[1])
    ))
    print(f"  Reference  : {ref_w}x{ref_h}  |  {len(des_ref)} ORB features")

    if not Path(VIDEO_PATH).is_file():
        print(f"ERROR: video not found -> {VIDEO_PATH}"); sys.exit(1)

    cap            = cv2.VideoCapture(VIDEO_PATH)
    video_fps      = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_duration = total_frames / video_fps
    print(f"  Video      : {total_frames} frames @ {video_fps:.2f} fps  ({video_duration:.2f}s)")
    print(f"  Processing : 1/{FRAME_STEP} frames  |  {MAX_WORKERS} workers")
    print(f"  ROI mode   : pad={ROI_PAD}px  lost_expand={LOST_EXPAND}  kcf={KCF_ENABLED}\n")

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    os.makedirs(LOG_FOLDER,    exist_ok=True)

    # ── Read all frames ──────────────────────────────────────────────────────
    print("  Reading frames...")
    all_frames = []
    frame_idx  = 0
    while True:
        t0 = time.perf_counter()
        ret, bgr = cap.read()
        decode_ms = (time.perf_counter() - t0) * 1000
        if not ret: break
        frame_idx += 1
        if frame_idx % FRAME_STEP != 0: continue
        t1 = time.perf_counter()
        gray    = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray_ms = (time.perf_counter() - t1) * 1000
        all_frames.append((frame_idx, bgr.copy(), gray, decode_ms, gray_ms))
    cap.release()

    processed   = len(all_frames)
    bgr_map     = {f[0]: f[1] for f in all_frames}
    frame_shape = all_frames[0][2].shape if all_frames else (1080, 1920)
    print(f"  Frames to process : {processed}\n")

    # ── Build search regions using tracking state machine ───────────────────
    # This is the key change: we decide search_region per frame BEFORE
    # dispatching to workers. Workers still do the same template+ORB — just
    # on a smaller patch when locked.
    #
    # We use a sequential pre-pass with KCF to predict ROI centers.
    # KCF runs on full BGRframes (cheap), template+ORB run on the crop (fast).

    print("  Computing search regions (tracking state machine)...")
    track  = TrackContext()
    search_regions = {}  # frame_idx -> search_region or None

    # Initialize KCF once per lock acquisition
    def new_kcf_tracker(bgr_frame, bbox_xywh):
        tracker = cv2.TrackerKCF_create()
        tracker.init(bgr_frame, bbox_xywh)
        return tracker

    # We need to do this sequentially since each frame's region depends on
    # the previous frame's result. We'll run a fast KCF-only pre-pass,
    # then the expensive template+ORB in parallel using those regions.

    # For the pre-pass we use the BGRframes already in memory.
    # KCF update is ~1ms so this adds negligible overhead.

    # NOTE: On first pass we don't have results yet, so we bootstrap:
    # frame order is sequential, we assign regions based on last CONFIRMED result.
    # This is a two-pass approach:
    #   Pass 1: run everything sequentially with ROI logic (fast enough for region assignment)
    #   Pass 2: parallel execution using assigned regions

    # Actually simpler: just assign regions sequentially as we go,
    # using results from previous frame. Worker results come back async
    # so we do the region assignment in a sequential loop with futures.

    print("  Running ROI-constrained parallel benchmark...")
    timings     = []
    results_map = {}

    wall_start = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=MAX_WORKERS,
        initializer=init_worker,
        initargs=(TEMPLATE_THRESHOLD, ORB_CONFIRM_THRESHOLD,
                  ORB_RATIO_TEST, ORB_FEATURES, ZOOM_PAD)
    ) as executor:

        # Submit frames one at a time so we can use previous result
        # to decide next frame's search region.
        # This is sequential submission but parallel execution of the heavy work.

        pending = {}   # future -> (fidx, dec_ms, g_ms, search_mode_str)

        for i, (fidx, bgr, gray, dec_ms, g_ms) in enumerate(all_frames):

            # ── decide search region for this frame ──────────────────────────
            search_region   = None
            search_mode_str = "FULL"

            if track.state == TrackState.LOCKED:
                if KCF_ENABLED and track.kcf_tracker is not None:
                    # Update KCF with current BGR frame
                    ok, kcf_box = track.kcf_tracker.update(bgr)
                    if ok:
                        track.kcf_bbox = kcf_box
                        search_region  = kcf_bbox_to_search_region(
                            kcf_box, ROI_PAD, frame_shape)
                        search_mode_str = "ROI"
                    else:
                        # KCF lost — fall back to last bbox with pad
                        track.state = TrackState.LOST
                        track.lost_count = 0
                        track.kcf_tracker = None
                else:
                    # KCF disabled, use last bbox directly
                    if track.last_bbox is not None:
                        search_region = bbox_to_search_region(
                            track.last_bbox, ROI_PAD, frame_shape)
                        search_mode_str = "ROI"

            if track.state == TrackState.LOST:
                expand = ROI_PAD * (1 + track.lost_count)
                if track.last_bbox is not None and track.lost_count < LOST_EXPAND:
                    search_region = bbox_to_search_region(
                        track.last_bbox, expand, frame_shape)
                    search_mode_str = "ROI_EXPAND"
                    track.lost_count += 1
                else:
                    # give up, full frame
                    search_region   = None
                    search_mode_str = "FULL"
                    track.state     = TrackState.SEARCHING

            # Submit to worker pool
            fut = executor.submit(
                process_frame_bench,
                gray, ref_gray, des_ref, scaled_templates,
                fidx, search_region
            )
            pending[fut] = (fidx, dec_ms, g_ms, search_mode_str)

            # ── collect completed futures and update tracking state ──────────
            # Drain completed futures so we can update state for next frame
            done_futs = [f for f in list(pending.keys()) if f.done()]
            for f in done_futs:
                pfidx, pdec, pg, pmode = pending.pop(f)
                try:
                    _, result, tmpl_ms, orb_ms = f.result()
                    total_ms = pdec + pg + tmpl_ms + orb_ms
                    t = FrameTiming(
                        frame_idx=pfidx, decode_ms=pdec, grayscale_ms=pg,
                        template_ms=tmpl_ms, orb_ms=orb_ms, total_ms=total_ms,
                        template_score=result['best_score'],
                        orb_matches=result['orb_matches'],
                        confirmed=result['confirmed'],
                        search_mode=pmode,
                    )
                    timings.append(t)
                    results_map[pfidx] = result

                    # Update tracking state based on result
                    if result['confirmed'] and result['roi_rect'] is not None:
                        rx1, ry1, rx2, ry2 = result['roi_rect']
                        track.last_bbox   = (rx1, ry1, rx2, ry2)
                        track.last_center = ((rx1+rx2)//2, (ry1+ry2)//2)
                        track.lost_count  = 0

                        if track.state != TrackState.LOCKED:
                            track.state = TrackState.LOCKED
                            # Init KCF on the BGR frame of this confirmed detection
                            if KCF_ENABLED and pfidx in bgr_map:
                                kcf_bbox = roi_rect_to_kcf_bbox(result['roi_rect'])
                                try:
                                    track.kcf_tracker = new_kcf_tracker(
                                        bgr_map[pfidx], kcf_bbox)
                                    print(f"  [KCF] Tracker initialized at frame {pfidx}")
                                except Exception as e:
                                    print(f"  [KCF] Init failed: {e}")
                                    track.kcf_tracker = None
                    else:
                        if track.state == TrackState.LOCKED:
                            track.state      = TrackState.LOST
                            track.lost_count = 0
                            track.kcf_tracker = None

                except Exception as e:
                    print(f"\n  Frame {pfidx} error: {e}")

            if (i + 1) % 20 == 0:
                print(f"    {i+1}/{processed} submitted  "
                      f"state={track.state.name}...", end="\r")

        # Drain remaining futures
        for f, (pfidx, pdec, pg, pmode) in pending.items():
            try:
                _, result, tmpl_ms, orb_ms = f.result()
                total_ms = pdec + pg + tmpl_ms + orb_ms
                t = FrameTiming(
                    frame_idx=pfidx, decode_ms=pdec, grayscale_ms=pg,
                    template_ms=tmpl_ms, orb_ms=orb_ms, total_ms=total_ms,
                    template_score=result['best_score'],
                    orb_matches=result['orb_matches'],
                    confirmed=result['confirmed'],
                    search_mode=pmode,
                )
                timings.append(t)
                results_map[pfidx] = result
            except Exception as e:
                print(f"\n  Frame {pfidx} error: {e}")

    total_wall = time.perf_counter() - wall_start
    print(f"\n  Done in {total_wall:.2f}s\n")

    # ── Save lock screenshots (identical to baseline) ────────────────────────
    out_dir           = os.path.abspath(OUTPUT_FOLDER)
    lock_count        = 0
    lock_paths        = []
    confirmed_timings = []

    print(f"  Saving screenshots to: {out_dir}")
    for t in sorted(timings, key=lambda x: x.frame_idx):
        if not t.confirmed: continue
        if t.frame_idx not in results_map or t.frame_idx not in bgr_map: continue
        result = results_map[t.frame_idx]
        if result['roi_rect'] is None: continue

        display = bgr_map[t.frame_idx].copy()
        rx1, ry1, rx2, ry2 = result['roi_rect']
        cv2.rectangle(display, (rx1, ry1), (rx2, ry2), LOCK_COLOR, 3)

        # draw search mode indicator
        mode_color = (0, 255, 255) if t.search_mode == "ROI" else (0, 165, 255)
        cv2.putText(display, f"[{t.search_mode}]",
                    (rx1, ry1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, mode_color, 2)

        rh, rw = ref_small.shape[:2]
        xoff   = display.shape[1] - rw - 10
        display[10:10 + rh, xoff:xoff + rw] = ref_small
        cv2.putText(display,
                    f"[{run_id}] Frame {t.frame_idx}  "
                    f"Score:{t.template_score:.2f}  Matches:{t.orb_matches}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(display,
                    f"tmpl:{t.template_ms:.1f}ms  orb:{t.orb_ms:.1f}ms  "
                    f"total:{t.total_ms:.1f}ms  mode:{t.search_mode}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        fname = os.path.join(out_dir, f"{run_id}_frame{t.frame_idx:04d}_lock.png")
        if cv2.imwrite(fname, display):
            lock_count += 1
            lock_paths.append(fname)
            confirmed_timings.append(t)
            print(f"  [Frame {t.frame_idx}] Lock saved -> {fname}")
        else:
            print(f"  ERROR: imwrite failed for frame {t.frame_idx}")
    print(f"\n  {lock_count} screenshots saved\n")

    # ── Reports ──────────────────────────────────────────────────────────────
    timings.sort(key=lambda t: t.frame_idx)
    report_text = build_report_text(
        cfg, timings, total_wall, total_frames, processed,
        video_fps, video_duration, run_dt, lock_count, run_id
    )
    print(report_text)

    print("  Generating unified PDF report...")
    pdf_path = generate_unified_pdf(
        run_id=run_id, run_dt=run_dt, cfg=cfg,
        ref_path=REF_PATH, lock_paths=lock_paths,
        timings_confirmed=confirmed_timings,
        report_text=report_text,
        log_folder=LOG_FOLDER,
    )
    if pdf_path:
        print(f"  PDF report -> {pdf_path}\n")

    # ── Live playback (identical to baseline) ────────────────────────────────
    print("Starting live playback -- Q to quit, SPACE to pause.\n")
    os.environ.setdefault("DISPLAY", ":1")
    cv2.namedWindow("MISSILE LOCK BENCHMARK", cv2.WINDOW_NORMAL)

    frame_delay = 1.0 / video_fps
    timing_map  = {t.frame_idx: t for t in timings}
    cap2        = cv2.VideoCapture(VIDEO_PATH)
    fidx        = 0
    prev_wall2  = None

    while True:
        ret, bgr = cap2.read()
        if not ret: break
        fidx += 1

        now = time.time()
        if prev_wall2 is not None:
            gap = frame_delay - (now - prev_wall2)
            if gap > 0: time.sleep(gap)
        prev_wall2 = time.time()

        if fidx in results_map:
            result  = results_map[fidx]
            display = bgr.copy()
            t       = timing_map.get(fidx)
            if result['roi_rect'] is not None:
                rx1, ry1, rx2, ry2 = result['roi_rect']
                color = (LOCK_COLOR if result['orb_matches'] >= ORB_CONFIRM_THRESHOLD
                         else SEARCH_COLOR)
                cv2.rectangle(display, (rx1, ry1), (rx2, ry2), color, 3)
            rh, rw = ref_small.shape[:2]
            xoff   = display.shape[1] - rw - 10
            display[10:10 + rh, xoff:xoff + rw] = ref_small
            cv2.putText(display,
                        f"[{run_id}] Frame {fidx}/{total_frames}  "
                        f"Score:{result['best_score']:.2f}  "
                        f"Matches:{result['orb_matches']}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            if t:
                mode_str = t.search_mode
                cv2.putText(display,
                            f"tmpl:{t.template_ms:.1f}ms  orb:{t.orb_ms:.1f}ms  "
                            f"STEP:{FRAME_STEP}  [{mode_str}]",
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            display = np.zeros_like(bgr)
            h, w    = display.shape[:2]
            cv2.putText(display, "FRAME SKIPPED", (w // 2 - 140, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (70, 70, 70), 2)
            cv2.putText(display, f"Frame {fidx}/{total_frames}  1-in-{FRAME_STEP}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 2)

        small = cv2.resize(display, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)
        cv2.imshow("MISSILE LOCK BENCHMARK", small)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        if key == ord(' '): cv2.waitKey(0)

    cap2.release()
    cv2.destroyAllWindows()
    print("Playback finished.")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
