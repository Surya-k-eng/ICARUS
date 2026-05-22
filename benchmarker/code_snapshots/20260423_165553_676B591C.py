######################################################################
# RUN ID      : 20260423_165553_676B591C
# DATETIME    : 2026-04-23 16:55:53
# EXPERIMENT  : pi5_orb_baseline
# SOURCE FILE : /home/admin/Desktop/cam/Benchmarker/test_cpu.py
######################################################################

#!/usr/bin/env python3
"""
PI 5 ORB DETECTION BENCHMARK — EDGE + PHASE CORRELATION
========================================================
CHANGES FROM orb_bench_roi.py:

  FULL frame search (SEARCHING state):
    OLD: TM_CCOEFF_NORMED on raw grayscale pixels
    NEW: TM_CCOEFF_NORMED on Canny edge images
    WHY: Edge matching is lighting-invariant. Background noise scores drop from
         ~0.44 to ~0.1–0.2, real target scores stay high → earlier, cleaner lock.
    COST: +2–4ms for Canny on full frame. Worth it.

  ROI locked search (LOCKED state):
    OLD: KCF tracker predicts center → ROI crop → pixel template match
    NEW: Phase correlation on ROI patch → sub-pixel translation → new center
    WHY: Phase correlation compares directly against ref each frame, can't drift.
         KCF is a learned appearance model that drifts on fast lateral motion.
         Phase correlation is also slightly faster (~0.5ms vs ~1ms for KCF update).
    COST: Neutral. phaseCorrelate on 240×240 patch ≈ 0.5ms.
    NOTE: ORB still confirms the lock — phase correlation only predicts center.

  Config additions (detection block):
    canny_low        : Canny lower threshold (default 50)
    canny_high       : Canny upper threshold (default 150)
    phase_min_resp   : Minimum phaseCorrelate response to trust prediction (default 0.02)

STATES (unchanged):
  SEARCHING   : no lock yet         → Canny edge full-frame template match
  LOCKED      : confirmed lock      → Phase correlation ROI center prediction + ORB confirm
  LOST        : track miss          → expanding ROI edge match, then full fallback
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
from dataclasses import dataclass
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
    SEARCHING = auto()
    LOCKED    = auto()
    LOST      = auto()

@dataclass
class TrackContext:
    state:        TrackState = TrackState.SEARCHING
    last_bbox:    tuple      = None   # (x1, y1, x2, y2) of last confirmed detection
    lost_count:   int        = 0
    # Phase correlation: store the ref patch (float32) cropped at first lock
    # Used every LOCKED frame to predict new center via phaseCorrelate
    phase_ref:    object     = None   # np.ndarray float32 or None
    phase_center: tuple      = None   # (cx, cy) center of last confirmed bbox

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
        print(f"  [SNAPSHOT] WARNING: Could not read source: {e}")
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
    print(f"  [SNAPSHOT] Saved -> {snap_path}")

    with open(MASTER_FILE, 'a') as f:
        f.write(f"\n\n{'='*70}\n{header}{source}")
    print(f"  [SNAPSHOT] Appended -> {os.path.abspath(MASTER_FILE)}")

# ──────────────────────────── LOAD CONFIG ───────────────────────────────────
DEFAULT_ROI_CFG = {
    "roi_pad":       120,
    "lost_expand":   3,
    "canny_low":     50,
    "canny_high":    150,
    "phase_min_resp": 0.02,   # below this phaseCorrelate response, fall back to last bbox
}

def load_config(path: str) -> dict:
    if not Path(path).is_file():
        print(f"ERROR: config not found -> {path}"); sys.exit(1)
    with open(path) as f:
        cfg = json.load(f)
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

# ──────────────────────────── CORE DETECTION ────────────────────────────────
def process_frame(frame_gray, ref_gray, des_ref,
                  scaled_edge_templates,   # pre-computed Canny edge templates
                  frame_idx, search_region, phase_ref, phase_center,
                  template_threshold, orb_confirm_threshold,
                  orb_ratio_test, orb_features, zoom_pad,
                  canny_low, canny_high, phase_min_resp, roi_pad):
    """
    Two distinct matching paths depending on search_region:

    FULL (search_region is None):
        Canny edges on full frame → TM_CCOEFF_NORMED on edge images.
        Lighting-invariant. Background scores much lower than pixel matching.

    ROI (search_region is not None, phase_ref is set):
        Phase correlation on the ROI patch to predict sub-pixel translation
        of the target from the reference. Drift-free — always compares against
        original ref patch, never updates. Then ORB confirms inside the
        predicted bbox as usual.
    """
    ref_h, ref_w = ref_gray.shape
    fh, fw       = frame_gray.shape

    best_score, best_pt, best_scale = 0.0, None, 1.0
    t0 = time.perf_counter()

    if search_region is None:
        # ── FULL frame: Canny edge template matching ─────────────────────────
        frame_edges = cv2.Canny(frame_gray, canny_low, canny_high)
        for scale, edge_tmpl in scaled_edge_templates:
            th, tw = edge_tmpl.shape
            if frame_edges.shape[0] < th or frame_edges.shape[1] < tw:
                continue
            res = cv2.matchTemplate(frame_edges, edge_tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val > best_score:
                best_score, best_pt, best_scale = max_val, max_loc, scale
        search_mode = "FULL"
        offset = (0, 0)

    else:
        # ── ROI: phase correlation center prediction ──────────────────────────
        sr_x1, sr_y1, sr_x2, sr_y2 = search_region
        sr_x1 = max(0, sr_x1); sr_y1 = max(0, sr_y1)
        sr_x2 = min(fw, sr_x2); sr_y2 = min(fh, sr_y2)
        roi_patch = frame_gray[sr_y1:sr_y2, sr_x1:sr_x2]
        offset    = (sr_x1, sr_y1)
        search_mode = "ROI"

        if (phase_ref is not None and
                roi_patch.shape[0] >= phase_ref.shape[0] and
                roi_patch.shape[1] >= phase_ref.shape[1]):

            # Resize ROI patch to match phase_ref size for phaseCorrelate
            patch_resized = cv2.resize(
                roi_patch, (phase_ref.shape[1], phase_ref.shape[0]))
            patch_f = np.float32(patch_resized)

            (dx, dy), response = cv2.phaseCorrelate(phase_ref, patch_f)

            if response >= phase_min_resp:
                # dx,dy is how much the target moved inside the patch
                # Convert back: predicted center in full-frame coords
                pcx, pcy = phase_center
                pred_cx = int(pcx + dx)
                pred_cy = int(pcy + dy)
                pred_cx = max(ref_w // 2, min(fw - ref_w // 2, pred_cx))
                pred_cy = max(ref_h // 2, min(fh - ref_h // 2, pred_cy))

                # Synthesize best_pt and score from phase prediction
                best_pt    = (pred_cx - ref_w // 2, pred_cy - ref_h // 2)
                best_scale = 1.0
                best_score = min(0.99, 0.5 + response * 10)  # map response → plausible score
            else:
                # Weak response — fall back to edge match on ROI crop
                roi_edges = cv2.Canny(roi_patch, canny_low, canny_high)
                for scale, edge_tmpl in scaled_edge_templates:
                    th, tw = edge_tmpl.shape
                    if roi_edges.shape[0] < th or roi_edges.shape[1] < tw:
                        continue
                    res = cv2.matchTemplate(roi_edges, edge_tmpl, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, max_loc = cv2.minMaxLoc(res)
                    if max_val > best_score:
                        best_score, best_pt, best_scale = max_val, max_loc, scale
                if best_pt is not None:
                    best_pt = (best_pt[0] + offset[0], best_pt[1] + offset[1])
        else:
            # phase_ref not ready yet — edge match on ROI
            roi_edges = cv2.Canny(roi_patch, canny_low, canny_high)
            for scale, edge_tmpl in scaled_edge_templates:
                th, tw = edge_tmpl.shape
                if roi_edges.shape[0] < th or roi_edges.shape[1] < tw:
                    continue
                res = cv2.matchTemplate(roi_edges, edge_tmpl, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if max_val > best_score:
                    best_score, best_pt, best_scale = max_val, max_loc, scale
            if best_pt is not None:
                best_pt = (best_pt[0] + offset[0], best_pt[1] + offset[1])

        # For ROI path with phase prediction, best_pt is already full-frame
        # For edge fallback paths, translation was applied above

    template_ms = (time.perf_counter() - t0) * 1000

    # ── ORB confirmation (identical in all paths) ────────────────────────────
    orb_matches, roi_rect = 0, None
    t1 = time.perf_counter()

    if best_score > template_threshold and best_pt is not None:
        x, y = best_pt
        sw   = int(ref_w * best_scale)
        sh   = int(ref_h * best_scale)
        rx1  = max(0, x - zoom_pad)
        ry1  = max(0, y - zoom_pad)
        rx2  = min(fw, x + sw + zoom_pad)
        ry2  = min(fh, y + sh + zoom_pad)
        roi  = frame_gray[ry1:ry2, rx1:rx2]
        roi_rect = (rx1, ry1, rx2, ry2)

        orb = cv2.ORB_create(nfeatures=orb_features)
        _, des_roi = orb.detectAndCompute(roi, None)
        if des_roi is not None and len(des_roi) > 0:
            bf      = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            matches = bf.knnMatch(des_ref, des_roi, k=2)
            for pair in matches:
                if len(pair) == 2:
                    m, n = pair
                    if m.distance < orb_ratio_test * n.distance:
                        orb_matches += 1

    orb_ms = (time.perf_counter() - t1) * 1000
    return {
        'best_score':  best_score,
        'orb_matches': orb_matches,
        'confirmed':   orb_matches >= orb_confirm_threshold,
        'roi_rect':    roi_rect,
        'search_mode': search_mode,
    }, template_ms, orb_ms

# ──────────────────────────── ROI / PHASE HELPERS ───────────────────────────
def bbox_to_search_region(bbox, pad, fh, fw):
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) // 2; cy = (y1 + y2) // 2
    return (max(0, cx-pad), max(0, cy-pad), min(fw, cx+pad), min(fh, cy+pad))

def build_phase_ref(frame_gray, bbox, roi_pad, fh, fw):
    """
    Crop a square patch of size (2*roi_pad x 2*roi_pad) centred on bbox,
    convert to float32. This becomes the fixed reference for phaseCorrelate.
    Also returns the center (cx, cy) in full-frame coords.
    """
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) // 2; cy = (y1 + y2) // 2
    rx1 = max(0, cx - roi_pad); ry1 = max(0, cy - roi_pad)
    rx2 = min(fw, cx + roi_pad); ry2 = min(fh, cy + roi_pad)
    patch = frame_gray[ry1:ry2, rx1:rx2]
    # Pad to full 2*roi_pad square if clipped at frame edge
    ph, pw = patch.shape
    target = roi_pad * 2
    if ph < target or pw < target:
        padded = np.zeros((target, target), dtype=np.uint8)
        padded[:ph, :pw] = patch
        patch = padded
    return np.float32(patch), (cx, cy)

# ──────────────────────────── TEXT REPORT ───────────────────────────────────
def build_report_text(cfg, timings, total_wall, total_frames, processed_frames,
                      video_fps, video_duration, run_dt, lock_count, run_id) -> str:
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
    roi_frames  = [t for t in timings if "ROI" in t.search_mode]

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
    p(f"  canny_low            : {det['canny_low']}")
    p(f"  canny_high           : {det['canny_high']}")
    p(f"  phase_min_resp       : {det['phase_min_resp']}")
    p(f"  frame_step           : {proc['frame_step']}")
    p(f"  max_workers          : {proc['max_workers']}  (unused — sequential pipeline)")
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
    p(f"\n  STATE TRANSITIONS\n{sep2}")
    prev_mode = None
    transitions = []
    for t in timings:
        mode = t.search_mode
        if mode != prev_mode:
            transitions.append((t.frame_idx, mode))
            prev_mode = mode
    for fidx, mode in transitions[:20]:   # show first 20 transitions
        p(f"  Frame {fidx:5d} -> {mode}")
    if len(transitions) > 20:
        p(f"  ... ({len(transitions)-20} more transitions)")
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
        print("  [PDF] pip install reportlab --break-system-packages")
        return None

    exp_name = cfg.get('run_meta', {}).get('experiment_name', 'unnamed')
    pdf_path = os.path.join(log_folder, f"{run_id}_{exp_name}_report.pdf")
    PAGE_W, PAGE_H = A4
    MARGIN   = 1.8 * cm
    usable_w = PAGE_W - 2 * MARGIN

    doc = SimpleDocTemplate(pdf_path, pagesize=A4,
                            leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=MARGIN,  bottomMargin=MARGIN)

    styles = getSampleStyleSheet()
    C_DARK, C_RED, C_GREY, C_LGREY = '#1a1a2e', '#c0392b', '#555555', '#666666'
    s_title = ParagraphStyle('T', parent=styles['Title'],    fontSize=17, spaceAfter=4,   textColor=colors.HexColor(C_DARK))
    s_runid = ParagraphStyle('R', parent=styles['Normal'],   fontSize=8,  fontName='Courier', textColor=colors.HexColor(C_GREY))
    s_sec   = ParagraphStyle('S', parent=styles['Heading2'], fontSize=11, spaceBefore=10, spaceAfter=4, textColor=colors.HexColor(C_RED))
    s_cap   = ParagraphStyle('C', parent=styles['Normal'],   fontSize=8,  alignment=TA_CENTER, textColor=colors.HexColor(C_LGREY))
    s_lbl   = ParagraphStyle('L', parent=styles['Normal'],   fontSize=7,  leading=9, alignment=TA_CENTER, textColor=colors.HexColor('#333333'))
    s_mono  = ParagraphStyle('M', parent=styles['Code'],     fontSize=6.5,leading=9, fontName='Courier',
                              textColor=colors.HexColor(C_DARK), backColor=colors.HexColor('#f8f8f8'),
                              leftIndent=4, rightIndent=4, spaceBefore=2, spaceAfter=2)

    det, proc = cfg['detection'], cfg['processing']
    tmp_files = []

    def make_tmp_jpg(src, max_w, max_h):
        img = cv2.imread(src)
        if img is None: return None
        h, w  = img.shape[:2]
        scale = min(max_w/w, max_h/h, 1.0)
        tmp   = src + "_tmppdf.jpg"
        cv2.imwrite(tmp, cv2.resize(img, (int(w*scale), int(h*scale))),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        tmp_files.append(tmp)
        return tmp

    story = []

    # ── Page 1: header + config + seed ──────────────────────────────────────
    story.append(Paragraph("MISSILE LOCK BENCHMARK  [ROI-CONSTRAINED]", s_title))
    story.append(Paragraph(f"Run ID: {run_id}", s_runid))
    story.append(Paragraph(f"Experiment: {exp_name}   |   {run_dt.strftime('%Y-%m-%d %H:%M:%S')}", s_runid))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor(C_RED), spaceAfter=8))
    story.append(Paragraph("Run Configuration", s_sec))

    tdata = [["Parameter","Value"],
             ["template_threshold", str(det['template_threshold'])],
             ["orb_confirm_thresh", str(det['orb_confirm_threshold'])],
             ["orb_ratio_test",     str(det['orb_ratio_test'])],
             ["orb_features",       str(det['orb_features'])],
             ["scales",             str(det['scales'])],
             ["zoom_pad",           str(det['zoom_pad'])],
             ["roi_pad",            str(det['roi_pad'])],
             ["lost_expand",        str(det['lost_expand'])],
             ["canny_low",          str(det['canny_low'])],
             ["canny_high",         str(det['canny_high'])],
             ["phase_min_resp",     str(det['phase_min_resp'])],
             ["frame_step",         str(proc['frame_step'])],
             ["max_workers",        str(proc['max_workers'])]]
    ct = Table(tdata, colWidths=[6*cm, 9*cm])
    ct.setStyle(TableStyle([
        ('BACKGROUND',     (0,0),(-1,0),  colors.HexColor(C_DARK)),
        ('TEXTCOLOR',      (0,0),(-1,0),  colors.white),
        ('FONTNAME',       (0,0),(-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',       (0,0),(-1,-1), 8),
        ('ROWBACKGROUNDS', (0,1),(-1,-1), [colors.HexColor('#f5f5f5'), colors.white]),
        ('GRID',           (0,0),(-1,-1), 0.4, colors.HexColor('#cccccc')),
        ('LEFTPADDING',    (0,0),(-1,-1), 6), ('RIGHTPADDING', (0,0),(-1,-1), 6),
        ('TOPPADDING',     (0,0),(-1,-1), 3), ('BOTTOMPADDING',(0,0),(-1,-1), 3),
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
        ri = Image(seed_tmp, width=w_pt, height=w_pt*sh/sw)
        ri.hAlign = 'CENTER'
        story.append(ri)
        story.append(Spacer(1, 4))
        story.append(Paragraph(f"Path: {ref_path}", s_cap))

    # ── Page 2: performance report ───────────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("Performance Analysis Report", s_title))
    story.append(Paragraph(f"Run ID: {run_id}", s_runid))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor(C_RED), spaceAfter=10))
    story.append(Preformatted(report_text, s_mono))

    # ── Page 3+: lock collage ────────────────────────────────────────────────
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
        CELL_W = (usable_w - (COLS-1)*3) / COLS
        CELL_H = CELL_W * 0.5625
        t_lookup = {t.frame_idx: t for t in timings_confirmed}
        grid_rows, imgs_row, lbls_row = [], [], []
        for i, lp in enumerate(sorted(lock_paths)):
            fidx, score, matches = 0, 0.0, 0
            try:
                fidx = int(os.path.basename(lp).split('_frame')[1].split('_')[0])
                t    = t_lookup.get(fidx)
                if t: score, matches = t.template_score, t.orb_matches
            except Exception: pass
            tmp = make_tmp_jpg(lp, int(CELL_W*3.8), int(CELL_H*3.8))
            if tmp is None: continue
            imgs_row.append(Image(tmp, width=CELL_W, height=CELL_H))
            lbls_row.append(Paragraph(f"Frame {fidx}<br/>Score:{score:.3f}  M:{matches}", s_lbl))
            if len(imgs_row) == COLS or i == n-1:
                while len(imgs_row) < COLS:
                    imgs_row.append(Paragraph("", styles['Normal']))
                    lbls_row.append(Paragraph("", styles['Normal']))
                grid_rows.append(imgs_row); grid_rows.append(lbls_row)
                imgs_row, lbls_row = [], []
        if grid_rows:
            gt = Table(grid_rows, colWidths=[CELL_W]*COLS, hAlign='CENTER')
            gt.setStyle(TableStyle([
                ('ALIGN',         (0,0),(-1,-1),'CENTER'),
                ('VALIGN',        (0,0),(-1,-1),'MIDDLE'),
                ('TOPPADDING',    (0,0),(-1,-1), 4),
                ('BOTTOMPADDING', (0,0),(-1,-1), 2),
                ('LEFTPADDING',   (0,0),(-1,-1), 3),
                ('RIGHTPADDING',  (0,0),(-1,-1), 3),
                ('ROWBACKGROUNDS',(0,0),(-1,-1), [colors.HexColor('#f9f9f9'), colors.white]),
                ('BOX',           (0,0),(-1,-1), 0.3, colors.HexColor('#dddddd')),
            ]))
            story.append(gt)

    doc.build(story)
    for tmp in tmp_files:
        try: os.remove(tmp)
        except Exception: pass

    print(f"  [PDF] Unified report -> {pdf_path}")
    return pdf_path

# ──────────────────────────── MAIN ──────────────────────────────────────────
def main():
    cfg    = load_config(CONFIG_PATH)
    run_dt = datetime.now()
    run_id = make_run_id(run_dt)

    print("=" * 70)
    print("  PI 5 ORB BENCHMARK — ROI-CONSTRAINED [sequential state machine]")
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
    CANNY_LOW             = det['canny_low']
    CANNY_HIGH            = det['canny_high']
    PHASE_MIN_RESP        = det['phase_min_resp']
    FRAME_STEP            = proc['frame_step']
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
        print("ERROR: No ORB features in ref image"); sys.exit(1)

    # Pre-compute Canny edge templates once at startup
    ref_edges = cv2.Canny(ref_gray, CANNY_LOW, CANNY_HIGH)
    scaled_edge_templates = [
        (s, cv2.Canny(
            cv2.resize(ref_gray, (int(ref_w * s), int(ref_h * s))),
            CANNY_LOW, CANNY_HIGH))
        for s in SCALES
    ]
    print(f"  Reference  : {ref_w}x{ref_h}  |  {len(des_ref)} ORB features  "
          f"|  {len(scaled_edge_templates)} edge scales")
    ref_small = cv2.resize(ref_bgr, (
        REF_DISPLAY_WIDTH,
        int(REF_DISPLAY_WIDTH * ref_bgr.shape[0] / ref_bgr.shape[1])
    ))

    if not Path(VIDEO_PATH).is_file():
        print(f"ERROR: video not found -> {VIDEO_PATH}"); sys.exit(1)

    cap            = cv2.VideoCapture(VIDEO_PATH)
    video_fps      = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_duration = total_frames / video_fps
    print(f"  Video      : {total_frames} frames @ {video_fps:.2f} fps  ({video_duration:.2f}s)")
    print(f"  Processing : 1/{FRAME_STEP} frames")
    print(f"  ROI mode   : pad={ROI_PAD}px  lost_expand={LOST_EXPAND}  "
          f"canny={CANNY_LOW}/{CANNY_HIGH}  phase_min={PHASE_MIN_RESP}\n")

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    os.makedirs(LOG_FOLDER,    exist_ok=True)

    # ── Main sequential processing loop ─────────────────────────────────────
    # THE FIX: one frame at a time. detect → update state → next frame.
    # No futures, no async drain — state is always current.

    timings     = []
    results_map = {}
    bgr_map     = {}
    track       = TrackContext()

    print("  Processing frames (sequential ROI state machine)...")
    wall_start = time.perf_counter()
    frame_idx  = 0
    processed  = 0

    while True:
        t0 = time.perf_counter()
        ret, bgr = cap.read()
        decode_ms = (time.perf_counter() - t0) * 1000
        if not ret:
            break
        frame_idx += 1
        if frame_idx % FRAME_STEP != 0:
            continue

        t1 = time.perf_counter()
        gray    = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray_ms = (time.perf_counter() - t1) * 1000
        fh, fw  = gray.shape

        # ── Step 1: decide search region from current track state ────────────
        search_region   = None
        search_mode_str = "FULL"

        if track.state == TrackState.LOCKED:
            if track.last_bbox is not None:
                search_region   = bbox_to_search_region(track.last_bbox, ROI_PAD, fh, fw)
                search_mode_str = "ROI"

        if track.state == TrackState.LOST:
            expand = ROI_PAD * (1 + track.lost_count)
            if track.last_bbox is not None and track.lost_count < LOST_EXPAND:
                search_region   = bbox_to_search_region(track.last_bbox, expand, fh, fw)
                search_mode_str = "ROI_EXPAND"
                track.lost_count += 1
            else:
                search_region   = None
                search_mode_str = "FULL"
                track.state     = TrackState.SEARCHING

        # ── Step 2: run detection ────────────────────────────────────────────
        result, tmpl_ms, orb_ms = process_frame(
            gray, ref_gray, des_ref, scaled_edge_templates,
            frame_idx, search_region,
            track.phase_ref, track.phase_center,
            TEMPLATE_THRESHOLD, ORB_CONFIRM_THRESHOLD,
            ORB_RATIO_TEST, ORB_FEATURES, ZOOM_PAD,
            CANNY_LOW, CANNY_HIGH, PHASE_MIN_RESP, ROI_PAD
        )
        result['search_mode'] = search_mode_str

        total_ms = decode_ms + gray_ms + tmpl_ms + orb_ms
        t = FrameTiming(
            frame_idx=frame_idx, decode_ms=decode_ms, grayscale_ms=gray_ms,
            template_ms=tmpl_ms, orb_ms=orb_ms, total_ms=total_ms,
            template_score=result['best_score'],
            orb_matches=result['orb_matches'],
            confirmed=result['confirmed'],
            search_mode=search_mode_str,
        )
        timings.append(t)
        results_map[frame_idx] = result
        bgr_map[frame_idx]     = bgr.copy()
        processed += 1

        # ── Step 3: update tracking state with this frame's result ───────────
        #
        # KEY FIX: Decouple tracker position update from ORB confirmation gate.
        #
        # Old behaviour: phase_center only updated when ORB confirmed (matches>=thresh).
        #   If ORB failed on one frame, phase_center stayed at original lock position.
        #   Next frame's phase correlation compared against wrong center → bad shift →
        #   fell to edge fallback → edge failed on small ROI → ORB got 0 matches →
        #   lock died after 1-2 frames every time.
        #
        # New behaviour:
        #   - ANY frame where template found something above threshold updates
        #     last_bbox and phase_center (tracker follows target regardless of ORB).
        #   - ORB confirmation only gates: confirmed flag, screenshot, lost_count reset,
        #     and initial LOCKED state transition.
        #   - LOST is only triggered when the template itself fails (score < threshold
        #     or roi_rect is None) — not when ORB fails. ORB failure just means
        #     "not confident enough to screenshot" not "target gone".

        roi_rect = result['roi_rect']
        score    = result['best_score']

        if roi_rect is not None and score > TEMPLATE_THRESHOLD:
            rx1, ry1, rx2, ry2 = roi_rect
            cx = (rx1 + rx2) // 2
            cy = (ry1 + ry2) // 2

            # Always update tracker position on any valid detection
            track.last_bbox    = (rx1, ry1, rx2, ry2)
            track.phase_center = (cx, cy)

            if result['confirmed']:
                # ORB confirmed — full lock behaviour
                track.lost_count = 0
                if track.state != TrackState.LOCKED:
                    track.state = TrackState.LOCKED
                    print(f"\n  [LOCK] Acquired frame {frame_idx}  "
                          f"score={score:.3f}  matches={result['orb_matches']}")
                    track.phase_ref, track.phase_center = build_phase_ref(
                        gray, (rx1, ry1, rx2, ry2), ROI_PAD, fh, fw)
                    print(f"  [PHASE] Ref patch built  center={track.phase_center}  "
                          f"size={track.phase_ref.shape}")
            else:
                # Template hit but ORB below threshold — tracker keeps following,
                # but don't reset lost_count (coasting, not confirmed)
                if track.state == TrackState.LOCKED:
                    pass   # stay LOCKED, just not confirmed this frame
        else:
            # Template failed entirely — target genuinely not found
            if track.state == TrackState.LOCKED:
                print(f"\n  [LOST] Lock lost at frame {frame_idx}  score={score:.3f}")
                track.state      = TrackState.LOST
                track.lost_count = 0
                # Keep phase_ref and last_bbox for LOST expansion recovery

        if processed % 10 == 0:
            print(f"    {processed} frames  state={track.state.name}  "
                  f"mode={search_mode_str}  tmpl={tmpl_ms:.1f}ms", end="\r")

    cap.release()
    total_wall = time.perf_counter() - wall_start
    print(f"\n  Done in {total_wall:.2f}s  ({processed} frames)\n")

    # ── Save lock screenshots ────────────────────────────────────────────────
    out_dir           = os.path.abspath(OUTPUT_FOLDER)
    lock_count        = 0
    lock_paths        = []
    confirmed_timings = []

    print(f"  Saving screenshots to: {out_dir}")
    for t in sorted(timings, key=lambda x: x.frame_idx):
        if not t.confirmed: continue
        result = results_map.get(t.frame_idx, {})
        if result.get('roi_rect') is None: continue
        bgr_f = bgr_map.get(t.frame_idx)
        if bgr_f is None: continue

        display = bgr_f.copy()
        rx1, ry1, rx2, ry2 = result['roi_rect']
        cv2.rectangle(display, (rx1, ry1), (rx2, ry2), LOCK_COLOR, 3)

        mode_color = (0, 255, 255) if "ROI" in t.search_mode else (0, 165, 255)
        cv2.putText(display, f"[{t.search_mode}]",
                    (rx1, max(0, ry1-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, mode_color, 2)

        rh, rw = ref_small.shape[:2]
        xoff   = display.shape[1] - rw - 10
        display[10:10+rh, xoff:xoff+rw] = ref_small
        cv2.putText(display,
                    f"[{run_id}] Frame {t.frame_idx}  "
                    f"Score:{t.template_score:.2f}  Matches:{t.orb_matches}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(display,
                    f"tmpl:{t.template_ms:.1f}ms  orb:{t.orb_ms:.1f}ms  "
                    f"total:{t.total_ms:.1f}ms  [{t.search_mode}]",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        fname = os.path.join(out_dir, f"{run_id}_frame{t.frame_idx:04d}_lock.png")
        if cv2.imwrite(fname, display):
            lock_count += 1
            lock_paths.append(fname)
            confirmed_timings.append(t)
        else:
            print(f"  ERROR: imwrite failed frame {t.frame_idx}")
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
        print(f"  PDF -> {pdf_path}\n")

    # ── Live playback ────────────────────────────────────────────────────────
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
            if result.get('roi_rect') is not None:
                rx1, ry1, rx2, ry2 = result['roi_rect']
                color = LOCK_COLOR if result['confirmed'] else SEARCH_COLOR
                cv2.rectangle(display, (rx1, ry1), (rx2, ry2), color, 3)
            rh, rw = ref_small.shape[:2]
            xoff   = display.shape[1] - rw - 10
            display[10:10+rh, xoff:xoff+rw] = ref_small
            cv2.putText(display,
                        f"[{run_id}] Frame {fidx}/{total_frames}  "
                        f"Score:{result['best_score']:.2f}  M:{result['orb_matches']}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            if t:
                cv2.putText(display,
                            f"tmpl:{t.template_ms:.1f}ms  [{t.search_mode}]  "
                            f"STEP:{FRAME_STEP}",
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            display = np.zeros_like(bgr)
            h, w    = display.shape[:2]
            cv2.putText(display, "FRAME SKIPPED", (w//2-140, h//2),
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
