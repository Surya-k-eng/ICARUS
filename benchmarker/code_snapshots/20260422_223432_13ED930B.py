######################################################################
# RUN ID      : 20260422_223432_13ED930B
# DATETIME    : 2026-04-22 22:34:32
# EXPERIMENT  : pi5_orb_baseline
# SOURCE FILE : /home/admin/Desktop/cam/Benchmarker/test_cpu.py
######################################################################

#!/usr/bin/env python3
"""
PI 5 KCF TRACKER BENCHMARK — RESEARCH GRADE
===============================================
- All parameters driven by config.json
- KCF tracker for fast tracking (30-50ms per frame)
- Template matching as fallback when tracking fails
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
import statistics
import uuid

CONFIG_PATH  = "config.json"
THIS_FILE    = os.path.abspath(__file__)
SNAPSHOT_DIR = "code_snapshots"
MASTER_FILE  = "master_snapshots.txt"

# Global config values (initialized in main)
TEMPLATE_THRESHOLD = None
ORB_CONFIRM_THRESHOLD = None
ORB_RATIO_TEST = None
ORB_FEATURES = None
ZOOM_PAD = None

def make_run_id(dt: datetime) -> str:
    return f"{dt.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8].upper()}"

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

def load_config(path: str) -> dict:
    if not Path(path).is_file():
        print(f"ERROR: config not found -> {path}")
        sys.exit(1)
    with open(path) as f:
        cfg = json.load(f)
    print(f"  Config loaded from: {path}\n")
    return cfg

@dataclass
class FrameTiming:
    frame_idx:      int
    decode_ms:      float = 0.0
    grayscale_ms:   float = 0.0
    template_ms:    float = 0.0
    tracker_ms:     float = 0.0
    orb_ms:         float = 0.0
    total_ms:       float = 0.0
    template_score: float = 0.0
    orb_matches:    int   = 0
    confirmed:      bool  = False
    used_tracker:   bool  = True

def template_match_detect(frame_gray, ref_gray, des_ref, scaled_templates):
    """Full template matching detection - used when tracker fails"""
    global TEMPLATE_THRESHOLD, ORB_CONFIRM_THRESHOLD, ORB_RATIO_TEST, ORB_FEATURES, ZOOM_PAD
    
    ref_h, ref_w = ref_gray.shape
    best_score, best_pt, best_scale = 0.0, None, 1.0
    
    t0 = time.perf_counter()
    for scale, tmpl in scaled_templates:
        res = cv2.matchTemplate(frame_gray, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > best_score:
            best_score, best_pt, best_scale = max_val, max_loc, scale
    template_ms = (time.perf_counter() - t0) * 1000
    
    orb_matches, roi_rect = 0, None
    t1 = time.perf_counter()
    
    if best_pt is not None and best_score > TEMPLATE_THRESHOLD:
        x, y = best_pt
        sw   = int(ref_w * best_scale)
        sh   = int(ref_h * best_scale)
        rx1  = max(0, x - ZOOM_PAD)
        ry1  = max(0, y - ZOOM_PAD)
        rx2  = min(frame_gray.shape[1], x + sw + ZOOM_PAD)
        ry2  = min(frame_gray.shape[0], y + sh + ZOOM_PAD)
        roi  = frame_gray[ry1:ry2, rx1:rx2]
        roi_rect = (rx1, ry1, rx2, ry2)
        
        orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
        _, des_roi = orb.detectAndCompute(roi, None)
        if des_roi is not None and len(des_roi) > 0:
            bf      = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            matches = bf.knnMatch(des_ref, des_roi, k=2)
            for pair in matches:
                if len(pair) == 2:
                    m, n = pair
                    if m.distance < ORB_RATIO_TEST * n.distance:
                        orb_matches += 1
    
    orb_ms = (time.perf_counter() - t1) * 1000
    
    return {
        'best_score': best_score,
        'orb_matches': orb_matches,
        'confirmed': orb_matches >= ORB_CONFIRM_THRESHOLD,
        'roi_rect': roi_rect,
        'template_ms': template_ms,
        'orb_ms': orb_ms,
        'used_tracker': False
    }

def orb_verify_roi(frame_gray, roi_rect, des_ref):
    """Verify ROI with ORB matching"""
    global ORB_CONFIRM_THRESHOLD, ORB_RATIO_TEST, ORB_FEATURES
    
    if roi_rect is None:
        return 0, False
    
    rx1, ry1, rx2, ry2 = roi_rect
    if rx2 <= rx1 or ry2 <= ry1:
        return 0, False
    
    rx1 = max(0, rx1)
    ry1 = max(0, ry1)
    rx2 = min(frame_gray.shape[1], rx2)
    ry2 = min(frame_gray.shape[0], ry2)
    
    if rx2 <= rx1 or ry2 <= ry1:
        return 0, False
    
    roi = frame_gray[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        return 0, False
    
    orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
    _, des_roi = orb.detectAndCompute(roi, None)
    
    if des_roi is None or len(des_roi) == 0:
        return 0, False
    
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des_ref, des_roi, k=2)
    
    orb_matches = 0
    for pair in matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ORB_RATIO_TEST * n.distance:
                orb_matches += 1
    
    return orb_matches, orb_matches >= ORB_CONFIRM_THRESHOLD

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
    tmpl_vals    = [t.template_ms   for t in timings if not t.used_tracker]
    tracker_vals = [t.tracker_ms    for t in timings if t.used_tracker]
    orb_vals     = [t.orb_ms        for t in timings]
    total_vals   = [t.total_ms      for t in timings]
    confirmed    = [t for t in timings if t.confirmed]
    scores       = [t.template_score for t in timings if t.template_score > 0]
    matches_list = [t.orb_matches    for t in timings if t.orb_matches    > 0]
    
    tracker_frames = len([t for t in timings if t.used_tracker])
    template_frames = len([t for t in timings if not t.used_tracker])

    eff_fps    = processed_frames / total_wall if total_wall > 0 else 0
    throughput = total_frames     / total_wall if total_wall > 0 else 0

    p(f"\n{sep}")
    p(f"  PI 5 KCF TRACKER BENCHMARK REPORT")
    p(f"{sep}")
    p(f"\n  RUN INFO\n{sep2}")
    p(f"  Run ID        : {run_id}")
    p(f"  Experiment    : {meta.get('experiment_name', 'unnamed')}")
    p(f"  Notes         : {meta.get('notes', '')}")
    p(f"  Run datetime  : {run_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    p(f"\n  CONFIG USED\n{sep2}")
    p(f"  template_threshold   : {det['template_threshold']}")
    p(f"  orb_confirm_thresh   : {det['orb_confirm_threshold']}")
    p(f"  orb_features         : {det['orb_features']}")
    p(f"  scales               : {det['scales']}")
    p(f"  frame_step           : {proc['frame_step']}")
    p(f"\n  TRACKER PERFORMANCE\n{sep2}")
    p(f"  KCF tracked frames   : {tracker_frames} / {processed_frames}  ({100*tracker_frames/processed_frames:.1f}%)")
    p(f"  Template fallback    : {template_frames} / {processed_frames}  ({100*template_frames/processed_frames:.1f}%)")
    p(f"\n  THROUGHPUT\n{sep2}")
    p(f"  Wall time         : {total_wall:.2f}s")
    p(f"  Effective FPS     : {eff_fps:.2f} fps")
    p(f"  Time vs realtime  : {(total_wall/video_duration)*100:.1f}%")
    p(f"\n  PER-OPERATION TIMING\n{sep2}")
    p(f"  Frame decode   : {ms_stats(decode_vals)}")
    p(f"  Grayscale cvt  : {ms_stats(gray_vals)}")
    if tracker_vals:
        p(f"  KCF tracker    : {ms_stats(tracker_vals)}")
    if tmpl_vals:
        p(f"  Template match : {ms_stats(tmpl_vals)}")
    p(f"  ORB verify     : {ms_stats(orb_vals)}")
    p(f"  Total/frame    : {ms_stats(total_vals)}")
    p(f"\n  DETECTION RESULTS\n{sep2}")
    p(f"  Template hits : {len(scores)} / {processed_frames}  ({100*len(scores)/processed_frames:.1f}%)")
    p(f"  ORB confirmed : {len(confirmed)} / {processed_frames}  ({100*len(confirmed)/processed_frames:.1f}%)")
    p(f"  Screenshots saved : {lock_count}")
    p(f"\n  VERDICT\n{sep2}")
    if eff_fps >= video_fps:
        p(f"  REAL-TIME ACHIEVED: {eff_fps:.1f} fps >= {video_fps:.1f} fps source")
    else:
        p(f"  {eff_fps:.1f} fps < {video_fps:.1f} fps source")
    p(f"\n{sep}\n")
    return buf.getvalue()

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
        print("  [PDF] reportlab not installed")
        return None

    exp_name = cfg.get('run_meta', {}).get('experiment_name', 'unnamed')
    pdf_path = os.path.join(log_folder, f"{run_id}_{exp_name}_report.pdf")

    PAGE_W, PAGE_H = A4
    MARGIN   = 1.8 * cm
    usable_w = PAGE_W - 2 * MARGIN

    doc = SimpleDocTemplate(pdf_path, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=MARGIN, bottomMargin=MARGIN)

    styles = getSampleStyleSheet()
    C_DARK, C_RED, C_GREY = '#1a1a2e', '#c0392b', '#555555'

    s_title = ParagraphStyle('T', parent=styles['Title'], fontSize=17, spaceAfter=4, textColor=colors.HexColor(C_DARK))
    s_runid = ParagraphStyle('R', parent=styles['Normal'], fontSize=8, fontName='Courier', textColor=colors.HexColor(C_GREY))
    s_sec = ParagraphStyle('S', parent=styles['Heading2'], fontSize=11, spaceBefore=10, spaceAfter=4, textColor=colors.HexColor(C_RED))
    s_mono = ParagraphStyle('M', parent=styles['Code'], fontSize=6.5, leading=9, fontName='Courier')

    tmp_files = []

    def make_tmp_jpg(src, max_w, max_h):
        img = cv2.imread(src)
        if img is None: return None
        h, w = img.shape[:2]
        scale = min(max_w / w, max_h / h, 1.0)
        resized = cv2.resize(img, (int(w * scale), int(h * scale)))
        tmp = src + "_tmppdf.jpg"
        cv2.imwrite(tmp, resized, [cv2.IMWRITE_JPEG_QUALITY, 88])
        tmp_files.append(tmp)
        return tmp

    story = []
    story.append(Paragraph("KCF TRACKER BENCHMARK", s_title))
    story.append(Paragraph(f"Run ID: {run_id}", s_runid))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor(C_RED), spaceAfter=8))

    story.append(Paragraph("Run Configuration", s_sec))
    det = cfg['detection']
    proc = cfg['processing']
    tdata = [
        ["Parameter", "Value"],
        ["template_threshold", str(det['template_threshold'])],
        ["orb_confirm_thresh", str(det['orb_confirm_threshold'])],
        ["orb_features", str(det['orb_features'])],
        ["scales", str(det['scales'])],
        ["frame_step", str(proc['frame_step'])],
    ]
    ct = Table(tdata, colWidths=[6 * cm, 9 * cm])
    ct.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor(C_DARK)),
                            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                            ('FONTSIZE', (0, 0), (-1, -1), 8),
                            ('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#cccccc'))]))
    story.append(ct)
    story.append(Spacer(1, 12))

    seed_tmp = make_tmp_jpg(ref_path, 900, 600)
    if seed_tmp:
        story.append(Image(seed_tmp, width=usable_w * 0.6, height=usable_w * 0.6 * 0.75))

    story.append(PageBreak())
    story.append(Paragraph("Performance Analysis", s_title))
    story.append(Preformatted(report_text, s_mono))

    if lock_paths:
        story.append(PageBreak())
        story.append(Paragraph(f"Confirmed Locks ({len(lock_paths)} frames)", s_title))
        for lp in lock_paths[:9]:
            tmp = make_tmp_jpg(lp, 300, 200)
            if tmp:
                story.append(Image(tmp, width=200, height=150))
                story.append(Spacer(1, 6))

    doc.build(story)
    for tmp in tmp_files:
        try: os.remove(tmp)
        except: pass

    print(f"  [PDF] Report saved -> {pdf_path}")
    return pdf_path

def main():
    global TEMPLATE_THRESHOLD, ORB_CONFIRM_THRESHOLD, ORB_RATIO_TEST, ORB_FEATURES, ZOOM_PAD
    
    cfg = load_config(CONFIG_PATH)
    run_dt = datetime.now()
    run_id = make_run_id(run_dt)

    print("=" * 70)
    print("  PI 5 KCF TRACKER BENCHMARK")
    print("=" * 70)
    print(f"  Run ID: {run_id}\n")

    save_code_snapshots(run_id, run_dt, cfg)
    print()

    paths = cfg['paths']
    det = cfg['detection']
    proc = cfg['processing']
    disp = cfg['display']

    VIDEO_PATH = paths['video_path']
    REF_PATH = paths['ref_path']
    OUTPUT_FOLDER = paths['output_folder']
    LOG_FOLDER = paths.get('log_folder', 'run_logs')
    
    # Initialize globals
    TEMPLATE_THRESHOLD = det['template_threshold']
    ORB_CONFIRM_THRESHOLD = det['orb_confirm_threshold']
    ORB_RATIO_TEST = det['orb_ratio_test']
    ORB_FEATURES = det['orb_features']
    ZOOM_PAD = det['zoom_pad']
    FRAME_STEP = proc['frame_step']
    DISPLAY_SCALE = disp['display_scale']
    REF_DISPLAY_WIDTH = disp['ref_display_width']
    LOCK_COLOR = tuple(disp['lock_color'])
    SEARCH_COLOR = tuple(disp['search_color'])

    if not Path(REF_PATH).is_file():
        print(f"ERROR: ref image not found -> {REF_PATH}")
        sys.exit(1)

    ref_bgr = cv2.imread(REF_PATH)
    ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    ref_h, ref_w = ref_gray.shape
    
    orb_ref = cv2.ORB_create(nfeatures=ORB_FEATURES)
    _, des_ref = orb_ref.detectAndCompute(ref_gray, None)
    if des_ref is None or len(des_ref) == 0:
        print("ERROR: No ORB features in ref")
        sys.exit(1)

    scaled_templates = [(s, cv2.resize(ref_gray, (int(ref_w * s), int(ref_h * s)))) for s in det['scales']]
    ref_small = cv2.resize(ref_bgr, (REF_DISPLAY_WIDTH, int(REF_DISPLAY_WIDTH * ref_bgr.shape[0] / ref_bgr.shape[1])))
    
    print(f"  Reference: {ref_w}x{ref_h} | {len(des_ref)} ORB features")

    if not Path(VIDEO_PATH).is_file():
        print(f"ERROR: video not found -> {VIDEO_PATH}")
        sys.exit(1)

    cap = cv2.VideoCapture(VIDEO_PATH)
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_duration = total_frames / video_fps
    print(f"  Video: {total_frames} frames @ {video_fps:.2f} fps ({video_duration:.2f}s)")
    print(f"  Processing: 1/{FRAME_STEP} frames\n")

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    os.makedirs(LOG_FOLDER, exist_ok=True)

    # Read frames
    print("  Reading frames...")
    all_frames = []
    frame_idx = 0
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
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray_ms = (time.perf_counter() - t1) * 1000
        all_frames.append((frame_idx, bgr.copy(), gray, decode_ms, gray_ms))
    cap.release()

    processed = len(all_frames)
    bgr_map = {f[0]: f[1] for f in all_frames}
    timings = []
    results_map = {}
    
    print(f"  Frames to process: {processed}\n")
    print("  Running KCF tracker + template fallback...")
    
    # KCF Tracking loop
    wall_start = time.perf_counter()
    
    tracker = None
    tracker_active = False
    
    for idx, (fidx, bgr, gray, decode_ms, gray_ms) in enumerate(all_frames, 1):
        t_start = time.perf_counter()
        tracker_ms = 0
        template_ms = 0
        orb_ms = 0
        used_tracker = False
        result = None
        
        if tracker_active and tracker is not None:
            # Try KCF tracking
            track_start = time.perf_counter()
            success, bbox = tracker.update(gray)
            tracker_ms = (time.perf_counter() - track_start) * 1000
            
            if success:
                x, y, w, h = [int(v) for v in bbox]
                roi_rect = (x, y, x + w, y + h)
                
                orb_start = time.perf_counter()
                orb_matches, confirmed = orb_verify_roi(gray, roi_rect, des_ref)
                orb_ms = (time.perf_counter() - orb_start) * 1000
                
                if confirmed:
                    result = {
                        'best_score': 1.0,
                        'orb_matches': orb_matches,
                        'confirmed': True,
                        'roi_rect': roi_rect,
                        'used_tracker': True
                    }
                    used_tracker = True
                else:
                    # ORB verification failed - fallback to template
                    result = template_match_detect(gray, ref_gray, des_ref, scaled_templates)
                    template_ms = result['template_ms']
                    orb_ms = result['orb_ms']
                    used_tracker = False
                    
                    if result['confirmed']:
                        # Re-init tracker
                        rx1, ry1, rx2, ry2 = result['roi_rect']
                        w, h = rx2 - rx1, ry2 - ry1
                        tracker = cv2.TrackerKCF_create()
                        tracker.init(gray, (rx1, ry1, w, h))
                        tracker_active = True
                    else:
                        tracker_active = False
                        tracker = None
            else:
                # Tracking failed - fallback to template
                result = template_match_detect(gray, ref_gray, des_ref, scaled_templates)
                template_ms = result['template_ms']
                orb_ms = result['orb_ms']
                used_tracker = False
                
                if result['confirmed']:
                    rx1, ry1, rx2, ry2 = result['roi_rect']
                    w, h = rx2 - rx1, ry2 - ry1
                    tracker = cv2.TrackerKCF_create()
                    tracker.init(gray, (rx1, ry1, w, h))
                    tracker_active = True
                else:
                    tracker_active = False
                    tracker = None
        else:
            # No active tracker - use template matching
            result = template_match_detect(gray, ref_gray, des_ref, scaled_templates)
            template_ms = result['template_ms']
            orb_ms = result['orb_ms']
            used_tracker = False
            
            if result['confirmed']:
                rx1, ry1, rx2, ry2 = result['roi_rect']
                w, h = rx2 - rx1, ry2 - ry1
                tracker = cv2.TrackerKCF_create()
                tracker.init(gray, (rx1, ry1, w, h))
                tracker_active = True
        
        if result is None:
            result = {
                'best_score': 0,
                'orb_matches': 0,
                'confirmed': False,
                'roi_rect': None,
                'used_tracker': False
            }
        
        results_map[fidx] = result
        total_ms = (time.perf_counter() - t_start) * 1000
        
        t = FrameTiming(
            frame_idx=fidx,
            decode_ms=decode_ms,
            grayscale_ms=gray_ms,
            template_ms=template_ms,
            tracker_ms=tracker_ms,
            orb_ms=orb_ms,
            total_ms=total_ms,
            template_score=result.get('best_score', 0),
            orb_matches=result.get('orb_matches', 0),
            confirmed=result.get('confirmed', False),
            used_tracker=used_tracker
        )
        timings.append(t)
        
        if idx % 20 == 0 or idx == processed:
            print(f"    {idx}/{processed} frames done...", end="\r")
    
    total_wall = time.perf_counter() - wall_start
    print(f"\n  Done in {total_wall:.2f}s\n")

    # Save screenshots
    out_dir = os.path.abspath(OUTPUT_FOLDER)
    lock_count = 0
    lock_paths = []
    confirmed_timings = []

    print(f"  Saving screenshots to: {out_dir}")
    for t in sorted(timings, key=lambda x: x.frame_idx):
        if not t.confirmed:
            continue
        if t.frame_idx not in results_map or t.frame_idx not in bgr_map:
            continue
        result = results_map[t.frame_idx]
        if result['roi_rect'] is None:
            continue
        
        display = bgr_map[t.frame_idx].copy()
        rx1, ry1, rx2, ry2 = result['roi_rect']
        cv2.rectangle(display, (rx1, ry1), (rx2, ry2), LOCK_COLOR, 3)
        
        rh, rw = ref_small.shape[:2]
        xoff = display.shape[1] - rw - 10
        display[10:10 + rh, xoff:xoff + rw] = ref_small
        
        method = "KCF" if t.used_tracker else "TMPL"
        cv2.putText(display, f"[{run_id}] Frame {t.frame_idx} Method:{method} Matches:{t.orb_matches}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(display, f"track:{t.tracker_ms if t.used_tracker else t.template_ms:.1f}ms orb:{t.orb_ms:.1f}ms",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        fname = os.path.join(out_dir, f"{run_id}_frame{t.frame_idx:04d}_lock.png")
        if cv2.imwrite(fname, display):
            lock_count += 1
            lock_paths.append(fname)
            confirmed_timings.append(t)
            print(f"  [Frame {t.frame_idx}] Lock saved")
    
    print(f"\n  {lock_count} screenshots saved\n")

    # Report
    timings.sort(key=lambda t: t.frame_idx)
    report_text = build_report_text(cfg, timings, total_wall, total_frames, processed,
                                    video_fps, video_duration, run_dt, lock_count, run_id)
    print(report_text)

    # PDF
    print("  Generating PDF report...")
    pdf_path = generate_unified_pdf(run_id, run_dt, cfg, REF_PATH, lock_paths,
                                    confirmed_timings, report_text, LOG_FOLDER)
    if pdf_path:
        print(f"  PDF report -> {pdf_path}\n")

    # Live playback
    print("Starting live playback -- Q to quit, SPACE to pause.\n")
    os.environ.setdefault("DISPLAY", ":1")
    cv2.namedWindow("KCF TRACKER", cv2.WINDOW_NORMAL)

    frame_delay = 1.0 / video_fps
    timing_map = {t.frame_idx: t for t in timings}
    cap2 = cv2.VideoCapture(VIDEO_PATH)
    fidx = 0
    prev_wall2 = None

    while True:
        ret, bgr = cap2.read()
        if not ret:
            break
        fidx += 1

        now = time.time()
        if prev_wall2 is not None:
            gap = frame_delay - (now - prev_wall2)
            if gap > 0:
                time.sleep(gap)
        prev_wall2 = time.time()

        if fidx in results_map:
            result = results_map[fidx]
            display = bgr.copy()
            t = timing_map.get(fidx)
            if result['roi_rect'] is not None:
                rx1, ry1, rx2, ry2 = result['roi_rect']
                color = LOCK_COLOR if result['orb_matches'] >= ORB_CONFIRM_THRESHOLD else SEARCH_COLOR
                cv2.rectangle(display, (rx1, ry1), (rx2, ry2), color, 3)
            
            rh, rw = ref_small.shape[:2]
            xoff = display.shape[1] - rw - 10
            display[10:10 + rh, xoff:xoff + rw] = ref_small
            
            method = "KCF" if (t and t.used_tracker) else "TMPL"
            cv2.putText(display, f"Frame {fidx} Method:{method} Matches:{result['orb_matches']}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            display = bgr.copy()
            cv2.putText(display, f"Frame {fidx} (skipped)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 2)

        small = cv2.resize(display, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)
        cv2.imshow("KCF TRACKER", small)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord(' '):
            cv2.waitKey(0)

    cap2.release()
    cv2.destroyAllWindows()
    print("Playback finished.")

if __name__ == "__main__":
    main()
