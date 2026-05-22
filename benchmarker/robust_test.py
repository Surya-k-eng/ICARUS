#!/usr/bin/env python3
"""
MISSILE LOCK ROBUSTNESS TESTER
===============================
Tests tracker accuracy and robustness across arbitrary seeds.

WHAT IT DOES:
  - Opens video, extracts frames at configured seed_frames intervals
  - From each seed frame, randomly samples num_seeds_per_frame bounding boxes
  - Filters out low-texture seeds (ORB keypoint count < min_orb_features)
  - Runs each valid seed through the ENTIRE video using the pyramid+ROI pipeline
  - All seed-frame workers run in PARALLEL via multiprocessing
  - Produces a unified PDF report: per-worker section, per-seed subsection
    with seed crop image, lock collage, and per-seed stats

QUESTION BEING ANSWERED:
  "If I give the system an arbitrary textured patch from this video,
   does it reliably find that patch throughout the rest of the video?"

CONFIG (robustness_config.json):
  seed_frames            : list of frame indices to seed from e.g. [1, 7, 15, 30]
  num_seeds_per_frame    : how many random boxes to try per seed frame
  seed_box_min_size      : minimum seed box side length in pixels
  seed_box_max_size      : maximum seed box side length in pixels
  seed_box_aspect_range  : [min, max] aspect ratio for seed boxes
  min_seed_orb_features  : minimum ORB keypoints to consider seed valid
  (all pyramid/ROI/ORB detection params same as benchmark)
"""

import cv2
import numpy as np
import time
import os
import sys
import json
import multiprocessing as mp
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
from io import StringIO
from enum import Enum, auto
import statistics
import uuid
import random

CONFIG_PATH = "robustness_config.json"

# ──────────────────────────── DEFAULT CONFIG ─────────────────────────────────
DEFAULT_CONFIG = {
    "paths": {
        "video_path":    "/home/admin/Desktop/cam/Benchmarker/test.mp4",
        "output_folder": "robustness_output",
        "log_folder":    "robustness_logs"
    },
    "seeds": {
        "seed_frames":           [1, 7, 15, 30],
        "num_seeds_per_frame":   10,
        "seed_box_min_size":     50,
        "seed_box_max_size":     200,
        "seed_box_aspect_range": [0.5, 2.0],
        "min_seed_orb_features": 10,
        "random_seed":           42
    },
    "detection": {
        "template_threshold":     0.3,
        "orb_confirm_threshold":  5,
        "orb_ratio_test":         0.75,
        "orb_features":           1500,
        "scales":                 [0.95, 1.05],
        "zoom_pad":               45,
        "roi_pad":                120,
        "lost_expand":            3,
        "canny_low":              50,
        "canny_high":             150,
        "phase_min_resp":         0.005,
        "pyramid_levels":         2,
        "pyramid_coarse_thresh":  0.15,
        "pyramid_refine_pad":     30,
        "phase_refresh_frames":   15
    },
    "processing": {
        "frame_step": 3
    }
}

# ──────────────────────────── TRACKING STATE ─────────────────────────────────
class TrackState(Enum):
    SEARCHING = auto()
    LOCKED    = auto()
    LOST      = auto()

@dataclass
class TrackContext:
    state:           TrackState = TrackState.SEARCHING
    last_bbox:       tuple      = None
    lost_count:      int        = 0
    phase_ref:       object     = None
    phase_center:    tuple      = None
    confirmed_count: int        = 0

# ──────────────────────────── SEED RESULT ────────────────────────────────────
@dataclass
class SeedResult:
    seed_frame_idx:   int
    seed_box:         tuple         # (x1, y1, x2, y2)
    seed_crop_path:   str           # saved crop image path
    orb_feature_count: int
    valid:            bool          # False if low-texture
    lock_frames:      list = field(default_factory=list)   # frame indices where confirmed
    lock_scores:      list = field(default_factory=list)
    lock_matches:     list = field(default_factory=list)
    lost_events:      int  = 0
    total_frames_processed: int = 0
    lock_collage_paths: list = field(default_factory=list)
    processing_time_s: float = 0.0

# ──────────────────────────── CONFIG LOAD ────────────────────────────────────
def load_config(path: str) -> dict:
    if Path(path).is_file():
        with open(path) as f:
            cfg = json.load(f)
        print(f"  Config loaded: {path}")
        return cfg
    else:
        print(f"  Config not found at {path}, writing default config...")
        with open(path, 'w') as f:
            json.dump(DEFAULT_CONFIG, f, indent=2)
        print(f"  Default config written to {path}. Edit and re-run.")
        return DEFAULT_CONFIG

# ──────────────────────────── PYRAMID TEMPLATES ──────────────────────────────
def build_pyramid_templates(ref_gray, scales, canny_low, canny_high, levels):
    templates = []
    for s in scales:
        h = int(ref_gray.shape[0] * s)
        w = int(ref_gray.shape[1] * s)
        if h < 4 or w < 4:
            continue
        scaled = cv2.resize(ref_gray, (w, h))
        edges_full = cv2.Canny(scaled, canny_low, canny_high)
        prev = edges_full.copy()
        pyr  = [prev]
        for _ in range(levels):
            if prev.shape[0] < 4 or prev.shape[1] < 4:
                pyr.append(prev)
                continue
            prev = cv2.pyrDown(prev)
            pyr.append(prev)
        edges_half    = pyr[1] if len(pyr) > 1 else edges_full
        edges_quarter = pyr[2] if len(pyr) > 2 else edges_half
        templates.append((s, edges_full, edges_half, edges_quarter))
    return templates

# ──────────────────────────── PYRAMID MATCH ──────────────────────────────────
def pyramid_match(frame_gray, pyramid_templates,
                  canny_low, canny_high,
                  levels, coarse_thresh, refine_pad):
    fh, fw = frame_gray.shape
    frame_pyr = [frame_gray]
    for _ in range(levels):
        if frame_pyr[-1].shape[0] < 4 or frame_pyr[-1].shape[1] < 4:
            break
        frame_pyr.append(cv2.pyrDown(frame_pyr[-1]))

    coarse_frame = frame_pyr[min(levels, len(frame_pyr)-1)]
    coarse_edges = cv2.Canny(coarse_frame, canny_low, canny_high)
    factor = 2 ** min(levels, len(frame_pyr)-1)

    candidates = []
    for s, edges_full, edges_half, edges_quarter in pyramid_templates:
        coarse_tmpl = edges_quarter if levels >= 2 else edges_half
        th, tw = coarse_tmpl.shape
        if coarse_edges.shape[0] < th or coarse_edges.shape[1] < tw:
            continue
        res = cv2.matchTemplate(coarse_edges, coarse_tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val >= coarse_thresh:
            candidates.append((max_val, max_loc, s, edges_full))

    if not candidates:
        best_score, best_pt, best_scale = 0.0, None, 1.0
        for s, edges_full, edges_half, edges_quarter in pyramid_templates:
            coarse_tmpl = edges_quarter if levels >= 2 else edges_half
            th, tw = coarse_tmpl.shape
            if coarse_edges.shape[0] < th or coarse_edges.shape[1] < tw:
                continue
            res = cv2.matchTemplate(coarse_edges, coarse_tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val > best_score:
                best_score = max_val
                best_pt = (max_loc[0] * factor, max_loc[1] * factor)
                best_scale = s
        return best_score, best_pt, best_scale

    candidates.sort(key=lambda x: -x[0])
    full_edges = cv2.Canny(frame_gray, canny_low, canny_high)
    best_score, best_pt, best_scale = 0.0, None, 1.0

    for _, coarse_loc, scale, edges_full in candidates[:2]:
        full_x = coarse_loc[0] * factor
        full_y = coarse_loc[1] * factor
        et_h, et_w = edges_full.shape
        rx1 = max(0,  full_x - refine_pad)
        ry1 = max(0,  full_y - refine_pad)
        rx2 = min(fw, full_x + et_w + refine_pad)
        ry2 = min(fh, full_y + et_h + refine_pad)
        crop = full_edges[ry1:ry2, rx1:rx2]
        if crop.shape[0] < et_h or crop.shape[1] < et_w:
            continue
        res = cv2.matchTemplate(crop, edges_full, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > best_score:
            best_score = max_val
            best_pt    = (max_loc[0] + rx1, max_loc[1] + ry1)
            best_scale = scale

    return best_score, best_pt, best_scale

# ──────────────────────────── PROCESS FRAME ──────────────────────────────────
def process_frame(frame_gray, ref_gray, des_ref,
                  pyramid_templates,
                  search_region, phase_ref, phase_center,
                  det):
    ref_h, ref_w = ref_gray.shape
    fh, fw       = frame_gray.shape
    best_score, best_pt, best_scale = 0.0, None, 1.0
    t0 = time.perf_counter()

    if search_region is None:
        best_score, best_pt, best_scale = pyramid_match(
            frame_gray, pyramid_templates,
            det['canny_low'], det['canny_high'],
            det['pyramid_levels'], det['pyramid_coarse_thresh'],
            det['pyramid_refine_pad']
        )
        search_mode = "FULL"
    else:
        sr_x1, sr_y1, sr_x2, sr_y2 = search_region
        sr_x1 = max(0, sr_x1); sr_y1 = max(0, sr_y1)
        sr_x2 = min(fw, sr_x2); sr_y2 = min(fh, sr_y2)
        roi_patch = frame_gray[sr_y1:sr_y2, sr_x1:sr_x2]
        offset    = (sr_x1, sr_y1)
        search_mode = "ROI"

        if (phase_ref is not None and
                roi_patch.shape[0] >= phase_ref.shape[0] and
                roi_patch.shape[1] >= phase_ref.shape[1]):
            patch_resized = cv2.resize(roi_patch,
                                       (phase_ref.shape[1], phase_ref.shape[0]))
            patch_f = np.float32(patch_resized)
            (dx, dy), response = cv2.phaseCorrelate(phase_ref, patch_f)
            if response >= det['phase_min_resp']:
                pcx, pcy = phase_center
                pred_cx = int(np.clip(pcx + dx, ref_w//2, fw - ref_w//2))
                pred_cy = int(np.clip(pcy + dy, ref_h//2, fh - ref_h//2))
                best_pt    = (pred_cx - ref_w//2, pred_cy - ref_h//2)
                best_scale = 1.0
                best_score = min(0.95, 0.4 + response * 8)
            else:
                roi_edges = cv2.Canny(roi_patch, det['canny_low'], det['canny_high'])
                for s, edges_full, _, _ in pyramid_templates:
                    et_h, et_w = edges_full.shape
                    if roi_edges.shape[0] < et_h or roi_edges.shape[1] < et_w:
                        continue
                    res = cv2.matchTemplate(roi_edges, edges_full, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, max_loc = cv2.minMaxLoc(res)
                    if max_val > best_score:
                        best_score = max_val
                        best_pt    = (max_loc[0] + offset[0], max_loc[1] + offset[1])
                        best_scale = s
        else:
            roi_edges = cv2.Canny(roi_patch, det['canny_low'], det['canny_high'])
            for s, edges_full, _, _ in pyramid_templates:
                et_h, et_w = edges_full.shape
                if roi_edges.shape[0] < et_h or roi_edges.shape[1] < et_w:
                    continue
                res = cv2.matchTemplate(roi_edges, edges_full, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if max_val > best_score:
                    best_score = max_val
                    best_pt    = (max_loc[0] + offset[0], max_loc[1] + offset[1])
                    best_scale = s

    template_ms = (time.perf_counter() - t0) * 1000

    orb_matches, roi_rect = 0, None
    if best_score > det['template_threshold'] and best_pt is not None:
        x, y = best_pt
        sw   = int(ref_w * best_scale)
        sh   = int(ref_h * best_scale)
        rx1  = max(0, x - det['zoom_pad'])
        ry1  = max(0, y - det['zoom_pad'])
        rx2  = min(fw, x + sw + det['zoom_pad'])
        ry2  = min(fh, y + sh + det['zoom_pad'])
        roi  = frame_gray[ry1:ry2, rx1:rx2]
        roi_rect = (rx1, ry1, rx2, ry2)
        orb = cv2.ORB_create(nfeatures=det['orb_features'])
        _, des_roi = orb.detectAndCompute(roi, None)
        if des_roi is not None and len(des_roi) > 0:
            bf      = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            matches = bf.knnMatch(des_ref, des_roi, k=2)
            for pair in matches:
                if len(pair) == 2:
                    m, n = pair
                    if m.distance < det['orb_ratio_test'] * n.distance:
                        orb_matches += 1

    return {
        'best_score':  best_score,
        'orb_matches': orb_matches,
        'confirmed':   orb_matches >= det['orb_confirm_threshold'],
        'roi_rect':    roi_rect,
        'search_mode': search_mode,
    }

# ──────────────────────────── ROI / PHASE HELPERS ────────────────────────────
def bbox_to_search_region(bbox, pad, fh, fw):
    x1, y1, x2, y2 = bbox
    cx = (x1+x2)//2; cy = (y1+y2)//2
    return (max(0,cx-pad), max(0,cy-pad), min(fw,cx+pad), min(fh,cy+pad))

def build_phase_ref(frame_gray, bbox, roi_pad, fh, fw):
    x1, y1, x2, y2 = bbox
    cx = (x1+x2)//2; cy = (y1+y2)//2
    rx1=max(0,cx-roi_pad); ry1=max(0,cy-roi_pad)
    rx2=min(fw,cx+roi_pad); ry2=min(fh,cy+roi_pad)
    patch = frame_gray[ry1:ry2, rx1:rx2]
    ph, pw = patch.shape
    target = roi_pad*2
    if ph < target or pw < target:
        padded = np.zeros((target,target), dtype=np.uint8)
        padded[:ph,:pw] = patch
        patch = padded
    return np.float32(patch), (cx, cy)

# ──────────────────────────── RANDOM SEED BOX GENERATOR ──────────────────────
def sample_seed_boxes(frame_gray, n, min_size, max_size,
                      aspect_range, min_orb, orb_features, rng):
    """
    Sample n random bounding boxes from frame.
    Returns list of (box, crop_gray, orb_feature_count, valid).
    """
    fh, fw = frame_gray.shape
    results = []
    attempts = 0
    max_attempts = n * 20

    orb = cv2.ORB_create(nfeatures=orb_features)

    while len(results) < n and attempts < max_attempts:
        attempts += 1
        # Random size
        w = rng.randint(min_size, min(max_size, fw - 10))
        asp = rng.uniform(aspect_range[0], aspect_range[1])
        h = int(w * asp)
        h = max(min_size, min(h, fh - 10))

        # Random position
        x1 = rng.randint(0, fw - w)
        y1 = rng.randint(0, fh - h)
        x2 = x1 + w
        y2 = y1 + h

        crop = frame_gray[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        kp, des = orb.detectAndCompute(crop, None)
        feat_count = len(kp) if kp else 0
        valid = feat_count >= min_orb

        results.append(((x1, y1, x2, y2), crop.copy(), feat_count, valid))

    return results

# ──────────────────────────── SINGLE SEED TRACKER ────────────────────────────
def track_single_seed(args):
    """
    Runs the full pipeline for one seed through the entire video.
    Returns SeedResult.
    Called in a worker process.
    """
    (seed_frame_idx, seed_box, seed_crop_gray,
     feat_count, valid, det, proc,
     video_path, output_folder, seed_id, run_id) = args

    result = SeedResult(
        seed_frame_idx=seed_frame_idx,
        seed_box=seed_box,
        seed_crop_path="",
        orb_feature_count=feat_count,
        valid=valid
    )

    # Save seed crop
    os.makedirs(output_folder, exist_ok=True)
    crop_bgr = cv2.cvtColor(seed_crop_gray, cv2.COLOR_GRAY2BGR)
    crop_path = os.path.join(output_folder,
                             f"{run_id}_seed{seed_id}_frame{seed_frame_idx}_crop.png")
    cv2.imwrite(crop_path, crop_bgr)
    result.seed_crop_path = crop_path

    if not valid:
        return result

    # Build pyramid templates from seed crop
    pyramid_templates = build_pyramid_templates(
        seed_crop_gray,
        det['scales'],
        det['canny_low'], det['canny_high'],
        det['pyramid_levels']
    )
    if not pyramid_templates:
        result.valid = False
        return result

    # ORB descriptors for seed
    orb_ref = cv2.ORB_create(nfeatures=det['orb_features'])
    _, des_ref = orb_ref.detectAndCompute(seed_crop_gray, None)
    if des_ref is None or len(des_ref) == 0:
        result.valid = False
        return result

    ref_gray = seed_crop_gray

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        result.valid = False
        return result

    frame_step  = proc['frame_step']
    track       = TrackContext()
    frame_idx   = 0
    processed   = 0
    bgr_map     = {}
    results_map = {}
    t_start     = time.perf_counter()

    fh_v = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fw_v = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    while True:
        ret, bgr = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_idx % frame_step != 0:
            continue

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        fh, fw = gray.shape

        # Decide search region
        search_region = None
        if track.state == TrackState.LOCKED and track.last_bbox:
            search_region = bbox_to_search_region(
                track.last_bbox, det['roi_pad'], fh, fw)
        elif track.state == TrackState.LOST:
            expand = det['roi_pad'] * (1 + track.lost_count)
            if track.last_bbox and track.lost_count < det['lost_expand']:
                search_region = bbox_to_search_region(
                    track.last_bbox, expand, fh, fw)
                track.lost_count += 1
            else:
                search_region = None
                track.state   = TrackState.SEARCHING

        fr = process_frame(
            gray, ref_gray, des_ref,
            pyramid_templates,
            search_region, track.phase_ref, track.phase_center,
            det
        )

        processed += 1
        results_map[frame_idx] = fr
        if fr['confirmed']:
            bgr_map[frame_idx] = bgr.copy()

        # Update state
        roi_rect = fr['roi_rect']
        score    = fr['best_score']

        if roi_rect is not None and score > det['template_threshold']:
            rx1, ry1, rx2, ry2 = roi_rect
            track.last_bbox    = (rx1, ry1, rx2, ry2)
            track.phase_center = ((rx1+rx2)//2, (ry1+ry2)//2)

            if fr['confirmed']:
                track.lost_count      = 0
                track.confirmed_count += 1
                result.lock_frames.append(frame_idx)
                result.lock_scores.append(score)
                result.lock_matches.append(fr['orb_matches'])

                if track.state != TrackState.LOCKED:
                    track.state = TrackState.LOCKED
                    track.phase_ref, track.phase_center = build_phase_ref(
                        gray, (rx1, ry1, rx2, ry2), det['roi_pad'], fh, fw)
                else:
                    if track.confirmed_count % det['phase_refresh_frames'] == 0:
                        track.phase_ref, track.phase_center = build_phase_ref(
                            gray, (rx1, ry1, rx2, ry2), det['roi_pad'], fh, fw)
        else:
            if track.state == TrackState.LOCKED:
                track.state      = TrackState.LOST
                track.lost_count = 0
                result.lost_events += 1

    cap.release()
    result.total_frames_processed = processed
    result.processing_time_s = time.perf_counter() - t_start

    # Save lock collage crops
    lock_color = (0, 255, 0)
    for fidx in result.lock_frames:
        bgr_f = bgr_map.get(fidx)
        fr    = results_map.get(fidx, {})
        if bgr_f is None or fr.get('roi_rect') is None:
            continue
        display = bgr_f.copy()
        rx1, ry1, rx2, ry2 = fr['roi_rect']
        cv2.rectangle(display, (rx1, ry1), (rx2, ry2), lock_color, 3)
        cv2.putText(display,
                    f"Seed{seed_id}|F{seed_frame_idx} -> Frame{fidx}  "
                    f"Score:{fr['best_score']:.2f}  M:{fr['orb_matches']}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,0), 2)
        fname = os.path.join(output_folder,
                             f"{run_id}_seed{seed_id}_frame{fidx:04d}_lock.png")
        if cv2.imwrite(fname, display):
            result.lock_collage_paths.append(fname)

    return result

# ──────────────────────────── WORKER ENTRY (per seed frame) ──────────────────
def worker_seed_frame(args):
    """
    One worker = one seed frame.
    Samples N boxes, filters by texture, tracks each valid seed.
    Returns list of SeedResult.
    """
    (seed_frame_idx, cfg, run_id, output_folder) = args

    det  = cfg['detection']
    proc = cfg['processing']
    sc   = cfg['seeds']
    video_path = cfg['paths']['video_path']

    rng = random.Random(sc['random_seed'] + seed_frame_idx)

    # Extract the seed frame
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, seed_frame_idx - 1)
    ret, frame_bgr = cap.read()
    cap.release()
    if not ret:
        print(f"  [Worker frame={seed_frame_idx}] Could not read frame")
        return []

    frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    # Sample seed boxes
    boxes = sample_seed_boxes(
        frame_gray,
        sc['num_seeds_per_frame'],
        sc['seed_box_min_size'],
        sc['seed_box_max_size'],
        sc['seed_box_aspect_range'],
        sc['min_seed_orb_features'],
        det['orb_features'],
        rng
    )

    print(f"  [Worker frame={seed_frame_idx}] "
          f"{sum(1 for _,_,_,v in boxes if v)}/{len(boxes)} valid seeds")

    results = []
    for i, (box, crop, feat_count, valid) in enumerate(boxes):
        seed_id = f"f{seed_frame_idx}s{i}"
        print(f"    Seed {seed_id}: box={box}  feats={feat_count}  "
              f"{'VALID' if valid else 'LOW-TEXTURE'}")

        args_inner = (
            seed_frame_idx, box, crop,
            feat_count, valid,
            det, proc,
            video_path, output_folder,
            seed_id, run_id
        )
        result = track_single_seed(args_inner)
        results.append(result)
        if valid:
            print(f"    Seed {seed_id}: {len(result.lock_frames)} locks  "
                  f"lost_events={result.lost_events}  "
                  f"time={result.processing_time_s:.1f}s")

    return results

# ──────────────────────────── PDF REPORT ─────────────────────────────────────
def generate_pdf_report(run_id, run_dt, cfg,
                        all_results_by_frame, log_folder):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.units import cm
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                        Image, Table, TableStyle, PageBreak,
                                        HRFlowable)
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.enums import TA_CENTER, TA_LEFT
    except ImportError:
        print("  [PDF] pip install reportlab --break-system-packages")
        return None

    pdf_path = os.path.join(log_folder, f"{run_id}_robustness_report.pdf")
    PAGE_W, PAGE_H = A4
    MARGIN   = 1.8 * cm
    usable_w = PAGE_W - 2 * MARGIN

    doc = SimpleDocTemplate(pdf_path, pagesize=A4,
                            leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=MARGIN, bottomMargin=MARGIN)

    styles = getSampleStyleSheet()
    C_DARK = '#0d1b2a'
    C_ACCENT = '#e63946'
    C_GREY = '#555'
    C_LGREY = '#888'

    s_title  = ParagraphStyle('T',  parent=styles['Title'],   fontSize=16,
                               spaceAfter=4, textColor=colors.HexColor(C_DARK))
    s_h2     = ParagraphStyle('H2', parent=styles['Heading2'],fontSize=12,
                               spaceBefore=10, spaceAfter=4,
                               textColor=colors.HexColor(C_ACCENT))
    s_h3     = ParagraphStyle('H3', parent=styles['Heading3'],fontSize=10,
                               spaceBefore=6, spaceAfter=3,
                               textColor=colors.HexColor(C_DARK))
    s_body   = ParagraphStyle('B',  parent=styles['Normal'],  fontSize=8,
                               leading=12, textColor=colors.HexColor(C_DARK))
    s_cap    = ParagraphStyle('C',  parent=styles['Normal'],  fontSize=7,
                               alignment=TA_CENTER,
                               textColor=colors.HexColor(C_LGREY))
    s_lbl    = ParagraphStyle('L',  parent=styles['Normal'],  fontSize=6,
                               leading=8, alignment=TA_CENTER,
                               textColor=colors.HexColor('#333'))
    s_runid  = ParagraphStyle('R',  parent=styles['Normal'],  fontSize=8,
                               fontName='Courier',
                               textColor=colors.HexColor(C_GREY))
    s_tag_ok = ParagraphStyle('TOK', parent=styles['Normal'], fontSize=7,
                               textColor=colors.HexColor('#2d6a4f'))
    s_tag_no = ParagraphStyle('TNO', parent=styles['Normal'], fontSize=7,
                               textColor=colors.HexColor('#c0392b'))

    tmp_files = []

    def make_tmp_jpg(src, max_w, max_h):
        img = cv2.imread(src)
        if img is None: return None
        h, w  = img.shape[:2]
        scale = min(max_w/w, max_h/h, 1.0)
        tmp   = src + "_pdf.jpg"
        cv2.imwrite(tmp, cv2.resize(img, (int(w*scale), int(h*scale))),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        tmp_files.append(tmp)
        return tmp

    story = []

    # ── Cover page ───────────────────────────────────────────────────────────
    story.append(Spacer(1, 40))
    story.append(Paragraph("MISSILE LOCK ROBUSTNESS TEST", s_title))
    story.append(Paragraph(f"Run ID: {run_id}", s_runid))
    story.append(Paragraph(
        f"Date: {run_dt.strftime('%Y-%m-%d %H:%M:%S')}  |  "
        f"Video: {cfg['paths']['video_path']}", s_runid))
    story.append(HRFlowable(width="100%", thickness=1,
                             color=colors.HexColor(C_ACCENT), spaceAfter=12))

    # Summary table
    total_seeds  = sum(len(v) for v in all_results_by_frame.values())
    valid_seeds  = sum(1 for v in all_results_by_frame.values()
                       for r in v if r.valid)
    locked_seeds = sum(1 for v in all_results_by_frame.values()
                       for r in v if r.valid and len(r.lock_frames) > 0)

    summary_data = [
        ["Metric", "Value"],
        ["Seed frames tested",   str(len(all_results_by_frame))],
        ["Total seeds sampled",  str(total_seeds)],
        ["Valid (textured) seeds", str(valid_seeds)],
        ["Seeds that got ≥1 lock", str(locked_seeds)],
        ["Lock rate (valid seeds)",
         f"{100*locked_seeds/valid_seeds:.1f}%" if valid_seeds else "N/A"],
    ]
    st = Table(summary_data, colWidths=[8*cm, 7*cm])
    st.setStyle(TableStyle([
        ('BACKGROUND',  (0,0),(-1,0), colors.HexColor(C_DARK)),
        ('TEXTCOLOR',   (0,0),(-1,0), colors.white),
        ('FONTNAME',    (0,0),(-1,0), 'Helvetica-Bold'),
        ('FONTSIZE',    (0,0),(-1,-1), 9),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),
         [colors.HexColor('#f5f5f5'), colors.white]),
        ('GRID', (0,0),(-1,-1), 0.4, colors.HexColor('#ccc')),
        ('LEFTPADDING',  (0,0),(-1,-1), 8),
        ('RIGHTPADDING', (0,0),(-1,-1), 8),
        ('TOPPADDING',   (0,0),(-1,-1), 4),
        ('BOTTOMPADDING',(0,0),(-1,-1), 4),
    ]))
    story.append(st)

    # ── Per seed-frame section ────────────────────────────────────────────────
    for seed_frame_idx, results in sorted(all_results_by_frame.items()):
        story.append(PageBreak())
        story.append(Paragraph(
            f"Seed Frame {seed_frame_idx}", s_h2))
        story.append(HRFlowable(width="100%", thickness=0.5,
                                 color=colors.HexColor(C_ACCENT), spaceAfter=6))

        valid_r  = [r for r in results if r.valid]
        invalid_r = [r for r in results if not r.valid]

        story.append(Paragraph(
            f"{len(valid_r)} valid seeds  |  "
            f"{len(invalid_r)} low-texture (skipped)", s_body))
        story.append(Spacer(1, 8))

        for r in results:
            # Seed header
            box_str = f"({r.seed_box[0]},{r.seed_box[1]}) → ({r.seed_box[2]},{r.seed_box[3]})"
            w_box = r.seed_box[2]-r.seed_box[0]
            h_box = r.seed_box[3]-r.seed_box[1]
            story.append(Paragraph(
                f"Seed  box={box_str}  size={w_box}×{h_box}  "
                f"ORB feats={r.orb_feature_count}", s_h3))

            if not r.valid:
                story.append(Paragraph(
                    "⚠ LOW-TEXTURE SEED — skipped (insufficient ORB features)",
                    s_tag_no))
                story.append(Spacer(1, 6))
                # Show crop anyway
                if r.seed_crop_path and Path(r.seed_crop_path).exists():
                    tmp = make_tmp_jpg(r.seed_crop_path, 200, 200)
                    if tmp:
                        story.append(Image(tmp, width=3*cm, height=3*cm))
                story.append(Spacer(1, 10))
                continue

            # Stats row
            lock_rate = (len(r.lock_frames) / r.total_frames_processed * 100
                         if r.total_frames_processed > 0 else 0)
            avg_score = (statistics.mean(r.lock_scores)
                         if r.lock_scores else 0.0)
            avg_match = (statistics.mean(r.lock_matches)
                         if r.lock_matches else 0.0)

            stat_data = [
                ["Locks", "Lock rate", "Lost events",
                 "Avg score", "Avg ORB matches", "Time"],
                [str(len(r.lock_frames)),
                 f"{lock_rate:.1f}%",
                 str(r.lost_events),
                 f"{avg_score:.3f}",
                 f"{avg_match:.1f}",
                 f"{r.processing_time_s:.1f}s"],
            ]
            col_w = usable_w / 6
            stat_t = Table(stat_data, colWidths=[col_w]*6)
            stat_t.setStyle(TableStyle([
                ('BACKGROUND',  (0,0),(-1,0), colors.HexColor('#1a1a2e')),
                ('TEXTCOLOR',   (0,0),(-1,0), colors.white),
                ('FONTNAME',    (0,0),(-1,0), 'Helvetica-Bold'),
                ('FONTSIZE',    (0,0),(-1,-1), 8),
                ('ALIGN',       (0,0),(-1,-1), 'CENTER'),
                ('ROWBACKGROUNDS',(0,1),(-1,-1),
                 [colors.HexColor('#eef'), colors.white]),
                ('GRID', (0,0),(-1,-1), 0.3, colors.HexColor('#bbb')),
                ('TOPPADDING',   (0,0),(-1,-1), 3),
                ('BOTTOMPADDING',(0,0),(-1,-1), 3),
            ]))

            # Seed crop + stats side by side
            crop_cell = ""
            if r.seed_crop_path and Path(r.seed_crop_path).exists():
                tmp = make_tmp_jpg(r.seed_crop_path, 300, 300)
                if tmp:
                    crop_cell = Image(tmp, width=2.5*cm, height=2.5*cm)

            if crop_cell:
                layout = Table(
                    [[crop_cell, stat_t]],
                    colWidths=[2.8*cm, usable_w - 2.8*cm]
                )
                layout.setStyle(TableStyle([
                    ('VALIGN', (0,0),(-1,-1), 'MIDDLE'),
                    ('LEFTPADDING',  (0,0),(-1,-1), 0),
                    ('RIGHTPADDING', (0,0),(-1,-1), 4),
                ]))
                story.append(layout)
            else:
                story.append(stat_t)

            story.append(Spacer(1, 6))

            if len(r.lock_frames) == 0:
                story.append(Paragraph("✗ No locks acquired", s_tag_no))
                story.append(Spacer(1, 10))
                continue

            story.append(Paragraph(
                f"✓ Lock acquired — {len(r.lock_frames)} confirmed frames",
                s_tag_ok))
            story.append(Spacer(1, 4))

            # Lock collage grid (max 12 shown per seed)
            COLS   = 4
            CELL_W = (usable_w - (COLS-1)*3) / COLS
            CELL_H = CELL_W * 0.5625
            shown  = sorted(r.lock_collage_paths)[:12]

            grid_rows, imgs_row, lbls_row = [], [], []
            for i, lp in enumerate(shown):
                tmp = make_tmp_jpg(lp, int(CELL_W*3), int(CELL_H*3))
                if tmp is None: continue
                # Extract frame idx from filename
                try:
                    fidx = int(Path(lp).stem.split('_frame')[1].split('_')[0])
                    sidx = r.lock_frames.index(fidx) if fidx in r.lock_frames else -1
                    sc_v = r.lock_scores[sidx] if sidx >= 0 else 0
                    sm_v = r.lock_matches[sidx] if sidx >= 0 else 0
                    lbl  = f"F{fidx}<br/>S:{sc_v:.2f} M:{sm_v}"
                except Exception:
                    lbl = Path(lp).stem

                imgs_row.append(Image(tmp, width=CELL_W, height=CELL_H))
                lbls_row.append(Paragraph(lbl, s_lbl))

                if len(imgs_row) == COLS or i == len(shown)-1:
                    while len(imgs_row) < COLS:
                        imgs_row.append(Paragraph("", styles['Normal']))
                        lbls_row.append(Paragraph("", styles['Normal']))
                    grid_rows.append(imgs_row)
                    grid_rows.append(lbls_row)
                    imgs_row, lbls_row = [], []

            if grid_rows:
                gt = Table(grid_rows, colWidths=[CELL_W]*COLS, hAlign='LEFT')
                gt.setStyle(TableStyle([
                    ('ALIGN',  (0,0),(-1,-1), 'CENTER'),
                    ('VALIGN', (0,0),(-1,-1), 'MIDDLE'),
                    ('TOPPADDING',    (0,0),(-1,-1), 3),
                    ('BOTTOMPADDING', (0,0),(-1,-1), 2),
                    ('LEFTPADDING',   (0,0),(-1,-1), 2),
                    ('RIGHTPADDING',  (0,0),(-1,-1), 2),
                    ('BOX', (0,0),(-1,-1), 0.3, colors.HexColor('#ddd')),
                ]))
                story.append(gt)

            if len(r.lock_collage_paths) > 12:
                story.append(Paragraph(
                    f"  ... and {len(r.lock_collage_paths)-12} more lock frames",
                    s_cap))

            story.append(Spacer(1, 14))

    doc.build(story)
    for tmp in tmp_files:
        try: os.remove(tmp)
        except Exception: pass

    print(f"  [PDF] Report -> {pdf_path}")
    return pdf_path

# ──────────────────────────── MAIN ───────────────────────────────────────────
def main():
    cfg    = load_config(CONFIG_PATH)
    run_dt = datetime.now()
    run_id = f"{run_dt.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8].upper()}"

    print("=" * 70)
    print("  MISSILE LOCK ROBUSTNESS TESTER")
    print("=" * 70)
    print(f"  Run ID    : {run_id}")
    print(f"  Run time  : {run_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Video     : {cfg['paths']['video_path']}")

    sc = cfg['seeds']
    print(f"  Seed frames      : {sc['seed_frames']}")
    print(f"  Seeds per frame  : {sc['num_seeds_per_frame']}")
    print(f"  Box size range   : {sc['seed_box_min_size']}–{sc['seed_box_max_size']}px")
    print(f"  Min ORB features : {sc['min_seed_orb_features']}")
    print()

    output_folder = cfg['paths']['output_folder']
    log_folder    = cfg['paths']['log_folder']
    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(log_folder,    exist_ok=True)

    # Verify video exists
    if not Path(cfg['paths']['video_path']).is_file():
        print(f"ERROR: video not found -> {cfg['paths']['video_path']}")
        sys.exit(1)

    # Build worker args — one per seed frame
    worker_args = [
        (seed_frame_idx, cfg, run_id, output_folder)
        for seed_frame_idx in sc['seed_frames']
    ]

    print(f"  Launching {len(worker_args)} parallel workers "
          f"(one per seed frame)...\n")

    wall_start = time.perf_counter()

    # Parallel execution — one process per seed frame
    n_workers = min(len(worker_args), mp.cpu_count())
    with mp.Pool(processes=n_workers) as pool:
        all_results_list = pool.map(worker_seed_frame, worker_args)

    total_wall = time.perf_counter() - wall_start
    print(f"\n  All workers done in {total_wall:.1f}s\n")

    # Collect results
    all_results_by_frame = {}
    for seed_frame_idx, results in zip(sc['seed_frames'], all_results_list):
        all_results_by_frame[seed_frame_idx] = results

    # Print summary
    print("  SUMMARY")
    print("  " + "-"*60)
    for seed_frame_idx, results in sorted(all_results_by_frame.items()):
        valid   = [r for r in results if r.valid]
        locked  = [r for r in valid if len(r.lock_frames) > 0]
        print(f"  Frame {seed_frame_idx:4d}: "
              f"{len(valid):2d} valid seeds, "
              f"{len(locked):2d} got locks  "
              f"({100*len(locked)/len(valid):.0f}% lock rate)"
              if valid else
              f"  Frame {seed_frame_idx:4d}: no valid seeds")

    total_valid  = sum(len([r for r in v if r.valid])
                       for v in all_results_by_frame.values())
    total_locked = sum(len([r for r in v if r.valid and len(r.lock_frames) > 0])
                       for v in all_results_by_frame.values())
    print(f"\n  OVERALL: {total_locked}/{total_valid} valid seeds acquired lock "
          f"({100*total_locked/total_valid:.1f}%)" if total_valid else "")
    print()

    # Generate PDF
    print("  Generating PDF report...")
    pdf_path = generate_pdf_report(
        run_id, run_dt, cfg,
        all_results_by_frame,
        log_folder
    )
    if pdf_path:
        print(f"  PDF -> {pdf_path}")

    print("\nDone.")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
