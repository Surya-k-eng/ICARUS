######################################################################
# RUN ID      : 20260423_173007_A0926253
# DATETIME    : 2026-04-23 17:30:07
# EXPERIMENT  : pi5_orb_baseline
# SOURCE FILE : /home/admin/Desktop/cam/Benchmarker/test_cpu.py
######################################################################

#!/usr/bin/env python3
"""
PI 5 ORB DETECTION BENCHMARK — EDGE + PYRAMID MATCHING
=======================================================
CHANGES FROM orb_bench_roi.py (edge+phase version):

  FULL frame search (SEARCHING / LOST→FULL states):
    OLD: TM_CCOEFF_NORMED on full-res Canny edge image  (~203ms avg)
    NEW: Image pyramid coarse→fine search               (~20-35ms expected)

    HOW:
      1. Build a 2-level Gaussian pyramid of the frame (pyrDown twice → 4x smaller).
      2. Match pre-downsampled edge templates at the coarse level.
         Search area is 16x smaller → ~16x fewer operations.
      3. Collect candidates above a loose coarse threshold (0.15).
      4. For each candidate, scale location back to full-res and refine
         inside a small crop using the original full-res edge template.
      5. Return the best refined score + location.

    Pre-computation at startup:
      scaled_edge_templates now stores THREE resolutions per scale:
        (scale, full_res_edges, half_res_edges, quarter_res_edges)
      Zero per-frame pyramid-template cost.

  ROI locked search (LOCKED state):
    UNCHANGED: Phase correlation on ROI patch → sub-pixel center prediction.
    Still falls back to edge match on ROI crop if phase response is weak.
    ROI crop is small so no pyramid needed there (already fast).

  phase_ref periodic refresh (NEW):
    OLD: phase_ref built once at first lock acquisition, never updated.
    NEW: Rebuilt every PHASE_REFRESH_INTERVAL confirmed frames.
    WHY: As drone approaches, target grows in frame. Stale phase_ref from
         original distance increasingly mismatches current appearance.
         Refreshing every ~15 confirmed frames keeps reference current
         without reintroducing KCF-style drift.

  Config additions:
    pyramid_levels       : Coarse levels for full-frame search (default 2)
    pyramid_coarse_thresh: Loose score threshold at coarse level (default 0.15)
    pyramid_refine_pad   : Pixel expansion around candidate for refinement (default 30)
    phase_refresh_frames : Confirmed frames between phase_ref rebuilds (default 15)

STATES (unchanged):
  SEARCHING : no lock yet          → Pyramid edge full-frame match
  LOCKED    : confirmed lock       → Phase correlation ROI prediction + ORB confirm
  LOST      : track miss           → Expanding ROI edge match, then pyramid fallback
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
    SEARCHING = auto()
    LOCKED    = auto()
    LOST      = auto()

@dataclass
class TrackContext:
    state:           TrackState = TrackState.SEARCHING
    last_bbox:       tuple      = None   # (x1, y1, x2, y2) of last confirmed detection
    lost_count:      int        = 0
    phase_ref:       object     = None   # np.ndarray float32 or None
    phase_center:    tuple      = None   # (cx, cy) in full-frame coords
    confirmed_count: int        = 0      # total confirmed frames since lock acquired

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
    "roi_pad":              120,
    "lost_expand":          3,
    "canny_low":            50,
    "canny_high":           150,
    "phase_min_resp":       0.005,
    "pyramid_levels":       2,
    "pyramid_coarse_thresh":0.15,
    "pyramid_refine_pad":   30,
    "phase_refresh_frames": 15,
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
    search_mode:    str   = "FULL"

# ──────────────────────────── PYRAMID TEMPLATE BUILD ────────────────────────
def build_pyramid_templates(ref_gray, scales, canny_low, canny_high, levels):
    """
    Pre-compute edge templates at full, half, and quarter resolution
    for every scale. Called once at startup.

    Returns list of:
        (scale, edges_full, edges_half, edges_quarter)

    edges_half / edges_quarter are used for the coarse pyramid match.
    edges_full is used for the refinement crop match.
    """
    templates = []
    for s in scales:
        h = int(ref_gray.shape[0] * s)
        w = int(ref_gray.shape[1] * s)
        scaled = cv2.resize(ref_gray, (w, h))
        edges_full = cv2.Canny(scaled, canny_low, canny_high)

        # Build downsampled versions
        prev = edges_full.copy()
        pyr  = [prev]
        for _ in range(levels):
            prev = cv2.pyrDown(prev)
            pyr.append(prev)

        # pyr[0] = full, pyr[1] = half, pyr[2] = quarter (for levels=2)
        edges_half    = pyr[1] if len(pyr) > 1 else edges_full
        edges_quarter = pyr[2] if len(pyr) > 2 else edges_half

        templates.append((s, edges_full, edges_half, edges_quarter))
    return templates

# ──────────────────────────── PYRAMID MATCH ─────────────────────────────────
def pyramid_match(frame_gray, pyramid_templates,
                  canny_low, canny_high,
                  levels, coarse_thresh, refine_pad):
    """
    Coarse-to-fine template match on full frame using pre-built pyramid templates.

    Step 1: Build frame pyramid (pyrDown `levels` times).
    Step 2: Match coarse templates on smallest frame level.
            Collect all candidates above coarse_thresh.
    Step 3: For each candidate, scale location back to full-res.
            Crop a small region + refine with full-res edge template.
    Step 4: Return best (score, top-left point, scale).

    Expected speedup over flat full-frame match: ~10-16x for levels=2.
    """
    fh, fw = frame_gray.shape

    # Build frame pyramid
    frame_pyr = [frame_gray]
    for _ in range(levels):
        frame_pyr.append(cv2.pyrDown(frame_pyr[-1]))

    coarse_frame = frame_pyr[levels]  # smallest level
    coarse_edges = cv2.Canny(coarse_frame, canny_low, canny_high)

    factor = 2 ** levels  # spatial scale factor between coarse and full

    # ── Step 1: coarse match ─────────────────────────────────────────────────
    candidates = []  # (score, coarse_loc, scale, full_edge_tmpl)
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
        # Nothing above coarse threshold — return best anyway to avoid total miss
        # (re-run without threshold gate)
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

    # Sort by coarse score, take top 2
    candidates.sort(key=lambda x: -x[0])
    top_candidates = candidates[:2]

    # ── Step 2: full-res refinement ──────────────────────────────────────────
    full_edges = cv2.Canny(frame_gray, canny_low, canny_high)
    best_score, best_pt, best_scale = 0.0, None, 1.0

    for _, coarse_loc, scale, edges_full in top_candidates:
        # Scale coarse location back to full-res
        full_x = coarse_loc[0] * factor
        full_y = coarse_loc[1] * factor
        et_h, et_w = edges_full.shape

        # Crop region around candidate with expansion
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
            # max_loc is relative to crop — translate back to full-frame
            best_pt    = (max_loc[0] + rx1, max_loc[1] + ry1)
            best_scale = scale

    return best_score, best_pt, best_scale

# ──────────────────────────── CORE DETECTION ────────────────────────────────
def process_frame(frame_gray, ref_gray, des_ref,
                  pyramid_templates,
                  frame_idx, search_region, phase_ref, phase_center,
                  template_threshold, orb_confirm_threshold,
                  orb_ratio_test, orb_features, zoom_pad,
                  canny_low, canny_high, phase_min_resp, roi_pad,
                  pyramid_levels, pyramid_coarse_thresh, pyramid_refine_pad):
    """
    Two distinct matching paths:

    FULL (search_region is None):
        Pyramid coarse-to-fine Canny edge match on full frame.
        ~10-16x faster than flat full-frame match.

    ROI (search_region is not None, phase_ref is set):
        Phase correlation on ROI patch → sub-pixel center prediction.
        Falls back to edge match on ROI crop if phase response is weak.
        No pyramid needed — ROI is already small.
    """
    ref_h, ref_w = ref_gray.shape
    fh, fw       = frame_gray.shape

    best_score, best_pt, best_scale = 0.0, None, 1.0
    t0 = time.perf_counter()

    if search_region is None:
        # ── FULL frame: pyramid edge match ───────────────────────────────────
        best_score, best_pt, best_scale = pyramid_match(
            frame_gray, pyramid_templates,
            canny_low, canny_high,
            pyramid_levels, pyramid_coarse_thresh, pyramid_refine_pad
        )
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

            patch_resized = cv2.resize(
                roi_patch, (phase_ref.shape[1], phase_ref.shape[0]))
            patch_f = np.float32(patch_resized)

            (dx, dy), response = cv2.phaseCorrelate(phase_ref, patch_f)

            if response >= phase_min_resp:
                pcx, pcy = phase_center
                pred_cx = int(pcx + dx)
                pred_cy = int(pcy + dy)
                pred_cx = max(ref_w // 2, min(fw - ref_w // 2, pred_cx))
                pred_cy = max(ref_h // 2, min(fh - ref_h // 2, pred_cy))

                best_pt    = (pred_cx - ref_w // 2, pred_cy - ref_h // 2)
                best_scale = 1.0
                # Honest score: use response scaled but capped
                # Still synthetic but we keep ORB as the real gate
                best_score = min(0.95, 0.4 + response * 8)
            else:
                # Weak phase response — edge match on ROI crop only (small, fast)
                roi_edges = cv2.Canny(roi_patch, canny_low, canny_high)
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
            # phase_ref not ready — edge match on ROI crop
            roi_edges = cv2.Canny(roi_patch, canny_low, canny_high)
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
    Crop a square patch of size (2*roi_pad × 2*roi_pad) centred on bbox,
    convert to float32. This becomes the fixed reference for phaseCorrelate.
    Also returns the center (cx, cy) in full-frame coords.
    """
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) // 2; cy = (y1 + y2) // 2
    rx1 = max(0, cx - roi_pad); ry1 = max(0, cy - roi_pad)
    rx2 = min(fw, cx + roi_pad); ry2 = min(fh, cy + roi_pad)
    patch = frame_gray[ry1:ry2, rx1:rx2]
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
    p(f"  PI 5 ORB DETECTION BENCHMARK REPORT  [PYRAMID + ROI-CONSTRAINED]")
    p(f"{sep}")
    p(f"\n  RUN INFO\n{sep2}")
    p(f"  Run ID        : {run_id}")
    p(f"  Experiment    : {meta.get('experiment_name', 'unnamed')}")
    p(f"  Notes         : {meta.get('notes', '')}")
    p(f"  Run datetime  : {run_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    p(f"\n  CONFIG USED\n{sep2}")
    p(f"  video_path             : {paths['video_path']}")
    p(f"  ref_path               : {paths['ref_path']}")
    p(f"  template_threshold     : {det['template_threshold']}")
    p(f"  orb_confirm_thresh     : {det['orb_confirm_threshold']}")
    p(f"  orb_ratio_test         : {det['orb_ratio_test']}")
    p(f"  orb_features           : {det['orb_features']}")
    p(f"  scales                 : {det['scales']}")
    p(f"  zoom_pad               : {det['zoom_pad']}")
    p(f"  roi_pad                : {det['roi_pad']}")
    p(f"  lost_expand            : {det['lost_expand']}")
    p(f"  canny_low              : {det['canny_low']}")
    p(f"  canny_high             : {det['canny_high']}")
    p(f"  phase_min_resp         : {det['phase_min_resp']}")
    p(f"  pyramid_levels         : {det['pyramid_levels']}")
    p(f"  pyramid_coarse_thresh  : {det['pyramid_coarse_thresh']}")
    p(f"  pyramid_refine_pad     : {det['pyramid_refine_pad']}")
    p(f"  phase_refresh_frames   : {det['phase_refresh_frames']}")
    p(f"  frame_step             : {proc['frame_step']}")
    p(f"  max_workers            : {proc['max_workers']}  (unused — sequential pipeline)")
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
    for fidx, mode in transitions[:20]:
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
    story.append(Paragraph("MISSILE LOCK BENCHMARK  [PYRAMID + ROI-CONSTRAINED]", s_title))
    story.append(Paragraph(f"Run ID: {run_id}", s_runid))
    story.append(Paragraph(f"Experiment: {exp_name}   |   {run_dt.strftime('%Y-%m-%d %H:%M:%S')}", s_runid))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor(C_RED), spaceAfter=8))
    story.append(Paragraph("Run Configuration", s_sec))

    tdata = [["Parameter","Value"],
             ["template_threshold",    str(det['template_threshold'])],
             ["orb_confirm_thresh",    str(det['orb_confirm_threshold'])],
             ["orb_ratio_test",        str(det['orb_ratio_test'])],
             ["orb_features",          str(det['orb_features'])],
             ["scales",                str(det['scales'])],
             ["zoom_pad",              str(det['zoom_pad'])],
             ["roi_pad",               str(det['roi_pad'])],
             ["lost_expand",           str(det['lost_expand'])],
             ["canny_low",             str(det['canny_low'])],
             ["canny_high",            str(det['canny_high'])],
             ["phase_min_resp",        str(det['phase_min_resp'])],
             ["pyramid_levels",        str(det['pyramid_levels'])],
             ["pyramid_coarse_thresh", str(det['pyramid_coarse_thresh'])],
             ["pyramid_refine_pad",    str(det['pyramid_refine_pad'])],
             ["phase_refresh_frames",  str(det['phase_refresh_frames'])],
             ["frame_step",            str(proc['frame_step'])],
             ["max_workers",           str(proc['max_workers'])]]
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
    print("  PI 5 ORB BENCHMARK — PYRAMID + ROI-CONSTRAINED [sequential]")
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

    VIDEO_PATH             = paths['video_path']
    REF_PATH               = paths['ref_path']
    OUTPUT_FOLDER          = paths['output_folder']
    LOG_FOLDER             = paths.get('log_folder', 'run_logs')
    TEMPLATE_THRESHOLD     = det['template_threshold']
    ORB_CONFIRM_THRESHOLD  = det['orb_confirm_threshold']
    ORB_RATIO_TEST         = det['orb_ratio_test']
    ORB_FEATURES           = det['orb_features']
    SCALES                 = det['scales']
    ZOOM_PAD               = det['zoom_pad']
    ROI_PAD                = det['roi_pad']
    LOST_EXPAND            = det['lost_expand']
    CANNY_LOW              = det['canny_low']
    CANNY_HIGH             = det['canny_high']
    PHASE_MIN_RESP         = det['phase_min_resp']
    PYRAMID_LEVELS         = det['pyramid_levels']
    PYRAMID_COARSE_THRESH  = det['pyramid_coarse_thresh']
    PYRAMID_REFINE_PAD     = det['pyramid_refine_pad']
    PHASE_REFRESH_FRAMES   = det['phase_refresh_frames']
    FRAME_STEP             = proc['frame_step']
    DISPLAY_SCALE          = disp['display_scale']
    REF_DISPLAY_WIDTH      = disp['ref_display_width']
    LOCK_COLOR             = tuple(disp['lock_color'])
    SEARCH_COLOR           = tuple(disp['search_color'])

    if not Path(REF_PATH).is_file():
        print(f"ERROR: ref image not found -> {REF_PATH}"); sys.exit(1)

    ref_bgr  = cv2.imread(REF_PATH)
    ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    ref_h, ref_w = ref_gray.shape

    orb_ref = cv2.ORB_create(nfeatures=ORB_FEATURES)
    _, des_ref = orb_ref.detectAndCompute(ref_gray, None)
    if des_ref is None or len(des_ref) == 0:
        print("ERROR: No ORB features in ref image"); sys.exit(1)

    # Pre-compute pyramid edge templates once at startup
    print(f"  Building pyramid templates  (levels={PYRAMID_LEVELS}, scales={SCALES})...")
    pyramid_templates = build_pyramid_templates(
        ref_gray, SCALES, CANNY_LOW, CANNY_HIGH, PYRAMID_LEVELS)
    print(f"  Reference  : {ref_w}x{ref_h}  |  {len(des_ref)} ORB features  "
          f"|  {len(pyramid_templates)} scales  |  {PYRAMID_LEVELS} pyramid levels")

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
          f"canny={CANNY_LOW}/{CANNY_HIGH}  phase_min={PHASE_MIN_RESP}")
    print(f"  Pyramid    : levels={PYRAMID_LEVELS}  coarse_thresh={PYRAMID_COARSE_THRESH}  "
          f"refine_pad={PYRAMID_REFINE_PAD}  phase_refresh={PHASE_REFRESH_FRAMES}\n")

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    os.makedirs(LOG_FOLDER,    exist_ok=True)

    timings     = []
    results_map = {}
    bgr_map     = {}
    track       = TrackContext()

    print("  Processing frames (sequential pyramid + ROI state machine)...")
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
            gray, ref_gray, des_ref, pyramid_templates,
            frame_idx, search_region,
            track.phase_ref, track.phase_center,
            TEMPLATE_THRESHOLD, ORB_CONFIRM_THRESHOLD,
            ORB_RATIO_TEST, ORB_FEATURES, ZOOM_PAD,
            CANNY_LOW, CANNY_HIGH, PHASE_MIN_RESP, ROI_PAD,
            PYRAMID_LEVELS, PYRAMID_COARSE_THRESH, PYRAMID_REFINE_PAD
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

        # ── Step 3: update tracking state ───────────────────────────────────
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
                track.lost_count      = 0
                track.confirmed_count += 1

                if track.state != TrackState.LOCKED:
                    # First lock acquisition
                    track.state = TrackState.LOCKED
                    print(f"\n  [LOCK] Acquired frame {frame_idx}  "
                          f"score={score:.3f}  matches={result['orb_matches']}")
                    track.phase_ref, track.phase_center = build_phase_ref(
                        gray, (rx1, ry1, rx2, ry2), ROI_PAD, fh, fw)
                    print(f"  [PHASE] Ref patch built  center={track.phase_center}  "
                          f"size={track.phase_ref.shape}")
                else:
                    # Already locked — periodic phase_ref refresh
                    if track.confirmed_count % PHASE_REFRESH_FRAMES == 0:
                        track.phase_ref, track.phase_center = build_phase_ref(
                            gray, (rx1, ry1, rx2, ry2), ROI_PAD, fh, fw)
                        print(f"\n  [PHASE] Ref refreshed  frame={frame_idx}  "
                              f"center={track.phase_center}  "
                              f"confirmed_count={track.confirmed_count}")
            else:
                # Template hit but ORB below threshold — tracker follows, no screenshot
                if track.state == TrackState.LOCKED:
                    pass  # stay LOCKED, coasting
        else:
            # Template failed entirely
            if track.state == TrackState.LOCKED:
                print(f"\n  [LOST] Lock lost at frame {frame_idx}  score={score:.3f}")
                track.state      = TrackState.LOST
                track.lost_count = 0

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
