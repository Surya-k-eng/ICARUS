######################################################################
# RUN ID      : 20260421_125600_6E8639ED
# DATETIME    : 2026-04-21 12:56:00
# EXPERIMENT  : pi5_orb_baseline
# SOURCE FILE : /home/admin/Desktop/cam/Benchmarker/test_cpu.py
######################################################################

#!/usr/bin/env python3
"""
PI 5 ORB DETECTION BENCHMARK — RESEARCH GRADE
===============================================
- All parameters driven by config.json
- Every run gets a unique RUN_ID (timestamp + short hex)
- Every run saves a timestamped .txt log with full config + results
- Every run saves a source code snapshot: code_snapshots/RUN_ID.py
- master_snapshots.txt accumulates ALL run snapshots in one file
- Template Matching + ORB verification on MP4 video
- Live GUI playback after benchmark (via VNC)
- Screenshot saving for confirmed locks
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
from dataclasses import dataclass
from typing import List
from datetime import datetime
from io import StringIO
import statistics
import uuid

CONFIG_PATH    = "config.json"
THIS_FILE      = os.path.abspath(__file__)
SNAPSHOT_DIR   = "code_snapshots"
MASTER_FILE    = "master_snapshots.txt"

# ==================== RUN ID ====================
def make_run_id(dt: datetime) -> str:
    """Unique ID: YYYYMMDD_HHMMSS_<8 hex chars>"""
    short = uuid.uuid4().hex[:8].upper()
    return f"{dt.strftime('%Y%m%d_%H%M%S')}_{short}"

# ==================== SNAPSHOT SAVE ====================
def save_code_snapshots(run_id: str, run_dt: datetime, cfg: dict):
    """
    1. Save this file as code_snapshots/<run_id>.py
    2. Append the full source to master_snapshots.txt
    """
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

    # Per-run snapshot
    snap_path = os.path.join(SNAPSHOT_DIR, f"{run_id}.py")
    with open(snap_path, 'w') as f:
        f.write(header)
        f.write(source)
    print(f"  [SNAPSHOT] Code snapshot saved -> {snap_path}")

    # Master accumulator
    separator = f"\n\n{'='*70}\n"
    with open(MASTER_FILE, 'a') as f:
        f.write(separator)
        f.write(header)
        f.write(source)
    print(f"  [SNAPSHOT] Appended to master  -> {os.path.abspath(MASTER_FILE)}")

    return snap_path

# ==================== LOAD CONFIG ====================
def load_config(path: str) -> dict:
    if not Path(path).is_file():
        print(f"ERROR: config not found -> {path}")
        sys.exit(1)
    with open(path) as f:
        cfg = json.load(f)
    print(f"  Config loaded from: {path}\n")
    return cfg

# ==================== TIMING STORE ====================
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

# ==================== WORKER ====================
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

def process_frame_bench(frame_gray, ref_gray, des_ref, scaled_templates, frame_idx):
    ref_h, ref_w = ref_gray.shape
    best_score   = 0.0
    best_pt      = None
    best_scale   = 1.0

    t0 = time.perf_counter()
    for scale, tmpl in scaled_templates:
        res = cv2.matchTemplate(frame_gray, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > best_score:
            best_score = max_val
            best_pt    = max_loc
            best_scale = scale
    template_ms = (time.perf_counter() - t0) * 1000

    orb_matches = 0
    roi_rect    = None
    t1 = time.perf_counter()

    if best_score > _TEMPLATE_THRESHOLD and best_pt is not None:
        x, y = best_pt
        sw   = int(ref_w * best_scale)
        sh   = int(ref_h * best_scale)
        rx1  = max(0, x - _ZOOM_PAD)
        ry1  = max(0, y - _ZOOM_PAD)
        rx2  = min(frame_gray.shape[1], x + sw + _ZOOM_PAD)
        ry2  = min(frame_gray.shape[0], y + sh + _ZOOM_PAD)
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

    result = {
        'best_score':  best_score,
        'orb_matches': orb_matches,
        'confirmed':   orb_matches >= _ORB_CONFIRM_THRESHOLD,
        'roi_rect':    roi_rect,
    }
    return frame_idx, result, template_ms, orb_ms


# ==================== REPORT BUILDER ====================
def build_report(cfg, timings, total_wall, total_frames, processed_frames,
                 video_fps, video_duration, run_dt, lock_count, run_id):

    buf = StringIO()

    def p(*args, **kwargs):
        print(*args, **kwargs, file=buf)
        print(*args, **kwargs)

    det   = cfg['detection']
    proc  = cfg['processing']
    paths = cfg['paths']
    meta  = cfg.get('run_meta', {})

    sep  = "=" * 70
    sep2 = "-" * 70

    def ms_stats(vals):
        if not vals:
            return "N/A"
        avg = statistics.mean(vals)
        sd  = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return f"avg={avg:.2f}ms  min={min(vals):.2f}ms  max={max(vals):.2f}ms  stdev={sd:.2f}ms"

    decode_vals  = [t.decode_ms      for t in timings]
    gray_vals    = [t.grayscale_ms   for t in timings]
    tmpl_vals    = [t.template_ms    for t in timings]
    orb_vals     = [t.orb_ms         for t in timings]
    total_vals   = [t.total_ms       for t in timings]
    confirmed    = [t for t in timings if t.confirmed]
    scores       = [t.template_score  for t in timings if t.template_score > 0]
    matches_list = [t.orb_matches     for t in timings if t.orb_matches    > 0]

    effective_fps = processed_frames / total_wall if total_wall > 0 else 0
    throughput    = total_frames     / total_wall if total_wall > 0 else 0

    p(f"\n{sep}")
    p(f"  PI 5 ORB DETECTION BENCHMARK REPORT")
    p(f"{sep}")

    p(f"\n  RUN INFO")
    p(f"{sep2}")
    p(f"  Run ID        : {run_id}")
    p(f"  Experiment    : {meta.get('experiment_name', 'unnamed')}")
    p(f"  Notes         : {meta.get('notes', '')}")
    p(f"  Run datetime  : {run_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    p(f"  Config file   : {os.path.abspath(CONFIG_PATH)}")
    p(f"  Code snapshot : {os.path.join(SNAPSHOT_DIR, run_id + '.py')}")
    p(f"  Master file   : {os.path.abspath(MASTER_FILE)}")

    p(f"\n  CONFIG USED")
    p(f"{sep2}")
    p(f"  video_path           : {paths['video_path']}")
    p(f"  ref_path             : {paths['ref_path']}")
    p(f"  template_threshold   : {det['template_threshold']}")
    p(f"  orb_confirm_thresh   : {det['orb_confirm_threshold']}")
    p(f"  orb_ratio_test       : {det['orb_ratio_test']}")
    p(f"  orb_features         : {det['orb_features']}")
    p(f"  scales               : {det['scales']}")
    p(f"  zoom_pad             : {det['zoom_pad']}")
    p(f"  frame_step           : {proc['frame_step']}")
    p(f"  max_workers          : {proc['max_workers']}")

    p(f"\n  SYSTEM")
    p(f"{sep2}")
    p(f"  Platform      : {platform.platform()}")
    p(f"  CPU cores     : {mp.cpu_count()}")
    p(f"  Python        : {platform.python_version()}")
    p(f"  OpenCV        : {cv2.__version__}")
    p(f"  Workers used  : {proc['max_workers']}")

    p(f"\n  VIDEO")
    p(f"{sep2}")
    p(f"  File          : {paths['video_path']}")
    p(f"  Duration      : {video_duration:.2f}s")
    p(f"  Source FPS    : {video_fps:.2f}")
    p(f"  Total frames  : {total_frames}")
    p(f"  Processed     : {processed_frames}  (1 in every {proc['frame_step']})")

    p(f"\n  THROUGHPUT")
    p(f"{sep2}")
    p(f"  Wall time         : {total_wall:.2f}s")
    p(f"  Effective FPS     : {effective_fps:.2f} fps")
    p(f"  Equiv. full FPS   : {throughput:.2f} fps")
    p(f"  Time vs realtime  : {(total_wall/video_duration)*100:.1f}%  "
      f"({'FASTER' if total_wall < video_duration else 'SLOWER'} than realtime)")

    p(f"\n  PER-OPERATION TIMING  (over {processed_frames} frames)")
    p(f"{sep2}")
    p(f"  Frame decode   : {ms_stats(decode_vals)}")
    p(f"  Grayscale cvt  : {ms_stats(gray_vals)}")
    p(f"  Template match : {ms_stats(tmpl_vals)}")
    p(f"  ORB detect     : {ms_stats(orb_vals)}")
    p(f"  Total/frame    : {ms_stats(total_vals)}")

    p(f"\n  DETECTION RESULTS")
    p(f"{sep2}")
    p(f"  Template hits (>{det['template_threshold']}) : {len(scores)} / {processed_frames}  "
      f"({100*len(scores)/processed_frames:.1f}%)")
    if scores:
        p(f"  Template score    : avg={statistics.mean(scores):.3f}  max={max(scores):.3f}  min={min(scores):.3f}")
    p(f"  ORB confirmed     : {len(confirmed)} / {processed_frames}  "
      f"({100*len(confirmed)/processed_frames:.1f}%)")
    if matches_list:
        p(f"  ORB matches       : avg={statistics.mean(matches_list):.1f}  max={max(matches_list)}  min={min(matches_list)}")
    p(f"  Screenshots saved : {lock_count}")

    p(f"\n  BOTTLENECK ANALYSIS")
    p(f"{sep2}")
    if total_vals:
        avg_total = statistics.mean(total_vals)
        ops = {
            "Frame decode  ": statistics.mean(decode_vals),
            "Grayscale cvt ": statistics.mean(gray_vals),
            "Template match": statistics.mean(tmpl_vals),
            "ORB detect    ": statistics.mean(orb_vals),
        }
        for name, val in sorted(ops.items(), key=lambda x: -x[1]):
            bar = "X" * int(40 * val / avg_total)
            pct = 100 * val / avg_total
            p(f"  {name} : {val:6.2f}ms  {pct:5.1f}%  {bar}")

    p(f"\n  TOP 5 SLOWEST FRAMES")
    p(f"{sep2}")
    for t in sorted(timings, key=lambda t: -t.total_ms)[:5]:
        p(f"  Frame {t.frame_idx:5d} : total={t.total_ms:.2f}ms  "
          f"tmpl={t.template_ms:.2f}ms  orb={t.orb_ms:.2f}ms  "
          f"score={t.template_score:.3f}  matches={t.orb_matches}  "
          f"{'LOCK' if t.confirmed else 'NO LOCK'}")

    p(f"\n  VERDICT")
    p(f"{sep2}")
    if effective_fps >= video_fps:
        p(f"  Pi 5 handles FRAME_STEP={proc['frame_step']} in real-time "
          f"({effective_fps:.1f} fps >= {video_fps:.1f} fps source)")
    else:
        needed = int(video_fps / effective_fps) + 1
        p(f"  Pi 5 at {effective_fps:.1f} fps below source {video_fps:.1f} fps. "
          f"Increase FRAME_STEP to ~{needed} for real-time.")
    p(f"\n{sep}\n")

    return buf.getvalue()


# ==================== MAIN ====================
def main():
    cfg    = load_config(CONFIG_PATH)
    run_dt = datetime.now()
    run_id = make_run_id(run_dt)

    print("=" * 70)
    print("  PI 5 ORB BENCHMARK — RESEARCH GRADE")
    print("=" * 70)
    print(f"  Run ID     : {run_id}")
    print(f"  Experiment : {cfg.get('run_meta', {}).get('experiment_name', 'unnamed')}")
    print(f"  Run time   : {run_dt.strftime('%Y-%m-%d %H:%M:%S')}\n")

    # Save code snapshots immediately at run start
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

    scaled_templates = [(s, cv2.resize(ref_gray, (int(ref_w*s), int(ref_h*s)))) for s in SCALES]
    ref_small = cv2.resize(ref_bgr, (REF_DISPLAY_WIDTH, int(REF_DISPLAY_WIDTH * ref_bgr.shape[0] / ref_bgr.shape[1])))
    print(f"  Reference  : {ref_w}x{ref_h}  |  {len(des_ref)} ORB features")

    if not Path(VIDEO_PATH).is_file():
        print(f"ERROR: video not found -> {VIDEO_PATH}"); sys.exit(1)

    cap = cv2.VideoCapture(VIDEO_PATH)
    video_fps      = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_duration = total_frames / video_fps
    print(f"  Video      : {total_frames} frames @ {video_fps:.2f} fps  ({video_duration:.2f}s)")
    print(f"  Processing : 1/{FRAME_STEP} frames  |  {MAX_WORKERS} workers\n")

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    os.makedirs(LOG_FOLDER, exist_ok=True)

    print("  Reading frames...")
    all_frames = []
    frame_idx  = 0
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
        all_frames.append((frame_idx, bgr.copy(), gray, decode_ms, gray_ms))
    cap.release()

    processed   = len(all_frames)
    bgr_map     = {f[0]: f[1] for f in all_frames}
    timings     = []
    results_map = {}
    print(f"  Frames to process : {processed}\n")
    print("  Running parallel ORB benchmark...")

    wall_start = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=MAX_WORKERS,
        initializer=init_worker,
        initargs=(TEMPLATE_THRESHOLD, ORB_CONFIRM_THRESHOLD, ORB_RATIO_TEST, ORB_FEATURES, ZOOM_PAD)
    ) as executor:
        futures = {}
        for (fidx, bgr, gray, dec_ms, g_ms) in all_frames:
            fut = executor.submit(process_frame_bench, gray, ref_gray, des_ref, scaled_templates, fidx)
            futures[fut] = (fidx, dec_ms, g_ms)

        done = 0
        for future in as_completed(futures):
            fidx, dec_ms, g_ms = futures[future]
            try:
                _, result, tmpl_ms, orb_ms = future.result()
                total_ms = dec_ms + g_ms + tmpl_ms + orb_ms
                t = FrameTiming(
                    frame_idx=fidx, decode_ms=dec_ms, grayscale_ms=g_ms,
                    template_ms=tmpl_ms, orb_ms=orb_ms, total_ms=total_ms,
                    template_score=result['best_score'], orb_matches=result['orb_matches'],
                    confirmed=result['confirmed'],
                )
                timings.append(t)
                results_map[fidx] = result
                done += 1
                if done % 20 == 0 or done == processed:
                    print(f"    {done}/{processed} frames done...", end="\r")
            except Exception as e:
                print(f"\n  Frame {fidx} error: {e}")

    total_wall = time.perf_counter() - wall_start
    print(f"\n  Done in {total_wall:.2f}s\n")

    # Save screenshots
    out_dir    = os.path.abspath(OUTPUT_FOLDER)
    lock_count = 0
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
        display[10:10+rh, xoff:xoff+rw] = ref_small
        cv2.putText(display, f"[{run_id}] Frame {t.frame_idx}  Score:{t.template_score:.2f}  Matches:{t.orb_matches}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(display, f"tmpl:{t.template_ms:.1f}ms  orb:{t.orb_ms:.1f}ms  total:{t.total_ms:.1f}ms",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        fname = os.path.join(out_dir, f"{run_id}_frame{t.frame_idx:04d}_lock.png")
        if cv2.imwrite(fname, display):
            lock_count += 1
            print(f"  [Frame {t.frame_idx}] Lock saved -> {fname}")
        else:
            print(f"  ERROR: imwrite failed for frame {t.frame_idx}")
    print(f"\n  {lock_count} screenshots saved\n")

    # Build report + save log
    timings.sort(key=lambda t: t.frame_idx)
    report_str = build_report(cfg, timings, total_wall, total_frames, processed,
                               video_fps, video_duration, run_dt, lock_count, run_id)

    exp_name  = cfg.get('run_meta', {}).get('experiment_name', 'bench')
    log_fname = os.path.join(LOG_FOLDER, f"{run_id}_{exp_name}.txt")
    with open(log_fname, 'w') as f:
        f.write(f"RUN ID: {run_id}\n{'='*70}\n\n")
        f.write(f"CONFIG USED\n{'='*70}\n")
        f.write(json.dumps(cfg, indent=2))
        f.write(f"\n\n{'='*70}\n")
        f.write(report_str)
    print(f"\n  Run log saved -> {log_fname}\n")

    # Live GUI playback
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
            result  = results_map[fidx]
            display = bgr.copy()
            t       = timing_map.get(fidx)
            if result['roi_rect'] is not None:
                rx1, ry1, rx2, ry2 = result['roi_rect']
                color = LOCK_COLOR if result['orb_matches'] >= ORB_CONFIRM_THRESHOLD else SEARCH_COLOR
                cv2.rectangle(display, (rx1, ry1), (rx2, ry2), color, 3)
            rh, rw = ref_small.shape[:2]
            xoff = display.shape[1] - rw - 10
            display[10:10+rh, xoff:xoff+rw] = ref_small
            cv2.putText(display,
                        f"[{run_id}] Frame {fidx}/{total_frames}  Score:{result['best_score']:.2f}  Matches:{result['orb_matches']}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            if t:
                cv2.putText(display, f"tmpl:{t.template_ms:.1f}ms  orb:{t.orb_ms:.1f}ms  STEP:{FRAME_STEP}",
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            display = np.zeros_like(bgr)
            h, w = display.shape[:2]
            cv2.putText(display, "FRAME SKIPPED", (w//2-140, h//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (70, 70, 70), 2)
            cv2.putText(display, f"Frame {fidx}/{total_frames}  1-in-{FRAME_STEP}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 2)

        small = cv2.resize(display, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)
        cv2.imshow("MISSILE LOCK BENCHMARK", small)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord(' '):
            cv2.waitKey(0)

    cap2.release()
    cv2.destroyAllWindows()
    print("Playback finished.")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
