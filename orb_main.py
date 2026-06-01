"""
orb_main.py
═══════════
Entry point for the ORB locking stack.

Three modes
───────────
  bench-video   Run ORBLocker on a video file. Saves lock screenshots +
                timing report + PDF.
                Usage:
                    python orb_main.py --mode bench-video
                    python orb_main.py --mode bench-video --config config.json

  bench-live    Run ORBLocker on a live Pi camera feed.
                Saves lock screenshots + optional PDF at end.
                Usage:
                    python orb_main.py --mode bench-live --cam 0
                    python orb_main.py --mode bench-live --cam 1

  run-live      Navigation mode. No PDF. Minimal overhead per frame.
                Usage:
                    python orb_main.py --mode run-live --ref ref.jpg --cam 1

Camera backend
──────────────
Uses picamera2 for Pi cameras (ov5647, imx296, etc).
Falls back to cv2.VideoCapture for USB cameras.
Auto-detected — no config needed.
"""

import argparse
import json
import logging
import os
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
import yaml

import cv2
import numpy as np

from orb_core import ORBLocker, SeedManager, TrackState, MissionState

# ── logging ───────────────────────────────────────────────────────────────────

LOG_RECORDS: list[str] = []


class _ListHandler(logging.Handler):
    def emit(self, record):
        LOG_RECORDS.append(self.format(record))


_fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
_lh  = _ListHandler()
_lh.setFormatter(_fmt)
log  = logging.getLogger("orb_main")
log.setLevel(logging.DEBUG)
log.addHandler(_lh)
log.addHandler(logging.StreamHandler(sys.stdout))


# ─────────────────────────────────────────────────────────────────────────────
# Camera abstraction — picamera2 or cv2.VideoCapture
# ─────────────────────────────────────────────────────────────────────────────

class PiCamCapture:
    """
    Thin wrapper around picamera2 matching the read() interface
    so the rest of the code works identically for Pi cameras and USB cams.
    """
    def __init__(self, cam_index: int, width: int = 640, height: int = 480):
        from picamera2 import Picamera2
        self._cam = Picamera2(cam_index)
        cfg = self._cam.create_preview_configuration(
            main={"size": (width, height), "format": "RGB888"}
        )
        self._cam.configure(cfg)
        self._cam.start()
        time.sleep(0.5)
        log.info(f"picamera2 opened — index={cam_index}  {width}×{height}")

    def read(self):
        """Returns (True, bgr_frame) — same interface as cv2.VideoCapture."""
        try:
            frame = self._cam.capture_array()
            bgr   = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            return True, bgr
        except Exception as e:
            log.warning(f"picamera2 read error: {e}")
            return False, None

    def isOpened(self):
        return True

    def release(self):
        try:
            self._cam.stop()
            self._cam.close()
            log.info("picamera2 closed")
        except Exception:
            pass


def _open_camera(cam_index: int,
                 width: int = 640,
                 height: int = 480,
                 force_picam: bool = False):
    """
    Open a camera — tries picamera2 first, falls back to cv2.VideoCapture.

    Returns a camera object with .read() → (bool, bgr) and .release() interface.
    """
    if force_picam:
        return PiCamCapture(cam_index, width, height)

    # Try picamera2 first — Pi cameras won't work with cv2.VideoCapture
    try:
        from picamera2 import Picamera2
        info = Picamera2.global_camera_info()
        if any(i['Num'] == cam_index for i in info):
            log.info(f"Detected Pi camera at index {cam_index} — using picamera2")
            return PiCamCapture(cam_index, width, height)
    except Exception:
        pass

    # Fall back to cv2 for USB cameras
    log.info(f"Using cv2.VideoCapture for camera {cam_index}")
    cap = cv2.VideoCapture(cam_index, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_index)
    return cap


# ─────────────────────────────────────────────────────────────────────────────
# Config loader
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_DET_CFG = {
    "roi_pad":               120,
    "lost_expand":           3,
    "canny_low":             50,
    "canny_high":            150,
    "phase_min_resp":        0.005,
    "pyramid_levels":        2,
    "pyramid_coarse_thresh": 0.15,
    "pyramid_refine_pad":    30,
    "phase_refresh_frames":  15,
    "template_threshold":    0.25,
    "orb_confirm_threshold": 8,
    "orb_ratio_test":        0.75,
    "orb_features":          500,
    "scales":                [1.0],
    "zoom_pad":              20,
}


def load_config(path: str) -> dict:
    if not Path(path).is_file():
        log.error(f"Config not found: {path}")
        sys.exit(1)
    with open(path) as f:
        cfg = yaml.safe_load(f)
    det = cfg.setdefault('detection', {})
    for k, v in DEFAULT_DET_CFG.items():
        det.setdefault(k, v)
    return cfg


def _make_locker(cfg: dict, ref_path: str) -> ORBLocker:
    """Wrap single ref_path in SeedManager and return ORBLocker."""
    seed_manager = SeedManager([ref_path])
    return ORBLocker(cfg, seed_manager=seed_manager)


# ─────────────────────────────────────────────────────────────────────────────
# Navigation stub — run-live mode
# ─────────────────────────────────────────────────────────────────────────────

def navigate(result: dict, cfg: dict) -> dict:
    """Navigation stub — fill when FC interface is ready."""
    state = result['state']
    if state == TrackState.LOCKED and result['confirmed']:
        action = 'locked'
    elif state == TrackState.LOST:
        action = 'lost'
    elif state == TrackState.SEARCHING:
        action = 'searching'
    else:
        action = 'approach'

    return {
        'action'     : action,
        'lock_box'   : result.get('lock_box'),
        'score'      : result.get('best_score', 0.0),
        'orb_matches': result.get('orb_matches', 0),
        'state'      : state,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Mode 1 — bench-video
# ─────────────────────────────────────────────────────────────────────────────

def run_bench_video(cfg: dict, config_path: str = ''):
    """Classic benchmark: video file → per-frame ORB locking → PDF + screenshots."""
    from orb_reporter import build_orb_pdf

    paths         = cfg.get('paths', {})
    proc          = cfg.get('processing', {})
    VIDEO_PATH    = paths.get('video_path', '')
    REF_PATH      = paths.get('ref_path', '')
    OUTPUT_FOLDER = paths.get('output_folder', 'output')
    LOG_FOLDER    = paths.get('log_folder', 'run_logs')
    FRAME_STEP    = proc.get('frame_step', 1)

    run_id = str(uuid.uuid4())[:8].upper()
    run_dt = datetime.now()

    log.info("=" * 60)
    log.info(f"  Mode   : bench-video")
    log.info(f"  Run ID : {run_id}")
    log.info(f"  Video  : {VIDEO_PATH}")
    log.info(f"  Ref    : {REF_PATH}")
    log.info("=" * 60)

    for p in [VIDEO_PATH, REF_PATH]:
        if not Path(p).is_file():
            log.error(f"File not found: {p}")
            sys.exit(1)

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    os.makedirs(LOG_FOLDER,    exist_ok=True)

    locker       = _make_locker(cfg, REF_PATH)
    cap          = cv2.VideoCapture(VIDEO_PATH)
    video_fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_dur    = total_frames / video_fps

    log.info(f"  Video  : {total_frames} frames @ {video_fps:.2f} fps ({video_dur:.2f}s)")
    log.info(f"  Step   : 1/{FRAME_STEP}")

    timings    = []
    lock_paths = []
    lock_count = 0
    frame_idx  = 0
    processed  = 0
    wall_start = time.perf_counter()

    while True:
        t0 = time.perf_counter()
        ret, bgr = cap.read()
        decode_ms = (time.perf_counter() - t0) * 1000
        if not ret:
            break
        frame_idx += 1
        if frame_idx % FRAME_STEP != 0:
            continue

        t1      = time.perf_counter()
        gray    = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray_ms = (time.perf_counter() - t1) * 1000

        result    = locker.process_frame(gray)
        processed += 1

        timings.append({
            'frame_idx'     : frame_idx,
            'decode_ms'     : round(decode_ms, 2),
            'gray_ms'       : round(gray_ms,   2),
            'template_ms'   : result['t_template_ms'],
            'orb_ms'        : result['t_orb_ms'],
            'total_ms'      : result['t_total_ms'],
            'template_score': result['best_score'],
            'orb_matches'   : result['orb_matches'],
            'confirmed'     : result['confirmed'],
            'search_mode'   : result['search_mode'],
            'state'         : result['state'].name,
        })

        if result['confirmed'] and result['lock_box'] is not None:
            display = locker.draw_annotated(bgr, result)
            fname   = os.path.join(OUTPUT_FOLDER,
                                   f"{run_id}_frame{frame_idx:05d}_lock.png")
            if cv2.imwrite(fname, display):
                lock_count += 1
                lock_paths.append(fname)

        if processed % 50 == 0:
            log.info(f"  {processed}/{total_frames // FRAME_STEP} frames  "
                     f"state={result['state'].name}  "
                     f"total={result['t_total_ms']:.1f}ms")

    cap.release()
    total_wall = time.perf_counter() - wall_start
    log.info(f"  Done: {processed} frames in {total_wall:.2f}s "
             f"({processed / total_wall:.1f} fps)")
    log.info(f"  Locks confirmed: {lock_count}")

    pdf_path = os.path.join(LOG_FOLDER, f"{run_id}_orb_report.pdf")
    build_orb_pdf(
        run_id=run_id, run_dt=run_dt, cfg=cfg,
        ref_path=REF_PATH, lock_paths=lock_paths,
        timings=timings, total_wall=total_wall,
        total_frames=total_frames, processed_frames=processed,
        video_fps=video_fps, video_duration=video_dur,
        out_path=pdf_path, log_records=LOG_RECORDS,
    )
    log.info(f"  PDF → {pdf_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Mode 2 — bench-live
# ─────────────────────────────────────────────────────────────────────────────

def run_bench_live(cfg: dict, cam_index: int = 1, config_path: str = ''):
    """
    Benchmark ORBLocker against a live Pi camera feed.
    Press Q to quit. Saves lock screenshots + optional PDF.
    """
    from orb_reporter import build_orb_pdf

    paths         = cfg.get('paths', {})
    REF_PATH      = paths.get('ref_path', '')
    OUTPUT_FOLDER = paths.get('output_folder', 'output')
    LOG_FOLDER    = paths.get('log_folder', 'run_logs')

    run_id = str(uuid.uuid4())[:8].upper()
    run_dt = datetime.now()

    log.info("=" * 60)
    log.info(f"  Mode   : bench-live")
    log.info(f"  Run ID : {run_id}")
    log.info(f"  Camera : {cam_index}")
    log.info(f"  Ref    : {REF_PATH}")
    log.info("=" * 60)

    if not Path(REF_PATH).is_file():
        log.error(f"Reference not found: {REF_PATH}")
        sys.exit(1)

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    os.makedirs(LOG_FOLDER,    exist_ok=True)

    locker = _make_locker(cfg, REF_PATH)
    cap    = _open_camera(cam_index)

    if not cap.isOpened():
        log.error(f"Cannot open camera {cam_index}")
        sys.exit(1)

    timings    = []
    lock_paths = []
    lock_count = 0
    frame_idx  = 0
    wall_start = time.perf_counter()

    try:
        while True:
            ret, bgr = cap.read()
            if not ret or bgr is None:
                time.sleep(0.02)
                continue

            frame_idx += 1
            gray   = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            result = locker.process_frame(gray)

            timings.append({
                'frame_idx'     : frame_idx,
                'template_ms'   : result['t_template_ms'],
                'orb_ms'        : result['t_orb_ms'],
                'total_ms'      : result['t_total_ms'],
                'template_score': result['best_score'],
                'orb_matches'   : result['orb_matches'],
                'confirmed'     : result['confirmed'],
                'search_mode'   : result['search_mode'],
                'state'         : result['state'].name,
                'decode_ms'     : 0.0,
                'gray_ms'       : 0.0,
            })

            if result['confirmed'] and result['lock_box'] is not None:
                display = locker.draw_annotated(bgr, result)
                fname   = os.path.join(OUTPUT_FOLDER,
                                       f"{run_id}_frame{frame_idx:05d}_lock.png")
                if cv2.imwrite(fname, display):
                    lock_count += 1
                    lock_paths.append(fname)

            disp = locker.draw_annotated(bgr, result)
            cv2.putText(
                disp,
                f"BENCH-LIVE  frame:{frame_idx}  "
                f"locks:{lock_count}  "
                f"state:{result['state'].name}  Q=quit",
                (8, disp.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1
            )
            cv2.imshow("orb bench-live", disp)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()

    total_wall = time.perf_counter() - wall_start
    log.info(f"  bench-live done: {frame_idx} frames  {total_wall:.1f}s  "
             f"{frame_idx / max(total_wall, 0.001):.1f} fps  locks={lock_count}")

    if cfg.get('bench_live_save_pdf', True) and timings:
        pdf_path = os.path.join(LOG_FOLDER, f"{run_id}_orb_live_report.pdf")
        build_orb_pdf(
            run_id=run_id, run_dt=run_dt, cfg=cfg,
            ref_path=REF_PATH, lock_paths=lock_paths,
            timings=timings, total_wall=total_wall,
            total_frames=frame_idx, processed_frames=frame_idx,
            video_fps=30.0, video_duration=total_wall,
            out_path=pdf_path, log_records=LOG_RECORDS,
        )
        log.info(f"  PDF → {pdf_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Mode 3 — run-live (navigation)
# ─────────────────────────────────────────────────────────────────────────────

def run_live(cfg: dict,
             ref_path: str,
             cam_index: int = 1,
             hint_source=None):
    """
    Navigation mode. No PDF. Minimal overhead per frame.
    Controls: Q=quit  S=snapshot  R=reset state machine
    """
    run_id   = str(uuid.uuid4())[:8].upper()
    out_dir  = Path(cfg.get('paths', {}).get('output_folder', 'output'))
    snap_dir = out_dir / 'snapshots'
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info(f"  Mode      : run-live (navigation)")
    log.info(f"  Run ID    : {run_id}")
    log.info(f"  Ref       : {ref_path}")
    log.info(f"  Camera    : {cam_index}")
    log.info(f"  LoFTR hint: {'YES' if hint_source else 'NO'}")
    log.info("=" * 60)

    locker = _make_locker(cfg, ref_path)
    cap    = _open_camera(cam_index)

    if not cap.isOpened():
        log.error(f"Cannot open camera {cam_index}")
        sys.exit(1)

    frame_count = 0
    t_start     = time.perf_counter()
    log_every   = int(cfg.get('nav_log_every_n_frames', 10))

    try:
        while True:
            ret, bgr = cap.read()
            if not ret or bgr is None:
                time.sleep(0.02)
                continue

            frame_count += 1
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

            hint_box = None
            if hint_source is not None:
                try:
                    hint_box = hint_source()
                except Exception:
                    hint_box = None

            result  = locker.process_frame(gray, hint_box=hint_box)
            command = navigate(result, cfg)

            if frame_count % log_every == 0:
                elapsed = time.perf_counter() - t_start
                fps     = frame_count / max(elapsed, 0.001)
                log.info(
                    f"  frame={frame_count}  fps={fps:.1f}  "
                    f"action={command['action']}  "
                    f"state={result['state'].name}  "
                    f"score={result['best_score']:.3f}  "
                    f"matches={result['orb_matches']}  "
                    f"total={result['t_total_ms']:.1f}ms"
                )

            disp = locker.draw_annotated(bgr, result)
            action_colour = {
                'locked'   : (0,   255,   0),
                'approach' : (0,   200, 255),
                'searching': (255, 200,   0),
                'lost'     : (0,     0, 255),
            }.get(command['action'], (200, 200, 200))

            cv2.putText(
                disp,
                f"NAV: {command['action'].upper()}  "
                f"hint:{'Y' if hint_box else 'N'}  "
                f"frame:{frame_count}  Q=quit  S=snap  R=reset",
                (8, disp.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, action_colour, 1
            )
            cv2.imshow("orb run-live", disp)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('s'):
                snap = snap_dir / f"snap_{run_id}_{frame_count:06d}.jpg"
                cv2.imwrite(str(snap), disp, [cv2.IMWRITE_JPEG_QUALITY, 95])
                log.info(f"  Snapshot → {snap}")
            elif key == ord('r'):
                locker.reset()
                log.info("  State machine reset → SEARCHING")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        elapsed = time.perf_counter() - t_start
        fps     = frame_count / max(elapsed, 0.001)
        log.info(f"  run-live ended  frames={frame_count}  "
                 f"time={elapsed:.1f}s  fps={fps:.1f}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args():
    parser = argparse.ArgumentParser(
        description="ORB locker — bench-video | bench-live | run-live"
    )
    parser.add_argument('--mode',
                        choices=['bench-video', 'bench-live', 'run-live'],
                        default='bench-video')
    parser.add_argument('--config', default='config.json')
    parser.add_argument('--ref',    default=None,
                        help='Reference image path (overrides config ref_path)')
    parser.add_argument('--cam',    type=int, default=0)
    return parser.parse_args()


def main():
    args = _parse_args()
    cfg  = load_config(args.config)

    if args.ref:
        cfg.setdefault('paths', {})['ref_path'] = args.ref

    if args.mode == 'bench-video':
        run_bench_video(cfg, config_path=args.config)

    elif args.mode == 'bench-live':
        run_bench_live(cfg, cam_index=args.cam, config_path=args.config)

    elif args.mode == 'run-live':
        ref = (args.ref
               or cfg.get('paths', {}).get('ref_path')
               or cfg.get('default_ref'))
        if not ref:
            print("ERROR: --ref required for run-live "
                  "(or set paths.ref_path in config.json)")
            sys.exit(1)
        run_live(cfg, ref_path=ref, cam_index=args.cam)


if __name__ == '__main__':
    main()
