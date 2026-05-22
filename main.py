"""
main.py
═══════
Entry point for the drone LoFTR stack.

Three modes
───────────
  bench-video   Run LoFTR on seed images vs a static scene file.
                Saves annotated images + heatmaps + PDF report.
                Usage:
                    python main.py --mode bench-video
                    python main.py --mode bench-video --config my.yaml

  bench-live    Run LoFTR on seed images vs live webcam frames.
                Each grabbed frame becomes the scene; seeds cycled in a loop.
                Saves annotated display + optional PDF at end.
                Usage:
                    python main.py --mode bench-live
                    python main.py --mode bench-live --cam 0

  run-live      Navigation mode. Webcam frames matched against a loaded seed.
                Results fed to navigate() — currently stubbed, fills next.
                No PDF. Press Q to quit, S to save a snapshot.
                Usage:
                    python main.py --mode run-live --seed path/to/seed.jpg

Can also be imported and called programmatically:
    from main import run_bench_video, run_bench_live, run_live
"""

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import yaml

from loftr_core import Benchmarker

# ── logging ──────────────────────────────────────────────────────────────────

LOG_RECORDS: list[str] = []


class _ListHandler(logging.Handler):
    def emit(self, record):
        LOG_RECORDS.append(self.format(record))


_fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
_lh  = _ListHandler()
_lh.setFormatter(_fmt)
log  = logging.getLogger("main")
log.setLevel(logging.DEBUG)
log.addHandler(_lh)
log.addHandler(logging.StreamHandler(sys.stdout))


# ─────────────────────────────────────────────────────────────────────────────
# Source self-export  (unchanged from v5)
# ─────────────────────────────────────────────────────────────────────────────

def _export_source(run_id: str, cfg: dict, out_dir: Path):
    src_path = Path(__file__).resolve()
    dst_path = out_dir / f"source_{run_id}.py"
    cfg_json = json.dumps(cfg, sort_keys=True, default=str)
    cfg_hash = hashlib.sha256(cfg_json.encode()).hexdigest()[:16]
    stamp = (
        f"# Run ID    : {run_id}\n"
        f"# Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"# Config SHA256 (first 16): {cfg_hash}\n\n"
    )
    try:
        original = src_path.read_text(encoding='utf-8')
        dst_path.write_text(stamp + original, encoding='utf-8')
        log.info(f"Source exported → {dst_path}")
    except Exception as e:
        log.warning(f"Source export failed: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Navigation stub  — run-live mode
# ─────────────────────────────────────────────────────────────────────────────

def navigate(result: dict, cfg: dict) -> dict:
    """
    Navigation decision function — called every frame in run-live mode.

    Currently a stub that returns a no-op command dict.
    Fill this in when the FC interface is ready.

    Parameters
    ----------
    result : detection result dict from Benchmarker.process_frame()
    cfg    : full config dict

    Returns
    -------
    command : dict with at minimum:
        'action'     : str  — 'hover' | 'approach' | 'lock' | 'return' | 'lost'
        'confidence' : float
        'coords'     : (x, y, w, h) | None   — bounding box in scene pixels
        'score'      : float
    """
    # ── STUB ──────────────────────────────────────────────────────────────────
    # Replace the body below with real FC commands.
    # Suggested structure:
    #
    #   if not result['detected']:
    #       return {'action': 'lost', ...}
    #
    #   if result['score'] >= cfg.get('nav_lock_threshold', 75):
    #       x, y, w, h = result['box']
    #       cx = x + w // 2  # target centre in scene pixels
    #       cy = y + h // 2
    #       # → send FC command to centre drone on (cx, cy)
    #       return {'action': 'lock', 'coords': result['box'], ...}
    #
    #   if result['score'] >= cfg.get('nav_approach_threshold', 45):
    #       return {'action': 'approach', ...}
    #
    #   return {'action': 'hover', ...}
    # ─────────────────────────────────────────────────────────────────────────

    action = 'lost'
    if result.get('detected'):
        score = result.get('score', 0.0)
        if score >= cfg.get('nav_lock_threshold', 75):
            action = 'lock'
        elif score >= cfg.get('nav_approach_threshold', 45):
            action = 'approach'
        else:
            action = 'hover'

    return {
        'action'     : action,
        'confidence' : result.get('score', 0.0),
        'coords'     : result.get('box'),
        'score'      : result.get('score', 0.0),
        'n_inliers'  : result.get('n_inliers', 0),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Mode 1 — bench-video
# ─────────────────────────────────────────────────────────────────────────────

def run_bench_video(cfg: dict, config_path: str = ''):
    """
    Classic benchmark: static scene image + seed files → PDF report.

    Mirrors the original benchmarker_loftr_v5.py main() behaviour,
    but PDF + scoring live in reporter.py, not here.
    """
    from reporter import build_pdf   # lazy import — only bench modes need it

    run_id      = str(uuid.uuid4())[:8].upper()
    out_dir     = Path(cfg['output_dir'])
    ann_dir     = out_dir / 'annotated'
    heatmap_dir = out_dir / 'heatmaps' if cfg.get('export_heatmap', True) else None

    out_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    if heatmap_dir:
        heatmap_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info(f"  Mode        : bench-video")
    log.info(f"  Run ID      : {run_id}")
    log.info(f"  Config      : {config_path}")
    log.info("=" * 60)

    scene_path = cfg['scene_image']
    if not Path(scene_path).exists():
        log.error(f"Scene not found: {scene_path}")
        sys.exit(1)

    seeds_dir  = Path(cfg['seeds_dir'])
    exts       = {'.jpg', '.jpeg', '.png', '.bmp'}
    seed_files = sorted(
        [p for p in seeds_dir.iterdir() if p.suffix.lower() in exts],
        key=lambda p: [int(c) if c.isdigit() else c
                       for c in re.split(r'(\d+)', p.stem)]
    )
    if not seed_files:
        log.error(f"No seed images in {seeds_dir}")
        sys.exit(1)
    log.info(f"Seeds: {[p.name for p in seed_files]}")

    bench       = Benchmarker(cfg, scene_path)
    t_run_start = time.time()
    all_results = []

    for i, sp in enumerate(seed_files, 1):
        log.info(f"--- Seed {i}/{len(seed_files)}: {sp.name} ---")
        result = bench.process_seed(str(sp), heatmap_dir=heatmap_dir)

        ann = bench.draw_annotated_scene(result)
        ann_out = ann_dir / f"{result['seed_name']}.jpg"
        cv2.imwrite(str(ann_out), ann, [cv2.IMWRITE_JPEG_QUALITY, 95])
        log.info(f"  Annotated → {ann_out}")
        all_results.append(result)

    t_run_total = time.time() - t_run_start
    log.info(f"All seeds done in {t_run_total:.1f} s")

    pdf_path = out_dir / f"benchmark_{run_id}.pdf"
    log.info(f"Building PDF → {pdf_path}")
    build_pdf(
        run_id, cfg, all_results, bench,
        str(pdf_path), str(ann_dir), t_run_total,
        config_path=config_path,
        log_records=LOG_RECORDS,
    )
    log.info(f"PDF saved: {pdf_path}")
    _export_source(run_id, cfg, out_dir)
    log.info("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# Mode 2 — bench-live
# ─────────────────────────────────────────────────────────────────────────────

def run_bench_live(cfg: dict, cam_index: int = 0, config_path: str = ''):
    """
    Benchmark against a live webcam feed.

    Each grabbed frame becomes the scene. Seeds are cycled one at a time;
    each seed runs for `bench_live_frames_per_seed` frames (default 30)
    before switching to the next.

    Press Q to quit early. Optionally saves a PDF at the end.
    """
    from reporter import build_pdf

    run_id      = str(uuid.uuid4())[:8].upper()
    out_dir     = Path(cfg['output_dir'])
    ann_dir     = out_dir / 'annotated_live'
    heatmap_dir = out_dir / 'heatmaps_live' if cfg.get('export_heatmap', False) else None
    out_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    if heatmap_dir:
        heatmap_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info(f"  Mode        : bench-live")
    log.info(f"  Run ID      : {run_id}")
    log.info(f"  Camera      : {cam_index}")
    log.info("=" * 60)

    seeds_dir  = Path(cfg['seeds_dir'])
    exts       = {'.jpg', '.jpeg', '.png', '.bmp'}
    seed_files = sorted(
        [p for p in seeds_dir.iterdir() if p.suffix.lower() in exts],
        key=lambda p: [int(c) if c.isdigit() else c
                       for c in re.split(r'(\d+)', p.stem)]
    )
    if not seed_files:
        log.error(f"No seed images in {seeds_dir}")
        sys.exit(1)

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        log.error(f"Cannot open camera {cam_index}")
        sys.exit(1)

    frames_per_seed = int(cfg.get('bench_live_frames_per_seed', 30))
    bench           = Benchmarker(cfg)          # no static scene — set per frame
    all_results     = []
    t_run_start     = time.time()

    try:
        for seed_path in seed_files:
            bench.set_seed(str(seed_path))
            seed_name = seed_path.stem
            log.info(f"--- Seed: {seed_name}  ({frames_per_seed} frames) ---")

            for frame_idx in range(frames_per_seed):
                ret, frame = cap.read()
                if not ret:
                    log.warning("Camera read failed — skipping frame")
                    continue

                result = bench.process_frame(frame, heatmap_dir=heatmap_dir)
                all_results.append(result)

                # Show annotated display
                disp = bench.draw_annotated_scene(result)
                cv2.putText(
                    disp,
                    f"BENCH-LIVE  seed:{seed_name}  "
                    f"frame:{frame_idx + 1}/{frames_per_seed}  "
                    f"score:{result['score']:.1f}",
                    (8, disp.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1
                )
                cv2.imshow("bench-live", disp)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    log.info("Quit key — stopping early")
                    raise KeyboardInterrupt

            # Save last annotated frame per seed
            ann_out = ann_dir / f"{seed_name}_last.jpg"
            cv2.imwrite(str(ann_out), disp, [cv2.IMWRITE_JPEG_QUALITY, 90])

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()

    t_run_total = time.time() - t_run_start
    log.info(f"bench-live done in {t_run_total:.1f} s  ({len(all_results)} frames)")

    if cfg.get('bench_live_save_pdf', True) and all_results:
        pdf_path = out_dir / f"benchmark_live_{run_id}.pdf"
        log.info(f"Building PDF → {pdf_path}")
        build_pdf(
            run_id, cfg, all_results, bench,
            str(pdf_path), str(ann_dir), t_run_total,
            config_path=config_path,
            log_records=LOG_RECORDS,
        )
        log.info(f"PDF saved: {pdf_path}")
    _export_source(run_id, cfg, out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# Mode 3 — run-live  (navigation)
# ─────────────────────────────────────────────────────────────────────────────

def run_live(cfg: dict, seed_path: str, cam_index: int = 0):
    """
    Navigation mode. No PDF. Minimal overhead per frame.

    Each webcam frame is matched against the loaded seed.
    Result → navigate() → command dict.

    Controls
    ────────
    Q   quit
    S   save snapshot of current annotated frame to output_dir/snapshots/
    """
    run_id      = str(uuid.uuid4())[:8].upper()
    out_dir     = Path(cfg['output_dir'])
    snap_dir    = out_dir / 'snapshots'
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info(f"  Mode        : run-live (navigation)")
    log.info(f"  Run ID      : {run_id}")
    log.info(f"  Seed        : {seed_path}")
    log.info(f"  Camera      : {cam_index}")
    log.info("=" * 60)

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        log.error(f"Cannot open camera {cam_index}")
        sys.exit(1)

    bench = Benchmarker(cfg)
    bench.set_seed(seed_path)

    frame_count = 0
    t_start     = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                log.warning("Camera read failed")
                time.sleep(0.05)
                continue

            result  = bench.process_frame(frame)          # no heatmap in nav mode
            command = navigate(result, cfg)
            frame_count += 1

            # ── console log (every N frames to avoid spam) ────────────────────
            log_every = int(cfg.get('nav_log_every_n_frames', 10))
            if frame_count % log_every == 0:
                elapsed = time.time() - t_start
                fps     = frame_count / elapsed if elapsed > 0 else 0
                log.info(
                    f"  frame={frame_count}  fps={fps:.1f}  "
                    f"action={command['action']}  "
                    f"score={command['score']:.1f}  "
                    f"inliers={command['n_inliers']}"
                )

            # ── display ───────────────────────────────────────────────────────
            disp = bench.draw_annotated_scene(result)
            action_colour = {
                'lock'    : (0, 255, 0),
                'approach': (0, 200, 255),
                'hover'   : (255, 200, 0),
                'lost'    : (0, 0, 255),
            }.get(command['action'], (200, 200, 200))

            cv2.putText(
                disp,
                f"NAV: {command['action'].upper()}  "
                f"score:{command['score']:.1f}  "
                f"frame:{frame_count}",
                (8, disp.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, action_colour, 2
            )
            cv2.imshow("run-live", disp)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                log.info("Quit key — stopping")
                break
            if key == ord('s'):
                snap_path = snap_dir / f"snap_{run_id}_{frame_count:06d}.jpg"
                cv2.imwrite(str(snap_path), disp, [cv2.IMWRITE_JPEG_QUALITY, 95])
                log.info(f"Snapshot → {snap_path}")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        elapsed = time.time() - t_start
        fps     = frame_count / elapsed if elapsed > 0 else 0
        log.info(f"run-live ended — {frame_count} frames  {elapsed:.1f}s  {fps:.1f} fps")


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args():
    parser = argparse.ArgumentParser(
        description="LoFTR drone stack — bench-video | bench-live | run-live"
    )
    parser.add_argument(
        '--mode',
        choices=['bench-video', 'bench-live', 'run-live'],
        default='bench-video',
        help='Operating mode (default: bench-video)',
    )
    parser.add_argument(
        '--config', default='config.yaml',
        help='Path to config YAML (default: config.yaml)',
    )
    parser.add_argument(
        '--seed',
        default=None,
        help='Seed image path — required for run-live mode',
    )
    parser.add_argument(
        '--cam',
        type=int, default=0,
        help='Camera index for bench-live / run-live (default: 0)',
    )
    return parser.parse_args()


def main():
    args = _parse_args()

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    if args.mode == 'bench-video':
        run_bench_video(cfg, config_path=args.config)

    elif args.mode == 'bench-live':
        run_bench_live(cfg, cam_index=args.cam, config_path=args.config)

    elif args.mode == 'run-live':
        seed = args.seed or cfg.get('default_seed')
        if not seed:
            print("ERROR: --seed is required for run-live mode "
                  "(or set default_seed in config.yaml)")
            sys.exit(1)
        run_live(cfg, seed_path=seed, cam_index=args.cam)


if __name__ == '__main__':
    main()
