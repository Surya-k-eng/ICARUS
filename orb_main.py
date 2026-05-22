"""
orb_main.py
═══════════
Entry point for the ORB locking pipeline.

Three modes
-----------
  bench-video   Run ORB locker on a video file. Generates PDF report.
  bench-live    Run ORB locker on live webcam feed. PDF optional.
  run-live      Navigation mode. Locks target, calls navigate(). No PDF.

Usage
-----
  python orb_main.py --mode bench-video --video path/to/video.mp4 --ref ref.jpg
  python orb_main.py --mode bench-live  --ref ref.jpg --cam 0
  python orb_main.py --mode run-live    --ref ref.jpg --cam 1

Config
------
  Reads config.yaml by default (--config to override).
  See config.yaml for all tunable parameters.

LoFTR hint integration
-----------------------
  In run-live mode, pass hint_box from LoFTR into locker.process_frame():

      loftr_result = loftr_bench.process_frame(bgr_frame)
      hint = loftr_result.get("box")          # (x, y, w, h) or None
      result = locker.process_frame(gray, hint_box=hint)

  This file leaves a stub for that integration — wire it when you have
  both pipelines running together.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import yaml

from orb_core import ORBLocker, TrackState


# ─────────────────────────────────────────────────────────────────────────────
# Navigation stub — fill this when FC comms are ready
# ─────────────────────────────────────────────────────────────────────────────

def navigate(result: dict, frame_shape: tuple) -> None:
    """
    Called every frame in run-live mode.

    Parameters
    ----------
    result      : dict returned by ORBLocker.process_frame()
    frame_shape : (H, W) of the current frame

    State logic sketch
    ------------------
    SEARCHING  → hover / yaw-scan while LoFTR hunts for a region
    LOCKED     → centre lock_box in frame → descend / approach
    LOST       → hold position, expand search
    """
    state = result['state']
    fh, fw = frame_shape

    if state == TrackState.LOCKED and result['confirmed']:
        rx1, ry1, rx2, ry2 = result['lock_box']
        cx = (rx1 + rx2) / 2
        cy = (ry1 + ry2) / 2
        err_x = cx - fw / 2
        err_y = cy - fh / 2
        # TODO: send err_x, err_y to FC as velocity commands
        # e.g. vehicle.send_velocity(vy=kp*err_x, vx=kp*err_y, vz=descent_rate)
        _ = err_x, err_y   # silence unused warning until wired

    elif state == TrackState.SEARCHING:
        pass  # TODO: hover / yaw-scan command

    elif state == TrackState.LOST:
        pass  # TODO: hold position command


# ─────────────────────────────────────────────────────────────────────────────
# Shared: open video source
# ─────────────────────────────────────────────────────────────────────────────

def _open_source(src) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {src}", file=sys.stderr)
        sys.exit(1)
    return cap


# ─────────────────────────────────────────────────────────────────────────────
# Mode 1 — bench-video
# ─────────────────────────────────────────────────────────────────────────────

def run_bench_video(cfg: dict, video_path: str, ref_path: str,
                    pdf_out: str | None, show: bool) -> None:
    """
    Run ORB locker on a video file. Collect per-frame metrics. Generate PDF.
    """
    from orb_reporter import build_pdf   # lazy — only bench modes need PDF

    locker = ORBLocker(cfg, ref_path=ref_path)
    cap    = _open_source(video_path)
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0

    log_records  = []
    frame_idx    = 0
    lock_frames  = 0
    t_run_start  = time.perf_counter()

    print(f"[bench-video] {video_path}  ref={ref_path}")

    while True:
        ret, bgr = cap.read()
        if not ret:
            break

        gray   = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        result = locker.process_frame(gray)

        if result['state'] == TrackState.LOCKED:
            lock_frames += 1

        record = {
            'frame'       : frame_idx,
            'timestamp_s' : frame_idx / fps,
            **result,
            'state'       : result['state'].name,
        }
        log_records.append(record)

        if show:
            disp = locker.draw_annotated(bgr, result)
            cv2.imshow("ORB bench-video", disp)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()

    total_s   = time.perf_counter() - t_run_start
    lock_pct  = 100 * lock_frames / max(frame_idx, 1)
    avg_fps   = frame_idx / max(total_s, 1e-9)

    summary = {
        'total_frames'  : frame_idx,
        'lock_frames'   : lock_frames,
        'lock_pct'      : round(lock_pct, 1),
        'avg_fps'       : round(avg_fps, 1),
        'total_s'       : round(total_s, 2),
        'video'         : video_path,
        'ref'           : ref_path,
    }

    print(f"[bench-video] done — {frame_idx} frames, "
          f"lock {lock_pct:.1f}%, {avg_fps:.1f} FPS")

    if pdf_out:
        build_pdf(log_records, summary, pdf_out)
        print(f"[bench-video] PDF → {pdf_out}")


# ─────────────────────────────────────────────────────────────────────────────
# Mode 2 — bench-live
# ─────────────────────────────────────────────────────────────────────────────

def run_bench_live(cfg: dict, ref_path: str, cam: int,
                   pdf_out: str | None, show: bool) -> None:
    """
    Run ORB locker on live webcam frames. Metrics collected in real time.
    Press 'q' to stop; PDF generated (if requested) on exit.
    """
    locker = ORBLocker(cfg, ref_path=ref_path)
    cap    = _open_source(cam)

    log_records = []
    frame_idx   = 0
    lock_frames = 0
    t_run_start = time.perf_counter()

    print(f"[bench-live] cam={cam}  ref={ref_path}  (press q to stop)")

    while True:
        ret, bgr = cap.read()
        if not ret:
            print("[bench-live] Camera read failed.", file=sys.stderr)
            break

        gray   = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        result = locker.process_frame(gray)

        if result['state'] == TrackState.LOCKED:
            lock_frames += 1

        elapsed = time.perf_counter() - t_run_start
        record  = {
            'frame'      : frame_idx,
            'timestamp_s': round(elapsed, 3),
            **result,
            'state'      : result['state'].name,
        }
        log_records.append(record)

        if show:
            disp = locker.draw_annotated(bgr, result)
            cv2.imshow("ORB bench-live", disp)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()

    total_s  = time.perf_counter() - t_run_start
    lock_pct = 100 * lock_frames / max(frame_idx, 1)
    avg_fps  = frame_idx / max(total_s, 1e-9)

    summary = {
        'total_frames': frame_idx,
        'lock_frames' : lock_frames,
        'lock_pct'    : round(lock_pct, 1),
        'avg_fps'     : round(avg_fps, 1),
        'total_s'     : round(total_s, 2),
        'ref'         : ref_path,
    }

    print(f"[bench-live] stopped — {frame_idx} frames, "
          f"lock {lock_pct:.1f}%, {avg_fps:.1f} FPS")

    if pdf_out:
        from orb_reporter import build_pdf
        build_pdf(log_records, summary, pdf_out)
        print(f"[bench-live] PDF → {pdf_out}")


# ─────────────────────────────────────────────────────────────────────────────
# Mode 3 — run-live  (navigation)
# ─────────────────────────────────────────────────────────────────────────────

def run_live(cfg: dict, ref_path: str, cam: int, show: bool) -> None:
    """
    Navigation mode. ORBLocker runs on webcam. Each frame calls navigate().
    No PDF. Press 'q' to land / abort.

    LoFTR hint integration point
    ----------------------------
    When both pipelines are running together, import your LoFTR instance
    here and pass its result['box'] as hint_box to locker.process_frame().

        # hint_box = loftr_bench.process_frame(bgr).get('box')
        result = locker.process_frame(gray, hint_box=hint_box)
    """
    locker = ORBLocker(cfg, ref_path=ref_path)
    cap    = _open_source(cam)

    print(f"[run-live] cam={cam}  ref={ref_path}  NAVIGATION ACTIVE (q to stop)")

    frame_idx = 0
    while True:
        ret, bgr = cap.read()
        if not ret:
            print("[run-live] Camera read failed.", file=sys.stderr)
            break

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # ── LoFTR hint stub — wire here when integrated ───────────────────────
        hint_box = None
        # hint_box = loftr_instance.process_frame(bgr).get('box')

        result = locker.process_frame(gray, hint_box=hint_box)
        navigate(result, gray.shape)

        if show:
            disp = locker.draw_annotated(bgr, result)
            # Show nav intention in corner
            nav_text = {
                TrackState.LOCKED   : "NAV: APPROACH",
                TrackState.SEARCHING: "NAV: SCANNING",
                TrackState.LOST     : "NAV: HOLD",
            }.get(result['state'], "")
            cv2.putText(disp, nav_text, (10, disp.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow("ORB run-live", disp)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"[run-live] stopped after {frame_idx} frames.")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="ORB Locker — bench-video | bench-live | run-live"
    )
    parser.add_argument('--mode',   required=True,
                        choices=['bench-video', 'bench-live', 'run-live'])
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--ref',    default='ref.jpg',
                        help='Reference / seed image for the target')
    parser.add_argument('--video',  default=None,
                        help='Video file path (bench-video only)')
    parser.add_argument('--cam',    type=int, default=0,
                        help='Camera index (bench-live / run-live)')
    parser.add_argument('--pdf',    default=None,
                        help='Output PDF path (bench modes only)')
    parser.add_argument('--no-show', action='store_true',
                        help='Disable OpenCV display window')
    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    show = not args.no_show

    if args.mode == 'bench-video':
        if not args.video:
            parser.error('--video is required for bench-video mode')
        run_bench_video(cfg, args.video, args.ref, args.pdf, show)

    elif args.mode == 'bench-live':
        run_bench_live(cfg, args.ref, args.cam, args.pdf, show)

    elif args.mode == 'run-live':
        run_live(cfg, args.ref, args.cam, show)


if __name__ == '__main__':
    main()
