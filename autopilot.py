"""
autopilot.py
════════════
Autonomous mission logic — the brain of ASCEND.

Reads from:
    orb_core        — target detection, lock, acquire
    loftr_core      — region proposal from front cam (optional)
    boundary_core   — yellow tape boundary detection
    fc_interface    — all FC commands live here

Writes to:
    fc_interface    — send_velocity, hover, land, rtl

This is the ONLY file that:
    - runs the mission loop
    - makes navigation decisions
    - calls FC commands based on perception results

Nobody else calls fc_interface directly during autonomous flight.

Mission states (top level)
--------------------------
    BOOT        — startup, connect FC, load seeds
    TAKEOFF     — arm and climb to survey altitude
    SURVEY      — lawnmower pattern, searching for targets
    VANTAGE     — hovering at waypoint, LoFTR running
    APPROACH    — flying toward LoFTR region
    ACQUIRE     — ORB locked, centering, confirming
    RETURN      — all seeds found or battery low, flying home
    DOCK        — landed, data transfer, charging
    YAWN        — all done, slow circle, wait for manual
    EMERGENCY   — boundary/battery/lost link, safe stop

Nav team notes
--------------
    - kp and kd live in config under 'autopilot' section
    - All FC commands go through fc_interface — never import dronekit here
    - survey_waypoints() generates the lawnmower path — tune spacing in config
    - LoFTR is optional — set use_loftr: false in config to skip it
"""

import logging
import math
import time
from enum import Enum, auto
from pathlib import Path

import cv2
import numpy as np

from fc_interface import (
    connect, disconnect, arm, takeoff, land, rtl, hover,
    send_velocity, forward, get_altitude, get_battery,
    emergency_stop, is_connected,
)
from orb_core import ORBLocker, SeedManager, MissionState, yawn_velocity
from boundary_core import BoundaryDetector

log = logging.getLogger("autopilot")


# ─────────────────────────────────────────────────────────────────────────────
# Mission state
# ─────────────────────────────────────────────────────────────────────────────

class AutopilotState(Enum):
    BOOT      = auto()
    TAKEOFF   = auto()
    SURVEY    = auto()
    VANTAGE   = auto()
    APPROACH  = auto()
    ACQUIRE   = auto()
    RETURN    = auto()
    DOCK      = auto()
    YAWN      = auto()
    EMERGENCY = auto()


# ─────────────────────────────────────────────────────────────────────────────
# Survey waypoint generator — lawnmower pattern
# ─────────────────────────────────────────────────────────────────────────────

def survey_waypoints(arena_w_m: float,
                     arena_h_m: float,
                     spacing_m: float = 1.5) -> list:
    """
    Generate lawnmower survey waypoints over the arena.

    Parameters
    ----------
    arena_w_m  : arena width in metres  (35ft ≈ 10.7m)
    arena_h_m  : arena height in metres (25ft ≈ 7.6m)
    spacing_m  : lane spacing in metres (default 1.5m)

    Returns
    -------
    List of (x, y) waypoints in metres relative to base station.
    x = forward, y = lateral.
    """
    waypoints = []
    y = spacing_m / 2.0
    lane = 0
    while y < arena_h_m:
        if lane % 2 == 0:
            # left to right
            x = spacing_m / 2.0
            while x < arena_w_m:
                waypoints.append((x, y))
                x += spacing_m
        else:
            # right to left
            x = arena_w_m - spacing_m / 2.0
            while x > 0:
                waypoints.append((x, y))
                x -= spacing_m
        y    += spacing_m
        lane += 1
    return waypoints


# ─────────────────────────────────────────────────────────────────────────────
# Autopilot
# ─────────────────────────────────────────────────────────────────────────────

class Autopilot:
    """
    Full autonomous mission controller.

    Usage
    -----
        ap = Autopilot(cfg)
        ap.start()          # blocks until mission complete or emergency

    Config keys (under 'autopilot' section)
    ----------------------------------------
        survey_altitude_m   : float  cruise altitude (default 2.5)
        survey_speed_ms     : float  survey flight speed m/s (default 0.3)
        approach_speed_ms   : float  approach speed m/s (default 0.2)
        arena_w_m           : float  arena width metres (default 10.7)
        arena_h_m           : float  arena height metres (default 7.6)
        survey_spacing_m    : float  lawnmower lane spacing (default 1.5)
        kp                  : float  centering proportional gain (default 0.003)
        kd                  : float  centering derivative gain (default 0.001)
        centred_threshold   : int    pixels — centred when err < this (default 20)
        battery_low_pct     : int    RTL threshold % (default 20)
        use_loftr           : bool   enable LoFTR region proposal (default true)
        loftr_hover_s       : float  seconds to hover at vantage for LoFTR (default 2.0)
        waypoint_radius_m   : float  how close = waypoint reached (default 0.3)
    """

    def __init__(self, cfg: dict):
        self.cfg      = cfg
        self.ap_cfg   = cfg.get('autopilot', {})
        self.state    = AutopilotState.BOOT
        self._running = False

        # ── Camera setup ──────────────────────────────────────────────────────
        # Down cam (monochrome) — for ORB
        down_cam_idx  = cfg.get('cam_down',  0)
        self._down_cap = cv2.VideoCapture(down_cam_idx)

        # Front cam — for LoFTR (optional)
        self._use_loftr   = self.ap_cfg.get('use_loftr', True)
        self._front_cap   = None
        self._loftr_bench = None
        if self._use_loftr:
            front_cam_idx    = cfg.get('cam_front', 1)
            self._front_cap  = cv2.VideoCapture(front_cam_idx)
            # LoFTR bench — lazy import so stack works without kornia
            try:
                from loftr_core import Benchmarker
                self._loftr_bench = Benchmarker(cfg)
                log.info("LoFTR loaded")
            except Exception as e:
                log.warning(f"LoFTR unavailable ({e}) — running ORB only")
                self._use_loftr = False

        # HD cam for acquisition image — can be same as front or separate
        hd_cam_idx     = cfg.get('cam_hd', front_cam_idx if self._front_cap else 0)
        self._hd_cap   = cv2.VideoCapture(hd_cam_idx)

        # ── Seed manager + ORB ────────────────────────────────────────────────
        seed_paths        = cfg.get('seeds', [])
        self.seed_manager = SeedManager(seed_paths)
        self.locker       = ORBLocker(cfg, self.seed_manager)

        # ── Boundary detector ─────────────────────────────────────────────────
        self.boundary = BoundaryDetector(cfg.get('boundary', {}))

        # ── Survey state ──────────────────────────────────────────────────────
        arena_w  = self.ap_cfg.get('arena_w_m',       10.7)
        arena_h  = self.ap_cfg.get('arena_h_m',        7.6)
        spacing  = self.ap_cfg.get('survey_spacing_m', 1.5)
        self._waypoints     = survey_waypoints(arena_w, arena_h, spacing)
        self._waypoint_idx  = 0
        self._vo_position   = (0.0, 0.0, 0.0)   # updated by VO teammate

        # ── PD centering state ────────────────────────────────────────────────
        self._prev_err_x = 0
        self._prev_err_y = 0

        # ── Timing ───────────────────────────────────────────────────────────
        self._vantage_start = None
        self._mission_start = None

        log.info(
            f"Autopilot initialised  "
            f"seeds={len(seed_paths)}  "
            f"waypoints={len(self._waypoints)}  "
            f"loftr={'ON' if self._use_loftr else 'OFF'}"
        )

    # ── Main entry point ──────────────────────────────────────────────────────

    def start(self):
        """
        Start the autonomous mission.
        Blocks until mission complete, YAWN state, or EMERGENCY.
        Called once after start command from base station.
        """
        self._running     = True
        self._mission_start = time.time()

        # Connect FC
        port = self.cfg.get('fc_port', '/dev/ttyUSB0')
        baud = self.cfg.get('fc_baud', 57600)
        if not connect(port, baud):
            log.error("FC connection failed — aborting")
            return

        # Start boundary detector thread
        self.boundary.start()

        log.info("Mission started")

        try:
            self._run_loop()
        except KeyboardInterrupt:
            log.info("Manual interrupt")
        except Exception as e:
            log.error(f"Autopilot exception: {e}")
            emergency_stop()
        finally:
            self._shutdown()

    def stop(self):
        """External stop — sets flag, loop exits cleanly next iteration."""
        self._running = False

    # ── Main loop ─────────────────────────────────────────────────────────────

    def _run_loop(self):
        """
        Main mission loop — runs continuously until complete or stopped.
        Each iteration reads sensors, updates state, sends FC command.
        """
        while self._running:

            # ── Read sensors ──────────────────────────────────────────────────
            down_gray, hd_frame = self._read_cameras()
            boundary_result     = self.boundary.latest()
            battery             = get_battery()

            # ── Emergency checks — highest priority ───────────────────────────
            if self._check_emergency(boundary_result, battery):
                self.state = AutopilotState.EMERGENCY
                emergency_stop()
                log.error("EMERGENCY — mission aborted")
                break

            # ── State machine ─────────────────────────────────────────────────
            if self.state == AutopilotState.BOOT:
                self._do_boot()

            elif self.state == AutopilotState.TAKEOFF:
                self._do_takeoff()

            elif self.state == AutopilotState.SURVEY:
                self._do_survey(down_gray, hd_frame, boundary_result)

            elif self.state == AutopilotState.VANTAGE:
                self._do_vantage(down_gray, hd_frame)

            elif self.state == AutopilotState.APPROACH:
                self._do_approach(down_gray, hd_frame, boundary_result)

            elif self.state == AutopilotState.ACQUIRE:
                self._do_acquire(down_gray, hd_frame)

            elif self.state == AutopilotState.RETURN:
                self._do_return()

            elif self.state == AutopilotState.DOCK:
                self._do_dock()
                break   # mission complete

            elif self.state == AutopilotState.YAWN:
                self._do_yawn()

            # Small sleep — actual rate governed by camera capture
            time.sleep(0.01)

    # ── State handlers ────────────────────────────────────────────────────────

    def _do_boot(self):
        """Arm and prepare for takeoff."""
        log.info("BOOT — arming")
        arm()
        time.sleep(1.0)
        self.state = AutopilotState.TAKEOFF

    def _do_takeoff(self):
        """Climb to survey altitude."""
        alt = self.ap_cfg.get('survey_altitude_m', 2.5)
        log.info(f"TAKEOFF — climbing to {alt}m")
        takeoff(alt)
        log.info("TAKEOFF — reached altitude")
        self.state = AutopilotState.SURVEY

    def _do_survey(self, down_gray, hd_frame, boundary_result):
        """
        Lawnmower survey pattern.
        Runs ORB every frame — if locked transitions to ACQUIRE.
        At each waypoint optionally triggers LoFTR (VANTAGE).
        Boundary detection overrides movement if tape detected.
        """
        # ── Boundary override ─────────────────────────────────────────────────
        boundary_cmd = self._boundary_correction(boundary_result)
        if boundary_cmd is not None:
            send_velocity(*boundary_cmd)
            return

        # ── ORB check every frame ─────────────────────────────────────────────
        loftr_hint = self._get_loftr_hint()
        orb_result = self.locker.process_frame(down_gray, hint_box=loftr_hint)

        if orb_result['mission_state'] == MissionState.YAWN:
            log.info("All seeds acquired during survey — YAWN")
            self.state = AutopilotState.YAWN
            return

        if orb_result['mission_state'] == MissionState.ACQUIRE:
            log.info(f"ORB locked during survey — ACQUIRE  "
                     f"seed={orb_result['active_seed']}")
            self.state = AutopilotState.ACQUIRE
            return

        # ── Fly toward next waypoint ──────────────────────────────────────────
        if self._waypoint_idx >= len(self._waypoints):
            # Covered whole arena — restart survey
            self._waypoint_idx = 0
            log.info("Survey complete — restarting")

        target_wp = self._waypoints[self._waypoint_idx]
        vx, vy    = self._waypoint_velocity(target_wp)

        if self._waypoint_reached(target_wp):
            log.info(
                f"Waypoint {self._waypoint_idx} reached  "
                f"loftr={'triggering' if self._use_loftr else 'off'}"
            )
            self._waypoint_idx += 1
            if self._use_loftr and self._loftr_bench is not None:
                self._vantage_start = time.time()
                self.state = AutopilotState.VANTAGE
                return

        speed = self.ap_cfg.get('survey_speed_ms', 0.3)
        mag   = math.sqrt(vx**2 + vy**2)
        if mag > 0:
            vx = vx / mag * speed
            vy = vy / mag * speed
        send_velocity(vx, vy, 0.0)

    def _do_vantage(self, down_gray, hd_frame):
        """
        Hover at waypoint while LoFTR analyses front cam frame.
        After loftr_hover_s seconds, read LoFTR result and either
        approach region or continue survey.
        """
        hover()   # hold position

        hover_s = self.ap_cfg.get('loftr_hover_s', 2.0)
        elapsed = time.time() - self._vantage_start

        if elapsed < hover_s:
            return   # still waiting for LoFTR

        # LoFTR inference
        loftr_hint = self._get_loftr_hint()

        if loftr_hint is not None:
            log.info(f"LoFTR detected region — APPROACH  hint={loftr_hint}")
            self._loftr_hint_box = loftr_hint
            self.state = AutopilotState.APPROACH
        else:
            log.info("LoFTR no detection — continue SURVEY")
            self.state = AutopilotState.SURVEY

    def _do_approach(self, down_gray, hd_frame, boundary_result):
        """
        Fly toward LoFTR region hint.
        ORB runs every frame — locks when target is beneath.
        Boundary detection still active.
        """
        # ── Boundary override ─────────────────────────────────────────────────
        boundary_cmd = self._boundary_correction(boundary_result)
        if boundary_cmd is not None:
            send_velocity(*boundary_cmd)
            return

        # ── ORB check ─────────────────────────────────────────────────────────
        hint   = getattr(self, '_loftr_hint_box', None)
        result = self.locker.process_frame(down_gray, hint_box=hint)

        if result['mission_state'] == MissionState.ACQUIRE:
            log.info("ORB locked during approach — ACQUIRE")
            self.state = AutopilotState.ACQUIRE
            return

        if result['mission_state'] == MissionState.YAWN:
            self.state = AutopilotState.YAWN
            return

        # ── Fly toward hint region ────────────────────────────────────────────
        # hint box centre → pixel error → velocity
        if hint is not None:
            hx, hy, hw, hh = hint
            frame_w = down_gray.shape[1]
            frame_h = down_gray.shape[0]
            cx      = hx + hw // 2
            cy      = hy + hh // 2
            err_x   = cx - frame_w // 2
            err_y   = cy - frame_h // 2
            speed   = self.ap_cfg.get('approach_speed_ms', 0.2)
            vx      = math.copysign(speed, err_y) if abs(err_y) > 20 else 0.0
            vy      = math.copysign(speed, err_x) if abs(err_x) > 20 else 0.0
            send_velocity(vx, vy, 0.0)
        else:
            # Lost hint — back to survey
            log.info("Lost LoFTR hint — back to SURVEY")
            self.state = AutopilotState.SURVEY

    def _do_acquire(self, down_gray, hd_frame):
        """
        ORB locked — centre drone over target then confirm acquisition.

        Steps:
        1. Run ORB every frame to keep lock
        2. Send PD correction velocity to centre
        3. When centred — call locker.acquire()
        4. If acquired — back to SURVEY for next seed (or YAWN if done)
        5. If not acquired (wrong target) — back to SURVEY
        """
        result = self.locker.process_frame(down_gray)

        # Lost lock during acquire — back to survey
        if not result['confirmed']:
            log.info("Lost lock during ACQUIRE — back to SURVEY")
            self.state = AutopilotState.SURVEY
            return

        if result['mission_state'] == MissionState.YAWN:
            self.state = AutopilotState.YAWN
            return

        # ── PD centering ──────────────────────────────────────────────────────
        if result['centre_err'] is not None:
            err_x, err_y = result['centre_err']

            # Deadband — don't chase noise
            deadband = self.ap_cfg.get('centred_threshold', 20)
            if abs(err_x) < deadband // 2:
                err_x = 0
            if abs(err_y) < deadband // 2:
                err_y = 0

            kp = self.ap_cfg.get('kp', 0.003)
            kd = self.ap_cfg.get('kd', 0.001)

            vx = (err_y * kp -
                  (err_y - self._prev_err_y) * kd)
            vy = (err_x * kp -
                  (err_x - self._prev_err_x) * kd)

            self._prev_err_x = err_x
            self._prev_err_y = err_y

            send_velocity(vx, vy, 0.0)

        # ── Centred — call acquire ────────────────────────────────────────────
        if result['centred']:
            hover()   # hold still during acquisition

            acq = self.locker.acquire(
                gray_frame  = down_gray,
                hd_frame    = hd_frame,
                vo_coords   = self._vo_position,
            )

            log.info(
                f"acquire() result — "
                f"acquired={acq['acquired']}  "
                f"match_score={acq['match_score']:.3f}  "
                f"remaining={acq['seeds_remaining']}"
            )

            if acq['mission_state'] == MissionState.YAWN:
                self.state = AutopilotState.YAWN
            else:
                # Next seed loaded — back to survey
                self._prev_err_x = 0
                self._prev_err_y = 0
                self.state = AutopilotState.SURVEY

    def _do_return(self):
        """Fly back to base station."""
        log.info("RETURN — flying home")
        # ── NAV TEAM: replace with VO-guided return path ──────────────────────
        # For now uses RTL — nav team replaces with VO waypoint navigation
        rtl()
        time.sleep(2.0)
        self.state = AutopilotState.DOCK

    def _do_dock(self):
        """Landed — initiate data transfer and charging."""
        log.info("DOCK — landed, initiating data transfer")
        self._transfer_data()
        log.info("Mission complete")

    def _do_yawn(self):
        """
        All seeds acquired — slow circle hover.
        Waits for manual takeover.
        """
        vx, vy, vz = yawn_velocity(time.time())
        send_velocity(vx, vy, vz)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _read_cameras(self) -> tuple:
        """Read down cam (gray) and HD cam. Returns (gray, hd_bgr)."""
        gray   = None
        hd_bgr = None

        ret, frame = self._down_cap.read()
        if ret:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        ret2, hd = self._hd_cap.read()
        if ret2:
            hd_bgr = hd

        return gray, hd_bgr

    def _get_loftr_hint(self) -> tuple | None:
        """
        Grab front cam frame and run LoFTR inference.
        Returns (x, y, w, h) hint box or None.
        Only called when use_loftr is True.
        """
        if not self._use_loftr or self._loftr_bench is None:
            return None
        if self._front_cap is None:
            return None

        ret, front_frame = self._front_cap.read()
        if not ret:
            return None

        try:
            # LoFTR needs a scene set — front frame IS the scene
            self._loftr_bench.set_scene(front_frame)
            result = self._loftr_bench.process_seed(
                self.seed_manager.active_seed()
            )
            if result['detected']:
                x, y, w, h = result['box']
                return (x, y, w, h)
        except Exception as e:
            log.debug(f"LoFTR hint error: {e}")

        return None

    def _boundary_correction(self, boundary_result: dict) -> tuple | None:
        """
        Compute velocity correction to move away from boundary.
        Returns (vx, vy, vz) if boundary is close, None if clear.
        Priority: corner > single boundary.
        """
        if not boundary_result['valid']:
            return None

        speed = self.ap_cfg.get('boundary_retreat_speed_ms', 0.25)

        if boundary_result['corner']:
            # Two boundaries — retreat diagonally inward
            vx = -speed if boundary_result['top']    else \
                  speed if boundary_result['bottom'] else 0.0
            vy = -speed if boundary_result['left']   else \
                  speed if boundary_result['right']  else 0.0
            log.debug(f"  Boundary CORNER — retreat ({vx:.2f}, {vy:.2f})")
            return (vx, vy, 0.0)

        prox = boundary_result['proximity']
        vx, vy = 0.0, 0.0

        if boundary_result['left'] and prox['left'] > 0.5:
            vy =  speed   # move right
        elif boundary_result['right'] and prox['right'] > 0.5:
            vy = -speed   # move left

        if boundary_result['top'] and prox['top'] > 0.5:
            vx =  speed   # move forward (away from top)
        elif boundary_result['bottom'] and prox['bottom'] > 0.5:
            vx = -speed   # move backward

        if vx != 0.0 or vy != 0.0:
            log.debug(f"  Boundary correction ({vx:.2f}, {vy:.2f})")
            return (vx, vy, 0.0)

        return None

    def _waypoint_velocity(self, waypoint: tuple) -> tuple:
        """
        Compute (vx, vy) direction vector toward waypoint.
        Magnitude normalised — speed applied by caller.
        """
        # ── NAV TEAM: replace with VO-based position when available ───────────
        # current_x, current_y = self._vo_position[:2]
        # For now uses dead reckoning placeholder
        current_x, current_y = 0.0, 0.0
        tx, ty = waypoint
        dx = tx - current_x
        dy = ty - current_y
        return dx, dy

    def _waypoint_reached(self, waypoint: tuple) -> bool:
        """True if drone is within waypoint_radius_m of waypoint."""
        # ── NAV TEAM: replace with VO position ───────────────────────────────
        radius = self.ap_cfg.get('waypoint_radius_m', 0.3)
        current_x, current_y = 0.0, 0.0
        tx, ty = waypoint
        dist   = math.sqrt((tx - current_x)**2 + (ty - current_y)**2)
        return dist < radius

    def _check_emergency(self, boundary_result: dict,
                          battery: dict) -> bool:
        """
        Returns True if emergency condition detected.
        Conditions: battery critical, FC disconnected.
        Boundary corner is handled in survey/approach — not emergency.
        """
        low_pct = self.ap_cfg.get('battery_low_pct', 20)
        if battery.get('level', 100) < low_pct:
            log.error(f"Battery critical: {battery['level']}% — emergency")
            return True
        if not is_connected():
            log.error("FC disconnected — emergency")
            return True
        return False

    def _transfer_data(self):
        """
        Transfer acquired seed data to base station.
        Called after landing in DOCK state.
        """
        log.info(f"Transferring {len(self.seed_manager.acquired_list)} acquired targets")
        for record in self.seed_manager.acquired_list:
            log.info(
                f"  seed={Path(record.seed_path).stem}  "
                f"coords={record.vo_coords}  "
                f"match_score={record.match_score:.3f}"
            )
            # ── NAV TEAM: add actual file transfer / WiFi send here ───────────
            # e.g. save HD image to base station shared folder
            # cv2.imwrite(f"transfer/{Path(record.seed_path).stem}_hd.jpg",
            #             record.hd_image)

    def _shutdown(self):
        """Clean shutdown — release cameras, stop threads."""
        self._running = False
        self.boundary.stop()
        self._down_cap.release()
        if self._front_cap:
            self._front_cap.release()
        if self._hd_cap:
            self._hd_cap.release()
        disconnect()
        log.info("Autopilot shutdown complete")

    def update_vo_position(self, x: float, y: float, z: float):
        """
        Called by VO teammate module every frame to update drone position.
        Autopilot reads this for waypoint navigation and coordinate logging.

        from autopilot import ap_instance
        ap_instance.update_vo_position(x, y, z)
        """
        self._vo_position = (x, y, z)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="ASCEND Autopilot")
    parser.add_argument('--config', default='config.yaml')
    args = parser.parse_args()

    logging.basicConfig(
        level   = logging.DEBUG,
        format  = '%(asctime)s [%(levelname)s] %(message)s',
        datefmt = '%H:%M:%S',
    )

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    ap = Autopilot(cfg)
    ap.start()


if __name__ == '__main__':
    main()
