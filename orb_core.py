"""
orb_core.py
═══════════
Pure algorithm module — ORB locking pipeline with multi-seed management.

States
------
  TrackState.SEARCHING  — hunting for active_seed, full-frame pyramid
  TrackState.LOCKED     — confirmed lock, phase correlation tracking
  TrackState.LOST       — lost lock, expanding ROI reacquire window
  MissionState.ACQUIRE  — ORB locked, centering + confirming + logging
  MissionState.YAWN     — all seeds found, slow circle hover, wait for manual

Multi-seed flow
---------------
  seed_manager = SeedManager(["seed1.jpg", "seed2.jpg", "seed3.jpg"])
  locker       = ORBLocker(cfg, seed_manager)

  Per frame:
      result = locker.process_frame(gray_frame, hint_box=loftr_box)

  When ORB locks and score is good:
      acquire_result = locker.acquire(gray_frame, hd_frame, vo_coords)
      # → centres drone, confirms seed match, logs coords
      # → pops seed from manager, loads next
      # → if no seeds left → YAWN

  Both ORBLocker and LoFTR share the same SeedManager instance —
  when a seed is acquired it disappears from both.

NO PDF. NO CLI. NO config file parsing.
"""

import logging
import math
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

log = logging.getLogger("orb_core")


# ─────────────────────────────────────────────────────────────────────────────
# States
# ─────────────────────────────────────────────────────────────────────────────

class TrackState(Enum):
    SEARCHING = auto()
    LOCKED    = auto()
    LOST      = auto()


class MissionState(Enum):
    SEARCHING = auto()   # hunting for next seed
    ACQUIRE   = auto()   # locked — centering, confirming, logging
    YAWN      = auto()   # all seeds found — circle hover, wait for manual


# ─────────────────────────────────────────────────────────────────────────────
# Seed manager — shared between ORBLocker and LoFTR
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class AcquiredSeed:
    """Record of a successfully found seed."""
    seed_path   : str
    vo_coords   : tuple          # (x, y, z) from VO at moment of acquisition
    hd_image    : np.ndarray     # full HD frame captured at lock
    match_score : float          # 128×128 seed match score
    timestamp   : float = field(default_factory=time.time)


class SeedManager:
    """
    Shared seed list — used by both ORBLocker and LoFTR.

    Both modules call active_seed() to get the current target.
    When acquire() confirms a target, call mark_acquired() to pop it.
    Both modules see the updated list immediately.

    Usage
    -----
        mgr = SeedManager(["seed1.jpg", "seed2.jpg", "seed3.jpg"])

        # get current target
        path = mgr.active_seed()       # "seed1.jpg"

        # after confirmed acquisition
        mgr.mark_acquired(seed_path, vo_coords, hd_frame, score)

        # check mission complete
        if mgr.all_done():
            # → YAWN

        # get all results for data transfer
        results = mgr.acquired_list
    """

    def __init__(self, seed_paths: List[str]):
        self._remaining : List[str]          = list(seed_paths)
        self.acquired_list: List[AcquiredSeed] = []

    def active_seed(self) -> Optional[str]:
        """Current seed path to search for. None if all done."""
        return self._remaining[0] if self._remaining else None

    def remaining_count(self) -> int:
        return len(self._remaining)

    def all_done(self) -> bool:
        return len(self._remaining) == 0

    def mark_acquired(self,
                      seed_path:   str,
                      vo_coords:   tuple,
                      hd_image:    np.ndarray,
                      match_score: float):
        """
        Pop the acquired seed, record it, advance to next.
        Call this only after seed match is confirmed.
        """
        if self._remaining and self._remaining[0] == seed_path:
            self._remaining.pop(0)
        record = AcquiredSeed(
            seed_path   = seed_path,
            vo_coords   = vo_coords,
            hd_image    = hd_image,
            match_score = match_score,
        )
        self.acquired_list.append(record)
        log.info(
            f"Seed acquired: {Path(seed_path).stem}  "
            f"coords={vo_coords}  score={match_score:.3f}  "
            f"remaining={len(self._remaining)}"
        )

    def peek_all_remaining(self) -> List[str]:
        """Non-destructive view of remaining seeds — for LoFTR to use."""
        return list(self._remaining)


# ─────────────────────────────────────────────────────────────────────────────
# Tracking context
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrackContext:
    state:           TrackState = TrackState.SEARCHING
    last_bbox:       tuple      = None
    lost_count:      int        = 0
    phase_ref:       object     = None
    phase_center:    tuple      = None
    confirmed_count: int        = 0


# ─────────────────────────────────────────────────────────────────────────────
# Pyramid template builder
# ─────────────────────────────────────────────────────────────────────────────

def build_pyramid_templates(ref_gray: np.ndarray,
                             scales: list,
                             canny_low: int,
                             canny_high: int,
                             levels: int) -> list:
    """
    Pre-compute edge templates at full, half, and quarter resolution
    for every scale. Called once per seed load — zero per-frame cost.

    Returns list of (scale, edges_full, edges_half, edges_quarter).
    """
    templates = []
    for s in scales:
        h = int(ref_gray.shape[0] * s)
        w = int(ref_gray.shape[1] * s)
        if h < 8 or w < 8:
            continue
        scaled     = cv2.resize(ref_gray, (w, h))
        edges_full = cv2.Canny(scaled, canny_low, canny_high)
        prev = edges_full.copy()
        pyr  = [prev]
        for _ in range(levels):
            prev = cv2.pyrDown(prev)
            pyr.append(prev)
        edges_half    = pyr[1] if len(pyr) > 1 else edges_full
        edges_quarter = pyr[2] if len(pyr) > 2 else edges_half
        templates.append((s, edges_full, edges_half, edges_quarter))
    return templates


# ─────────────────────────────────────────────────────────────────────────────
# Pyramid match
# ─────────────────────────────────────────────────────────────────────────────

def pyramid_match(frame_gray: np.ndarray,
                  pyramid_templates: list,
                  canny_low: int,
                  canny_high: int,
                  levels: int,
                  coarse_thresh: float,
                  refine_pad: int) -> tuple:
    """
    Coarse-to-fine template match on full frame.
    Returns (best_score, best_pt, best_scale).
    best_pt is (x, y) top-left in full-frame coords, or None.
    """
    fh, fw    = frame_gray.shape
    frame_pyr = [frame_gray]
    for _ in range(levels):
        frame_pyr.append(cv2.pyrDown(frame_pyr[-1]))

    coarse_frame = frame_pyr[levels]
    coarse_edges = cv2.Canny(coarse_frame, canny_low, canny_high)
    factor       = 2 ** levels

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
                best_pt    = (max_loc[0] * factor, max_loc[1] * factor)
                best_scale = s
        return best_score, best_pt, best_scale

    candidates.sort(key=lambda x: -x[0])
    full_edges = cv2.Canny(frame_gray, canny_low, canny_high)
    best_score, best_pt, best_scale = 0.0, None, 1.0

    for _, coarse_loc, scale, edges_full in candidates[:2]:
        full_x = coarse_loc[0] * factor
        full_y = coarse_loc[1] * factor
        et_h, et_w = edges_full.shape
        rx1  = max(0,  full_x - refine_pad)
        ry1  = max(0,  full_y - refine_pad)
        rx2  = min(fw, full_x + et_w + refine_pad)
        ry2  = min(fh, full_y + et_h + refine_pad)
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


# ─────────────────────────────────────────────────────────────────────────────
# ROI / phase helpers
# ─────────────────────────────────────────────────────────────────────────────

def _bbox_to_search_region(bbox, pad, fh, fw):
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    return (max(0, cx-pad), max(0, cy-pad),
            min(fw, cx+pad), min(fh, cy+pad))


def _build_phase_ref(frame_gray, bbox, roi_pad, fh, fw):
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    rx1 = max(0,  cx - roi_pad);  ry1 = max(0,  cy - roi_pad)
    rx2 = min(fw, cx + roi_pad);  ry2 = min(fh, cy + roi_pad)
    patch  = frame_gray[ry1:ry2, rx1:rx2]
    target = roi_pad * 2
    ph, pw = patch.shape
    if ph < target or pw < target:
        padded = np.zeros((target, target), dtype=np.uint8)
        padded[:ph, :pw] = patch
        patch = padded
    return np.float32(patch), (cx, cy)


# ─────────────────────────────────────────────────────────────────────────────
# 128×128 seed matcher
# ─────────────────────────────────────────────────────────────────────────────

def match_128(hd_frame: np.ndarray, seed_path: str) -> float:
    """
    Downsample hd_frame to 128×128 and compare against seed reference.

    Uses normalised cross-correlation on greyscale 128×128 images.
    Returns similarity score 0.0–1.0.
    Higher = better match.

    This is the competition validation step — confirms the target
    beneath the drone matches the seed the team was given.
    """
    seed_bgr = cv2.imread(seed_path)
    if seed_bgr is None:
        log.warning(f"match_128: cannot read seed {seed_path}")
        return 0.0

    # Downsample both to 128×128 greyscale
    frame_128 = cv2.resize(hd_frame, (128, 128))
    seed_128  = cv2.resize(seed_bgr,  (128, 128))

    frame_g = cv2.cvtColor(frame_128, cv2.COLOR_BGR2GRAY).astype(np.float32)
    seed_g  = cv2.cvtColor(seed_128,  cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Normalised cross-correlation
    result = cv2.matchTemplate(frame_g, seed_g, cv2.TM_CCOEFF_NORMED)
    score  = float(result[0][0])
    return max(0.0, min(1.0, score))


# ─────────────────────────────────────────────────────────────────────────────
# YAWN — slow circle hover command generator
# ─────────────────────────────────────────────────────────────────────────────

def yawn_velocity(t: float,
                  radius_m: float = 0.3,
                  period_s: float = 8.0) -> tuple:
    """
    Generate slow circular velocity commands for YAWN state.

    Parameters
    ----------
    t        : current time in seconds (use time.time())
    radius_m : circle radius in metres (default 0.3m — small lazy circle)
    period_s : time for one full circle in seconds (default 8s)

    Returns
    -------
    (vx, vy, vz) — velocity in m/s, NED body frame
    vz = 0 always — hold altitude
    """
    omega = 2.0 * math.pi / period_s
    vx    = radius_m * omega * math.cos(omega * t)
    vy    = radius_m * omega * math.sin(omega * t)
    return round(vx, 4), round(vy, 4), 0.0


# ─────────────────────────────────────────────────────────────────────────────
# ORBLocker — core engine
# ─────────────────────────────────────────────────────────────────────────────

class ORBLocker:
    """
    Core ORB locking engine with multi-seed management.

    States
    ------
    TrackState  : SEARCHING / LOCKED / LOST  (per-frame tracking)
    MissionState: SEARCHING / ACQUIRE / YAWN (mission-level)

    Typical call pattern
    --------------------
        mgr    = SeedManager(["s1.jpg", "s2.jpg", "s3.jpg"])
        locker = ORBLocker(cfg, seed_manager=mgr)

        while flying:
            result = locker.process_frame(gray, hint_box=loftr_box)

            if result['mission_state'] == MissionState.ACQUIRE:
                # drone should hover and centre first
                # call acquire() once centred
                acq = locker.acquire(gray, hd_frame, vo_coords)
                # acq['acquired'] True if seed match confirmed

            if result['mission_state'] == MissionState.YAWN:
                vx, vy, vz = yawn_velocity(time.time())
                send_velocity(vx, vy, vz)
                # wait for manual takeover

    Result dict keys
    ----------------
    state          : TrackState
    mission_state  : MissionState
    confirmed      : bool
    lock_box       : (x1,y1,x2,y2) or None
    centre_err     : (err_x, err_y) pixels from frame centre — None if no lock
    centred        : bool — True if err < centred_threshold
    best_score     : float
    orb_matches    : int
    search_mode    : str
    phase_used     : bool
    state_changed  : bool
    active_seed    : str or None
    seeds_remaining: int
    seeds_acquired : int
    t_template_ms  : float
    t_orb_ms       : float
    t_total_ms     : float
    """

    def __init__(self, cfg: dict, seed_manager: SeedManager):
        self.cfg          = cfg
        self._det         = cfg.get('detection', cfg)
        self.seed_manager = seed_manager
        self.track        = TrackContext()
        self.mission      = MissionState.SEARCHING

        # Load first seed
        self._load_active_seed()

    # ── Seed loading ──────────────────────────────────────────────────────────

    def _load_active_seed(self):
        """Load reference image + ORB descriptors for the current active seed."""
        seed_path = self.seed_manager.active_seed()
        if seed_path is None:
            log.info("No seeds remaining — entering YAWN")
            self.mission          = MissionState.YAWN
            self.ref_bgr          = None
            self.ref_gray         = None
            self.des_ref          = None
            self.pyramid_templates= []
            self.ref_h = self.ref_w = 0
            return

        ref_bgr = cv2.imread(seed_path)
        if ref_bgr is None:
            raise FileNotFoundError(f"Seed image not found: {seed_path}")

        self.ref_bgr  = ref_bgr
        self.ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
        self.ref_h, self.ref_w = self.ref_gray.shape

        orb_ref = cv2.ORB_create(
            nfeatures=self._det.get('orb_features', 500)
        )
        _, self.des_ref = orb_ref.detectAndCompute(self.ref_gray, None)
        if self.des_ref is None or len(self.des_ref) == 0:
            raise ValueError(f"No ORB features in seed: {seed_path}")

        self.pyramid_templates = build_pyramid_templates(
            self.ref_gray,
            self._det.get('scales', [1.0]),
            self._det.get('canny_low',  50),
            self._det.get('canny_high', 150),
            self._det.get('pyramid_levels', 2),
        )

        # Reset tracker for new seed
        self.track   = TrackContext()
        self.mission = MissionState.SEARCHING
        log.info(
            f"Seed loaded: {Path(seed_path).stem}  "
            f"remaining={self.seed_manager.remaining_count()}"
        )

    # ── Main per-frame entry point ────────────────────────────────────────────

    def process_frame(self,
                      frame_gray: np.ndarray,
                      hint_box: tuple | None = None) -> dict:
        """
        Process one greyscale frame.

        Parameters
        ----------
        frame_gray : (H, W) uint8
        hint_box   : (x, y, w, h) from LoFTR — skips full-frame search
                     Only used in SEARCHING state.

        Returns
        -------
        result dict — see class docstring.
        """
        t_start = time.perf_counter()

        # YAWN — no processing needed, just return state
        if self.mission == MissionState.YAWN:
            return self._yawn_result()

        fh, fw = frame_gray.shape
        det    = self._det

        template_threshold    = det.get('template_threshold',    0.25)
        orb_confirm_threshold = det.get('orb_confirm_threshold', 8)
        orb_ratio_test        = det.get('orb_ratio_test',        0.75)
        orb_features          = det.get('orb_features',          500)
        zoom_pad              = det.get('zoom_pad',              20)
        roi_pad               = det.get('roi_pad',              120)
        lost_expand           = det.get('lost_expand',           3)
        canny_low             = det.get('canny_low',             50)
        canny_high            = det.get('canny_high',           150)
        phase_min_resp        = det.get('phase_min_resp',        0.005)
        pyramid_levels        = det.get('pyramid_levels',        2)
        pyramid_coarse_thresh = det.get('pyramid_coarse_thresh', 0.15)
        pyramid_refine_pad    = det.get('pyramid_refine_pad',   30)
        phase_refresh_frames  = det.get('phase_refresh_frames', 15)
        centred_threshold     = det.get('centred_threshold',    20)  # px

        track = self.track

        # ── Decide search region ──────────────────────────────────────────────
        search_region   = None
        search_mode_str = "FULL"

        if track.state == TrackState.LOCKED and track.last_bbox is not None:
            search_region   = _bbox_to_search_region(
                track.last_bbox, roi_pad, fh, fw)
            search_mode_str = "ROI"

        elif track.state == TrackState.LOST:
            expand = roi_pad * (1 + track.lost_count)
            if track.last_bbox is not None and track.lost_count < lost_expand:
                search_region   = _bbox_to_search_region(
                    track.last_bbox, expand, fh, fw)
                search_mode_str = "ROI_EXPAND"
                track.lost_count += 1
            else:
                track.state     = TrackState.SEARCHING
                search_region   = None
                search_mode_str = "FULL"

        elif track.state == TrackState.SEARCHING and hint_box is not None:
            hx, hy, hw, hh = hint_box
            cx  = hx + hw // 2
            cy  = hy + hh // 2
            pad = max(hw, hh) // 2 + roi_pad
            search_region   = (
                max(0,  cx - pad), max(0,  cy - pad),
                min(fw, cx + pad), min(fh, cy + pad),
            )
            search_mode_str = "HINT"

        # ── Template match ────────────────────────────────────────────────────
        t0 = time.perf_counter()
        best_score, best_pt, best_scale = 0.0, None, 1.0
        phase_used = False

        if search_region is None:
            best_score, best_pt, best_scale = pyramid_match(
                frame_gray, self.pyramid_templates,
                canny_low, canny_high,
                pyramid_levels, pyramid_coarse_thresh, pyramid_refine_pad,
            )
        else:
            sr_x1, sr_y1, sr_x2, sr_y2 = search_region
            sr_x1 = max(0, sr_x1);  sr_y1 = max(0, sr_y1)
            sr_x2 = min(fw, sr_x2); sr_y2 = min(fh, sr_y2)
            roi_patch = frame_gray[sr_y1:sr_y2, sr_x1:sr_x2]

            if (search_mode_str == "ROI" and
                    track.phase_ref is not None and
                    roi_patch.shape[0] >= track.phase_ref.shape[0] and
                    roi_patch.shape[1] >= track.phase_ref.shape[1]):
                patch_f = np.float32(cv2.resize(
                    roi_patch,
                    (track.phase_ref.shape[1], track.phase_ref.shape[0])
                ))
                (dx, dy), response = cv2.phaseCorrelate(track.phase_ref, patch_f)
                if response >= phase_min_resp:
                    pcx, pcy = track.phase_center
                    pred_cx  = int(np.clip(pcx + dx,
                                           self.ref_w // 2, fw - self.ref_w // 2))
                    pred_cy  = int(np.clip(pcy + dy,
                                           self.ref_h // 2, fh - self.ref_h // 2))
                    best_pt    = (pred_cx - self.ref_w // 2,
                                  pred_cy - self.ref_h // 2)
                    best_scale = 1.0
                    best_score = min(0.95, 0.4 + response * 8)
                    phase_used = True
                else:
                    best_score, best_pt, best_scale = self._edge_match_roi(
                        roi_patch, (sr_x1, sr_y1), canny_low, canny_high)
            else:
                best_score, best_pt, best_scale = self._edge_match_roi(
                    roi_patch, (sr_x1, sr_y1), canny_low, canny_high)

        t_template_ms = (time.perf_counter() - t0) * 1000

        # ── ORB confirmation ──────────────────────────────────────────────────
        t1 = time.perf_counter()
        orb_matches = 0
        lock_box    = None

        if best_score > template_threshold and best_pt is not None:
            x, y = best_pt
            sw   = int(self.ref_w * best_scale)
            sh   = int(self.ref_h * best_scale)
            rx1  = max(0,  x - zoom_pad)
            ry1  = max(0,  y - zoom_pad)
            rx2  = min(fw, x + sw + zoom_pad)
            ry2  = min(fh, y + sh + zoom_pad)
            roi  = frame_gray[ry1:ry2, rx1:rx2]
            lock_box = (rx1, ry1, rx2, ry2)

            orb = cv2.ORB_create(nfeatures=orb_features)
            _, des_roi = orb.detectAndCompute(roi, None)
            if des_roi is not None and len(des_roi) > 0:
                bf      = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
                matches = bf.knnMatch(self.des_ref, des_roi, k=2)
                for pair in matches:
                    if len(pair) == 2:
                        m, n = pair
                        if m.distance < orb_ratio_test * n.distance:
                            orb_matches += 1

        t_orb_ms  = (time.perf_counter() - t1) * 1000
        confirmed = orb_matches >= orb_confirm_threshold

        # ── Update track state machine ────────────────────────────────────────
        state_changed = False

        if lock_box is not None and best_score > template_threshold:
            rx1, ry1, rx2, ry2 = lock_box
            track.last_bbox    = lock_box
            track.phase_center = ((rx1 + rx2) // 2, (ry1 + ry2) // 2)

            if confirmed:
                track.lost_count      = 0
                track.confirmed_count += 1

                if track.state != TrackState.LOCKED:
                    track.state   = TrackState.LOCKED
                    state_changed = True
                    track.phase_ref, track.phase_center = _build_phase_ref(
                        frame_gray, lock_box, roi_pad, fh, fw)

                elif track.confirmed_count % phase_refresh_frames == 0:
                    track.phase_ref, track.phase_center = _build_phase_ref(
                        frame_gray, lock_box, roi_pad, fh, fw)
        else:
            if track.state == TrackState.LOCKED:
                track.state      = TrackState.LOST
                track.lost_count = 0
                state_changed    = True

        # ── Update mission state ──────────────────────────────────────────────
        # Once confirmed locked → move to ACQUIRE so caller knows to centre
        if (confirmed and
                track.state == TrackState.LOCKED and
                self.mission == MissionState.SEARCHING):
            self.mission  = MissionState.ACQUIRE
            state_changed = True
            log.info(
                f"ACQUIRE triggered — seed={self.seed_manager.active_seed()}  "
                f"score={best_score:.3f}  matches={orb_matches}"
            )

        # ── Centre error ──────────────────────────────────────────────────────
        centre_err = None
        centred    = False
        if lock_box is not None:
            bx1, by1, bx2, by2 = lock_box
            bcx = (bx1 + bx2) // 2
            bcy = (by1 + by2) // 2
            err_x = bcx - fw // 2
            err_y = bcy - fh // 2
            centre_err = (err_x, err_y)
            centred    = (abs(err_x) < centred_threshold and
                          abs(err_y) < centred_threshold)

        t_total_ms = (time.perf_counter() - t_start) * 1000

        return {
            'state'          : track.state,
            'mission_state'  : self.mission,
            'confirmed'      : confirmed,
            'lock_box'       : lock_box,
            'centre_err'     : centre_err,
            'centred'        : centred,
            'best_score'     : best_score,
            'orb_matches'    : orb_matches,
            'search_mode'    : search_mode_str,
            'phase_used'     : phase_used,
            'state_changed'  : state_changed,
            'active_seed'    : self.seed_manager.active_seed(),
            'seeds_remaining': self.seed_manager.remaining_count(),
            'seeds_acquired' : len(self.seed_manager.acquired_list),
            't_template_ms'  : round(t_template_ms, 2),
            't_orb_ms'       : round(t_orb_ms,      2),
            't_total_ms'     : round(t_total_ms,     2),
        }

    # ── acquire() — called by nav layer when drone is centred ─────────────────

    def acquire(self,
                gray_frame:  np.ndarray,
                hd_frame:    np.ndarray,
                vo_coords:   tuple) -> dict:
        """
        Confirm and log a target acquisition.

        Call this when:
            result['mission_state'] == MissionState.ACQUIRE
            AND result['centred'] == True
            (drone is hovering, target is centred beneath)

        Steps
        -----
        1. Run 128×128 seed match on hd_frame
        2. If match score >= match_threshold:
               log coords + HD image
               mark seed as acquired in SeedManager
               load next seed (or enter YAWN if all done)
        3. Return acquire result dict

        Parameters
        ----------
        gray_frame : current down-cam greyscale frame
        hd_frame   : current HD BGR frame from main camera (1280×720)
        vo_coords  : (x, y, z) position from VO at this moment

        Returns
        -------
        {
            'acquired'    : bool   — True if seed match confirmed
            'match_score' : float
            'seed_path'   : str
            'vo_coords'   : tuple
            'seeds_remaining': int
            'mission_state'  : MissionState
        }
        """
        seed_path       = self.seed_manager.active_seed()
        match_threshold = self._det.get('match_128_threshold', 0.25)

        if seed_path is None:
            # Already done — shouldn't normally reach here
            return {
                'acquired'       : False,
                'match_score'    : 0.0,
                'seed_path'      : None,
                'vo_coords'      : vo_coords,
                'seeds_remaining': 0,
                'mission_state'  : MissionState.YAWN,
            }

        match_score = match_128(hd_frame, seed_path)
        log.info(
            f"acquire() — seed={Path(seed_path).stem}  "
            f"match_score={match_score:.3f}  "
            f"threshold={match_threshold}"
        )

        acquired = match_score >= match_threshold

        if acquired:
            self.seed_manager.mark_acquired(
                seed_path   = seed_path,
                vo_coords   = vo_coords,
                hd_image    = hd_frame.copy(),
                match_score = match_score,
            )
            # Load next seed or enter YAWN
            self._load_active_seed()
        else:
            # Match failed — not this target, go back to searching
            log.info(
                f"  match failed ({match_score:.3f} < {match_threshold}) "
                f"— releasing lock, back to SEARCHING"
            )
            self.track   = TrackContext()
            self.mission = MissionState.SEARCHING

        return {
            'acquired'       : acquired,
            'match_score'    : match_score,
            'seed_path'      : seed_path,
            'vo_coords'      : vo_coords,
            'seeds_remaining': self.seed_manager.remaining_count(),
            'mission_state'  : self.mission,
        }

    # ── YAWN result ───────────────────────────────────────────────────────────

    def _yawn_result(self) -> dict:
        """Result dict for YAWN state — all seeds done."""
        return {
            'state'          : TrackState.SEARCHING,
            'mission_state'  : MissionState.YAWN,
            'confirmed'      : False,
            'lock_box'       : None,
            'centre_err'     : None,
            'centred'        : False,
            'best_score'     : 0.0,
            'orb_matches'    : 0,
            'search_mode'    : 'YAWN',
            'phase_used'     : False,
            'state_changed'  : False,
            'active_seed'    : None,
            'seeds_remaining': 0,
            'seeds_acquired' : len(self.seed_manager.acquired_list),
            't_template_ms'  : 0.0,
            't_orb_ms'       : 0.0,
            't_total_ms'     : 0.0,
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _edge_match_roi(self, roi_patch, offset, canny_low, canny_high):
        roi_edges  = cv2.Canny(roi_patch, canny_low, canny_high)
        best_score = 0.0
        best_pt    = None
        best_scale = 1.0
        ox, oy     = offset
        for s, edges_full, _, _ in self.pyramid_templates:
            et_h, et_w = edges_full.shape
            if roi_edges.shape[0] < et_h or roi_edges.shape[1] < et_w:
                continue
            res = cv2.matchTemplate(roi_edges, edges_full, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val > best_score:
                best_score = max_val
                best_pt    = (max_loc[0] + ox, max_loc[1] + oy)
                best_scale = s
        return best_score, best_pt, best_scale

    def reset(self):
        """Full reset — reloads first seed, clears track."""
        self._load_active_seed()

    # ── Visualisation ─────────────────────────────────────────────────────────

    def draw_annotated(self, frame_bgr: np.ndarray,
                       result: dict,
                       ref_display_width: int = 120) -> np.ndarray:
        disp   = frame_bgr.copy()
        fh, fw = disp.shape[:2]

        mission_colour = {
            MissionState.SEARCHING: (0,  165, 255),
            MissionState.ACQUIRE  : (0,  255,   0),
            MissionState.YAWN     : (255, 200,  0),
        }.get(result['mission_state'], (200, 200, 200))

        if result['lock_box'] is not None:
            rx1, ry1, rx2, ry2 = result['lock_box']
            cv2.rectangle(disp, (rx1, ry1), (rx2, ry2), mission_colour, 3)

            # Centre crosshair
            bcx = (rx1 + rx2) // 2
            bcy = (ry1 + ry2) // 2
            cv2.line(disp, (fw//2, fh//2), (bcx, bcy), (255, 255, 0), 1)
            cv2.circle(disp, (bcx, bcy), 4, mission_colour, -1)

            if result['centred']:
                cv2.putText(disp, "CENTRED", (rx1, max(0, ry1-8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Seed ref thumbnail top-right
        if self.ref_bgr is not None:
            rw = ref_display_width
            rh = int(rw * self.ref_bgr.shape[0] / self.ref_bgr.shape[1])
            ref_small = cv2.resize(self.ref_bgr, (rw, rh))
            xoff = fw - rw - 10
            if xoff >= 0 and rh <= fh:
                disp[10:10+rh, xoff:xoff+rw] = ref_small

        # Status overlay
        seed_name = (Path(result['active_seed']).stem
                     if result['active_seed'] else 'DONE')
        cv2.putText(
            disp,
            f"ORB [{result['mission_state'].name}]  "
            f"seed:{seed_name}  "
            f"{result['seeds_acquired']}/{result['seeds_acquired']+result['seeds_remaining']} found  "
            f"score:{result['best_score']:.3f}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, mission_colour, 2
        )
        cv2.putText(
            disp,
            f"track:{result['state'].name}  "
            f"matches:{result['orb_matches']}  "
            f"mode:{result['search_mode']}  "
            f"tmpl:{result['t_template_ms']:.1f}ms  "
            f"orb:{result['t_orb_ms']:.1f}ms",
            (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1
        )
        if result['centre_err']:
            ex, ey = result['centre_err']
            cv2.putText(
                disp,
                f"err_x:{ex:+d}px  err_y:{ey:+d}px  "
                f"{'CENTRED' if result['centred'] else 'centering...'}",
                (10, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 100), 1
            )
        if result['mission_state'] == MissionState.YAWN:
            cv2.putText(
                disp, "ALL TARGETS ACQUIRED — YAWN — awaiting manual",
                (fw//2 - 220, fh//2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2
            )
        return disp
