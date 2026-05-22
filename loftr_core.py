"""
loftr_core.py
═════════════
Pure algorithm module — LoFTR matching pipeline (v5 logic).

Contains
--------
  _nms_dedup()            Non-maximum suppression deduplication
  _build_heatmap()        Float32 confidence heatmap builder
  _tile_scene()           Overlapping scene tile splitter
  _dominant_colors_lab()  K-means dominant colour extractor
  _color_similarity()     Greedy EMD colour similarity
  _rank_tiles_by_color()  Colour pre-filter for tiles
  _compute_score()        Composite match quality scorer
  _make_palette()         HSV colour palette generator
  Benchmarker             Core matching engine

NO PDF, NO CLI, NO reporting.
Results are plain dicts — consumed by main.py or any caller.

Standalone use
--------------
    from loftr_core import Benchmarker
    bench  = Benchmarker(cfg, scene_path)
    result = bench.process_seed("seed.jpg")
    print(result["score"], result["n_inliers"])

Triggered by main.py for all three modes:
    bench-video   — process_seed() on each file in seeds_dir
    bench-live    — process_frame() on webcam frames in a loop
    run-live      — process_frame() feeds navigation layer (see main.py)
"""

import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

# ── kornia LoFTR ──────────────────────────────────────────────────────────────
try:
    from kornia.feature import LoFTR as KorniaLoFTR
except ImportError:
    raise ImportError(
        "kornia not installed.\n"
        "  pip install kornia kornia-rs torch\n"
    )

# ── kornia RANSAC (MAGSAC++) ──────────────────────────────────────────────────
try:
    from kornia.geometry.ransac import RANSAC as KorniaRANSAC
    _KORNIA_RANSAC_AVAILABLE = True
except ImportError:
    _KORNIA_RANSAC_AVAILABLE = False

log = logging.getLogger("loftr_core")


# ─────────────────────────────────────────────────────────────────────────────
# Colour palette
# ─────────────────────────────────────────────────────────────────────────────

def _make_palette(n: int) -> list:
    colours = []
    for i in range(n):
        hue = int(180 * i / max(n, 1))
        hsv = np.array([[[hue, 230, 255]]], dtype=np.uint8)
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
        colours.append((int(bgr[0]), int(bgr[1]), int(bgr[2])))
    return colours


# ─────────────────────────────────────────────────────────────────────────────
# NMS deduplication
# ─────────────────────────────────────────────────────────────────────────────

def _nms_dedup(m_seed: np.ndarray,
               m_scene: np.ndarray,
               confs: np.ndarray,
               radius: int) -> np.ndarray:
    """
    Non-maximum suppression deduplication.

    Sorts by descending confidence; suppresses any later match whose
    seed-space OR scene-space coords fall within `radius` px (L-inf) of
    an already-accepted match.

    Returns 1-D integer array of accepted indices (ascending).
    """
    order      = np.argsort(-confs)
    seed_px    = np.round(m_seed).astype(np.int32)
    scene_px   = np.round(m_scene).astype(np.int32)
    keep_idx   = []
    accepted_s = []
    accepted_q = []

    for idx in order:
        sp = seed_px[idx]
        qp = scene_px[idx]
        suppressed = False
        for a_sp, a_qp in zip(accepted_s, accepted_q):
            if (np.abs(sp - a_sp).max() <= radius or
                    np.abs(qp - a_qp).max() <= radius):
                suppressed = True
                break
        if not suppressed:
            keep_idx.append(idx)
            accepted_s.append(sp)
            accepted_q.append(qp)

    return np.sort(np.array(keep_idx, dtype=np.int64))


# ─────────────────────────────────────────────────────────────────────────────
# Confidence heatmap
# ─────────────────────────────────────────────────────────────────────────────

def _build_heatmap(inlier_scene_kpts: np.ndarray,
                   inlier_confs: np.ndarray,
                   scene_shape: tuple,
                   sigma: float = 15.0) -> np.ndarray:
    """
    Build float32 confidence heatmap in original scene pixel space.

    Each inlier is splatted as a 2-D Gaussian (amplitude = confidence,
    std = sigma px). Result normalised to [0, 1].
    """
    H, W = scene_shape[:2]
    hmap = np.zeros((H, W), dtype=np.float64)

    if len(inlier_scene_kpts) == 0:
        return hmap.astype(np.float32)

    ks  = int(np.ceil(3 * sigma))
    xs  = np.arange(-ks, ks + 1, dtype=np.float64)
    g1d = np.exp(-0.5 * (xs / sigma) ** 2)

    for (x, y), conf in zip(inlier_scene_kpts, inlier_confs):
        cx, cy = int(round(x)), int(round(y))
        x0, x1 = max(0, cx - ks), min(W, cx + ks + 1)
        y0, y1 = max(0, cy - ks), min(H, cy + ks + 1)
        kx0, kx1 = x0 - (cx - ks), x1 - (cx - ks)
        ky0, ky1 = y0 - (cy - ks), y1 - (cy - ks)
        if x0 >= x1 or y0 >= y1:
            continue
        patch = np.outer(g1d[ky0:ky1], g1d[kx0:kx1]) * float(conf)
        hmap[y0:y1, x0:x1] += patch

    mx = hmap.max()
    if mx > 0:
        hmap /= mx
    return hmap.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Scene tiling
# ─────────────────────────────────────────────────────────────────────────────

def _tile_scene(scene_bgr: np.ndarray,
                tile_size: int,
                overlap: float) -> list:
    """
    Split scene_bgr into overlapping square tiles.

    Each element: {'tile': (H,W,3) uint8, 'ox': int, 'oy': int}
    """
    H, W  = scene_bgr.shape[:2]
    step  = max(1, int(tile_size * (1.0 - overlap)))
    seen  = set()
    tiles = []

    def _add(x: int, y: int):
        if (x, y) in seen:
            return
        seen.add((x, y))
        x2   = min(x + tile_size, W)
        y2   = min(y + tile_size, H)
        crop = scene_bgr[y:y2, x:x2]
        if crop.shape[0] < tile_size or crop.shape[1] < tile_size:
            pad = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
            pad[:crop.shape[0], :crop.shape[1]] = crop
            crop = pad
        tiles.append({'tile': crop, 'ox': x, 'oy': y})

    for y in range(0, max(1, H - tile_size + 1), step):
        for x in range(0, max(1, W - tile_size + 1), step):
            _add(x, y)
    _add(max(0, W - tile_size), max(0, H - tile_size))

    if not tiles:
        pad = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
        pad[:H, :W] = scene_bgr
        tiles.append({'tile': pad, 'ox': 0, 'oy': 0})

    return tiles


# ─────────────────────────────────────────────────────────────────────────────
# Colour pre-filter
# ─────────────────────────────────────────────────────────────────────────────

def _dominant_colors_lab(bgr_img: np.ndarray, k: int):
    lab  = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB).astype(np.float32)
    flat = lab.reshape(-1, 3)
    if len(flat) > 2000:
        rng  = np.random.default_rng(42)
        flat = flat[rng.choice(len(flat), 2000, replace=False)]
    k_eff    = min(k, max(1, len(flat)))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(
        flat, k_eff, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    labels  = labels.ravel()
    weights = np.array(
        [float(np.sum(labels == i)) / len(labels) for i in range(k_eff)],
        dtype=np.float32,
    )
    return centers.astype(np.float32), weights


def _color_similarity(seed_bgr: np.ndarray,
                      tile_bgr: np.ndarray,
                      k: int) -> float:
    MAX_LAB_DIST = 260.0
    c_s, w_s = _dominant_colors_lab(seed_bgr, k)
    c_t, w_t = _dominant_colors_lab(tile_bgr, k)
    k_s, k_t = len(c_s), len(c_t)
    cost = np.full((k_s, k_t), fill_value=1e9, dtype=np.float64)
    for i in range(k_s):
        for j in range(k_t):
            cost[i, j] = float(np.linalg.norm(c_s[i] - c_t[j])) / MAX_LAB_DIST
    ws = w_s.copy().astype(np.float64)
    wt = w_t.copy().astype(np.float64)
    emd = 0.0
    for _ in range(k_s * k_t):
        if ws.max() < 1e-9 or wt.max() < 1e-9:
            break
        ci    = cost.copy()
        i, j  = np.unravel_index(np.argmin(ci), ci.shape)
        flow  = min(ws[i], wt[j])
        emd  += flow * cost[i, j]
        ws[i] -= flow
        wt[j] -= flow
        cost[i, j] = 1e9
    return float(1.0 - min(emd, 1.0))


def _rank_tiles_by_color(seed_bgr: np.ndarray,
                         tiles: list,
                         k: int,
                         top_k: int) -> list:
    for t in tiles:
        t['color_score'] = _color_similarity(seed_bgr, t['tile'], k)
    ranked = sorted(tiles, key=lambda t: t['color_score'], reverse=True)
    chosen = ranked[:top_k]
    log.debug(
        f"  Color pre-filter: {top_k}/{len(tiles)} tiles kept, "
        f"scores {[round(t['color_score'], 3) for t in chosen]}"
    )
    return chosen


# ─────────────────────────────────────────────────────────────────────────────
# Scoring
# ─────────────────────────────────────────────────────────────────────────────

def _compute_score(inlier_scene_kpts: np.ndarray,
                   inlier_confs: np.ndarray,
                   cfg: dict,
                   frame_shape: tuple,
                   hull_area: float = 0.0) -> dict:
    """
    Composite match quality score.

    Components: match_ratio · conf · spread · overlap_area
    Optional degeneracy penalty on near-planar point configs.

    Returns dict with keys:
        score, match_ratio, conf_score, spread_score,
        overlap_score, n_inliers, degenerate
    """
    n_inliers    = len(inlier_scene_kpts)
    base_ceiling = max(cfg.get('score_match_ceiling', 50), 1)
    seed_px      = cfg.get('_seed_pixel_count', 640 * 640)
    scale_factor = max(0.1, seed_px / (640.0 * 640.0))
    ceiling      = max(4, round(base_ceiling * scale_factor))
    match_ratio  = min(1.0, n_inliers / ceiling)
    conf_score   = float(np.mean(inlier_confs)) if n_inliers > 0 else 0.0

    if n_inliers >= 2:
        fh, fw = frame_shape[:2]
        pts    = inlier_scene_kpts
        span_x = (pts[:, 0].max() - pts[:, 0].min()) / fw
        span_y = (pts[:, 1].max() - pts[:, 1].min()) / fh
        spread = min(1.0, (span_x + span_y) / 2.0 * 2.5)
    else:
        spread = 0.0

    scene_area = frame_shape[0] * frame_shape[1]
    overlap    = min(1.0, hull_area / scene_area) if scene_area > 0 else 0.0

    wm = cfg.get('score_weight_match_ratio', 0.40)
    wc = cfg.get('score_weight_conf',        0.30)
    ws = cfg.get('score_weight_spread',      0.30)
    wo = cfg.get('overlap_weight',           0.15)
    total_w   = wm + wc + ws + wo
    composite = (wm * match_ratio + wc * conf_score +
                 ws * spread      + wo * overlap) / total_w

    degenerate      = False
    degen_threshold = cfg.get('degeneracy_threshold', 1000)
    degen_penalty   = cfg.get('degeneracy_penalty',   0.5)

    if n_inliers >= 2:
        try:
            pts_c = inlier_scene_kpts - inlier_scene_kpts.mean(axis=0)
            cond  = np.linalg.cond(pts_c)
            if cond > degen_threshold:
                degenerate = True
                composite *= degen_penalty
                log.debug(f"  Degeneracy: cond={cond:.0f} → penalty {degen_penalty}×")
        except np.linalg.LinAlgError:
            pass

    return {
        'score'        : round(composite * 100, 2),
        'match_ratio'  : round(match_ratio  * 100, 2),
        'conf_score'   : round(conf_score   * 100, 2),
        'spread_score' : round(spread       * 100, 2),
        'overlap_score': round(overlap      * 100, 2),
        'n_inliers'    : n_inliers,
        'degenerate'   : degenerate,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Benchmarker — core matching engine
# ─────────────────────────────────────────────────────────────────────────────

class Benchmarker:
    """
    Core LoFTR matching engine.

    Supports three calling patterns:
    ─────────────────────────────────
    1. Seed-file mode (bench-video / bench-live benchmark):
           result = bench.process_seed("path/to/seed.jpg")

    2. Frame mode (bench-live / run-live):
           bench.set_seed("path/to/seed.jpg")   # once
           result = bench.process_frame(bgr_frame)  # per frame

    3. Multi-seed benchmark loop (bench-video):
           for seed_path in seed_files:
               result = bench.process_seed(str(seed_path))

    Result dict keys (same for all modes)
    ──────────────────────────────────────
    detected, score, n_inliers, n_raw_matches, inlier_ratio,
    match_ratio, conf_score, spread_score, overlap_score, degenerate,
    box (x,y,w,h), hull, hull_area,
    inlier_seed_idx, inlier_scene_kpts, inlier_confs,
    seed_name, rotation_angle,
    t_loftr_ms, t_dedup_ms, t_fmatrix_ms, t_heatmap_ms,
    t_orb_ms, t_total_ms,
    seed_keypoints, seed_img_bgr, seed_img_rot_bgr
    """

    def __init__(self, cfg: dict, scene_path: str | None = None):
        """
        Parameters
        ----------
        cfg        : config dict (from config.yaml)
        scene_path : path to the scene image.
                     Pass None to set later via set_scene(bgr_frame).
                     Used for bench-video mode.
                     In run-live / bench-live the scene is a live frame —
                     call set_scene(frame) each iteration instead.
        """
        self.cfg    = cfg
        self.device = torch.device('cpu')
        log.info(f"Device: {self.device}")

        self.scene_bgr     = None
        self.scene_tensor  = None
        self.scene_scale   = None
        self.pyramid_tensors = None
        self.scene_tiles   = None
        self.tile_tensors  = None
        self._tile_id_to_idx = None

        # Cached seed (for process_frame)
        self._seed_bgr  = None
        self._seed_name = None

        self._init_models()

        if scene_path is not None:
            bgr = cv2.imread(scene_path)
            if bgr is None:
                raise FileNotFoundError(f"Scene image not found: {scene_path}")
            self.set_scene(bgr)

    # ── Model initialisation ──────────────────────────────────────────────────

    def _init_models(self):
        pretrained = self.cfg.get('loftr_pretrained', 'outdoor')
        log.info(f"Loading LoFTR ({pretrained}) …")
        self.matcher = KorniaLoFTR(pretrained=pretrained).eval().to(self.device)
        log.info("LoFTR ready.")

        ransac_method = self.cfg.get('ransac_method', 'magsac++').lower()
        if ransac_method == 'magsac++' and _KORNIA_RANSAC_AVAILABLE:
            log.info("RANSAC backend: MAGSAC++ (kornia)")
            self._magsac              = True
            self._magsac_base_inl_th  = float(self.cfg.get('fmatrix_reproj_threshold', 2.0))
            self._magsac_confidence   = float(self.cfg.get('fmatrix_confidence', 0.999))
        else:
            if ransac_method == 'magsac++' and not _KORNIA_RANSAC_AVAILABLE:
                log.warning("kornia RANSAC unavailable — falling back to cv2 RANSAC")
            self._magsac             = None
            self._magsac_base_inl_th = float(self.cfg.get('fmatrix_reproj_threshold', 2.0))
            self._magsac_confidence  = float(self.cfg.get('fmatrix_confidence', 0.999))
            log.info("RANSAC backend: cv2 FM_RANSAC")

    # ── Scene management ──────────────────────────────────────────────────────

    def set_scene(self, bgr: np.ndarray):
        """
        Set or replace the scene image.

        Call once for bench-video (static scene).
        Call every frame for run-live / bench-live (webcam scene IS the frame).
        """
        self.scene_bgr = self._resize_to_megapixels(bgr, target_mpx=1.6)
        log.info(
            f"Scene: {self.scene_bgr.shape[1]}×{self.scene_bgr.shape[0]} "
            f"({self.scene_bgr.shape[0] * self.scene_bgr.shape[1] / 1e6:.2f} MP)"
        )
        self.scene_tensor, self.scene_scale = self._to_loftr_tensor(self.scene_bgr)

        # Gaussian pyramid (optional)
        if self.cfg.get('use_pyramid', False):
            n_levels = int(self.cfg.get('pyramid_levels', 3))
            self.pyramid_tensors = [(self.scene_tensor, self.scene_scale)]
            pyr_img = self.scene_bgr.copy()
            for lvl in range(1, n_levels):
                pyr_img = cv2.pyrDown(pyr_img)
                t, s    = self._to_loftr_tensor(pyr_img)
                eff_sx  = s[0] * (2 ** lvl)
                eff_sy  = s[1] * (2 ** lvl)
                self.pyramid_tensors.append((t, (eff_sx, eff_sy)))
            log.info(f"Pyramid: {len(self.pyramid_tensors)} levels ready")
        else:
            self.pyramid_tensors = None

        # Tiling (optional)
        if self.cfg.get('use_tiling', False):
            tile_size    = int(self.cfg.get('tile_size', 512))
            tile_overlap = float(self.cfg.get('tile_overlap', 0.25))
            self.scene_tiles  = _tile_scene(self.scene_bgr, tile_size, tile_overlap)
            self.tile_tensors = [self._to_loftr_tensor(t['tile']) for t in self.scene_tiles]
            self._tile_id_to_idx = {id(t): i for i, t in enumerate(self.scene_tiles)}
            log.info(f"Tiling: {len(self.scene_tiles)} tiles")
        else:
            self.scene_tiles     = None
            self.tile_tensors    = None
            self._tile_id_to_idx = None

    def set_seed(self, seed_path: str):
        """
        Pre-load a seed for repeated process_frame() calls (live modes).
        """
        bgr = cv2.imread(seed_path)
        if bgr is None:
            raise FileNotFoundError(f"Seed not found: {seed_path}")
        self._seed_bgr  = bgr
        self._seed_name = Path(seed_path).stem
        log.info(f"Seed loaded: {self._seed_name}")

    # ── Image utilities ───────────────────────────────────────────────────────

    @staticmethod
    def _resize_to_megapixels(img: np.ndarray, target_mpx: float = 1.6) -> np.ndarray:
        h, w = img.shape[:2]
        if h * w <= target_mpx * 1e6:
            return img
        scale = np.sqrt(target_mpx * 1e6 / (h * w))
        return cv2.resize(img, (int(w * scale), int(h * scale)),
                          interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def _rotate_image(img: np.ndarray, angle_deg: float) -> np.ndarray:
        if angle_deg == 0:
            return img
        h, w = img.shape[:2]
        M    = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -float(angle_deg), 1.0)
        return cv2.warpAffine(img, M, (w, h),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)

    def _to_loftr_tensor(self, bgr_img: np.ndarray):
        max_size     = self.cfg.get('loftr_max_size', 640)
        h_orig, w_orig = bgr_img.shape[:2]
        scale = min(max_size / max(h_orig, w_orig), 1.0)
        if scale < 1.0:
            new_w = (int(w_orig * scale) // 8) * 8
            new_h = (int(h_orig * scale) // 8) * 8
            resized = cv2.resize(bgr_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            new_w = (w_orig // 8) * 8
            new_h = (h_orig // 8) * 8
            resized = (cv2.resize(bgr_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                       if (new_w != w_orig or new_h != h_orig) else bgr_img)
        grey = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        t    = torch.from_numpy(grey).float() / 255.0
        t    = t.unsqueeze(0).unsqueeze(0).to(self.device)
        sx   = w_orig / new_w
        sy   = h_orig / new_h
        return t, (sx, sy)

    # ── ORB rotation pre-alignment ────────────────────────────────────────────

    def _orb_dominant_orientation(self, seed_bgr: np.ndarray) -> tuple:
        t0   = time.time()
        orb  = cv2.ORB_create(nfeatures=500)
        grey = cv2.cvtColor(seed_bgr, cv2.COLOR_BGR2GRAY)
        kps  = orb.detect(grey, None)
        t_ms = (time.time() - t0) * 1000

        if len(kps) < 5:
            return None, round(t_ms, 1)

        angles_rad = np.deg2rad([k.angle for k in kps])
        weights    = np.array([k.response for k in kps], dtype=np.float64)
        weights   /= weights.sum()
        sin_mean   = np.sum(weights * np.sin(angles_rad))
        cos_mean   = np.sum(weights * np.cos(angles_rad))
        dom_angle  = float(np.rad2deg(np.arctan2(sin_mean, cos_mean))) % 360.0
        return dom_angle, round(t_ms, 1)

    def _narrow_rotation_angles(self, seed_bgr: np.ndarray) -> tuple:
        cfg_angles = list(self.cfg.get('rotation_angles', [0]))
        dom_angle, t_orb_ms = self._orb_dominant_orientation(seed_bgr)

        if dom_angle is None or len(cfg_angles) <= 1:
            return cfg_angles, t_orb_ms

        def _ang_dist(a, b):
            d = abs(float(a) - b) % 360.0
            return d if d <= 180.0 else 360.0 - d

        reordered = sorted(cfg_angles, key=lambda a: _ang_dist(a, dom_angle))
        return reordered, t_orb_ms

    # ── Single-rotation matching ──────────────────────────────────────────────

    def _run_matching_single(self,
                             seed_bgr_orig: np.ndarray,
                             seed_bgr_rot:  np.ndarray,
                             seed_name:     str,
                             angle:         float) -> dict:
        seed_tensor, seed_scale = self._to_loftr_tensor(seed_bgr_rot)

        t0 = time.time()
        with torch.no_grad():
            output = self.matcher({'image0': seed_tensor, 'image1': self.scene_tensor})
        t_loftr = (time.time() - t0) * 1000

        mkpts0_raw = output['keypoints0'].cpu().numpy()
        mkpts1_raw = output['keypoints1'].cpu().numpy()
        mconf_raw  = output['confidence'].cpu().numpy()

        mkpts0 = mkpts0_raw * np.array([seed_scale[0],       seed_scale[1]])
        mkpts1 = mkpts1_raw * np.array([self.scene_scale[0], self.scene_scale[1]])

        if self.cfg.get('loftr_conf_adaptive', True) and len(mconf_raw) > 0:
            conf_thr = max(0.05, float(mconf_raw.mean()) - 0.5 * float(mconf_raw.std()))
        else:
            conf_thr = float(self.cfg.get('loftr_conf_threshold', 0.2))

        mask_conf = mconf_raw >= conf_thr
        m_seed    = mkpts0[mask_conf]
        m_scene   = mkpts1[mask_conf]
        confs     = mconf_raw[mask_conf]
        n_raw     = int(mask_conf.sum())

        # ── skeleton result ───────────────────────────────────────────────────
        result = {
            'seed_name'         : seed_name,
            'rotation_angle'    : angle,
            'detected'          : False,
            'n_seed_kpts'       : n_raw,
            'n_scene_kpts'      : len(mkpts1_raw),
            'n_raw_matches'     : n_raw,
            'n_inliers'         : 0,
            'inlier_ratio'      : 0.0,
            'score'             : 0.0,
            'match_ratio'       : 0.0,
            'conf_score'        : 0.0,
            'spread_score'      : 0.0,
            'overlap_score'     : 0.0,
            'degenerate'        : False,
            'box'               : None,
            'inlier_seed_idx'   : [],
            'inlier_scene_kpts' : [],
            'inlier_confs'      : [],
            't_loftr_ms'        : round(t_loftr, 1),
            't_dedup_ms'        : 0.0,
            't_fmatrix_ms'      : 0.0,
            't_heatmap_ms'      : 0.0,
            't_orb_ms'          : 0.0,
            't_total_ms'        : 0.0,
            't_extract_ms'      : round(t_loftr, 1),
            't_match_ms'        : 0.0,
            'hull'              : None,
            'hull_area'         : 0.0,
            'seed_keypoints'    : m_seed,
            'seed_img_bgr'      : seed_bgr_orig,
            'seed_img_rot_bgr'  : seed_bgr_rot,
        }

        if n_raw < self.cfg.get('min_matches', 8):
            return result

        # ── NMS dedup ─────────────────────────────────────────────────────────
        t_dd0      = time.time()
        _seed_diag = (seed_bgr_rot.shape[0]**2 + seed_bgr_rot.shape[1]**2) ** 0.5
        _ref_diag  = (640**2 + 640**2) ** 0.5
        nms_radius = max(1, round(int(self.cfg.get('nms_radius', 3)) * _seed_diag / _ref_diag))
        nms_failed = False
        try:
            keep_idx = _nms_dedup(m_seed, m_scene, confs, nms_radius)
            if len(keep_idx) < 8:
                nms_failed = True
        except Exception:
            nms_failed = True

        if nms_failed:
            pts_key  = np.round(np.hstack([m_seed, m_scene])).astype(np.int32)
            _, uidx  = np.unique(pts_key, axis=0, return_index=True)
            keep_idx = np.sort(uidx)

        m_seed  = m_seed[keep_idx]
        m_scene = m_scene[keep_idx]
        confs   = confs[keep_idx]
        n_unique = len(keep_idx)
        result['t_dedup_ms'] = round((time.time() - t_dd0) * 1000, 1)

        if n_unique < 8:
            return result

        # ── optional homography verify ────────────────────────────────────────
        t0       = time.time()
        h_inmask = None
        if self.cfg.get('use_homography_verify', False) and n_unique >= 4:
            H_mat, h_mask_raw = cv2.findHomography(
                m_seed.astype(np.float32),
                m_scene.astype(np.float32),
                cv2.RANSAC,
                self.cfg.get('homography_reproj_threshold', 5.0),
                confidence=self.cfg.get('fmatrix_confidence', 0.999),
            )
            if H_mat is not None and h_mask_raw is not None:
                h_inmask = h_mask_raw.ravel().astype(bool)

        # ── F-matrix: MAGSAC++ or cv2 ─────────────────────────────────────────
        inmask        = None
        ransac_method = self.cfg.get('ransac_method', 'magsac++').lower()
        coord_scale   = (self.scene_scale[0] + self.scene_scale[1]) / 2.0

        if self._magsac is not None and ransac_method == 'magsac++':
            try:
                pts0_t = torch.from_numpy(m_seed.astype(np.float32))
                pts1_t = torch.from_numpy(m_scene.astype(np.float32))
                _mi    = KorniaRANSAC(
                    model_type='fundamental',
                    inl_th=self._magsac_base_inl_th * coord_scale,
                    batch_size=2048, max_iter=10,
                    confidence=self._magsac_confidence, max_lo_iters=5,
                )
                _, inl_t = _mi(pts0_t, pts1_t)
                inmask   = inl_t.squeeze().cpu().numpy().astype(bool)
            except Exception as e:
                log.warning(f"  MAGSAC++ error ({e}) — cv2 fallback")
                inmask = None

        if inmask is None:
            cv2_inl_th = self._magsac_base_inl_th * coord_scale
            try:
                F, f_mask = cv2.findFundamentalMat(
                    m_seed.astype(np.float32),
                    m_scene.astype(np.float32),
                    cv2.FM_RANSAC,
                    cv2_inl_th,
                    confidence=self.cfg.get('fmatrix_confidence', 0.999),
                )
            except cv2.error as e:
                log.warning(f"  F-matrix cv2 error: {e}")
                result['t_fmatrix_ms'] = round((time.time() - t0) * 1000, 1)
                return result

            if F is None or f_mask is None:
                result['t_fmatrix_ms'] = round((time.time() - t0) * 1000, 1)
                return result

            if f_mask.shape[0] != n_unique:
                f_mask = f_mask[:n_unique]
            if f_mask.shape[0] != n_unique:
                result['t_fmatrix_ms'] = round((time.time() - t0) * 1000, 1)
                return result

            inmask = f_mask.ravel().astype(bool)

        result['t_fmatrix_ms'] = round((time.time() - t0) * 1000, 1)

        if h_inmask is not None and h_inmask.shape[0] == inmask.shape[0]:
            inmask = inmask & h_inmask

        n_inliers    = int(inmask.sum())
        inlier_ratio = n_inliers / n_unique if n_unique > 0 else 0.0

        result['n_raw_matches'] = n_unique
        result['n_seed_kpts']   = n_unique
        result['seed_keypoints'] = m_seed

        min_inliers = self.cfg.get('min_inliers', 4)
        min_ratio   = self.cfg.get('min_inlier_ratio', 0.0)
        if n_inliers < min_inliers or inlier_ratio < min_ratio:
            return result

        inlier_seed_idx = np.where(inmask)[0].tolist()
        inlier_scene    = m_scene[inmask]
        inlier_confs    = confs[inmask]

        pts      = np.int32(inlier_scene)
        hull     = cv2.convexHull(pts)
        hull_area = float(cv2.contourArea(hull))
        x, y, w, h = cv2.boundingRect(hull)
        x = max(0, x);  y = max(0, y)
        w = min(self.scene_bgr.shape[1] - x, w)
        h = min(self.scene_bgr.shape[0] - y, h)

        _score_cfg = dict(self.cfg)
        _score_cfg['_seed_pixel_count'] = seed_bgr_rot.shape[0] * seed_bgr_rot.shape[1]
        sc = _compute_score(inlier_scene, inlier_confs, _score_cfg,
                            self.scene_bgr.shape, hull_area=hull_area)

        if sc['score'] < self.cfg.get('min_detection_score', 0.0):
            return result

        log.info(
            f"  {seed_name}@{angle}°: {n_inliers}/{n_unique} inliers  "
            f"score={sc['score']:.1f}/100  "
            f"{'[DEGENERATE]' if sc['degenerate'] else ''}"
        )

        result.update({
            'detected'          : True,
            'n_inliers'         : n_inliers,
            'inlier_ratio'      : round(inlier_ratio * 100, 1),
            'score'             : sc['score'],
            'match_ratio'       : sc['match_ratio'],
            'conf_score'        : sc['conf_score'],
            'spread_score'      : sc['spread_score'],
            'overlap_score'     : sc['overlap_score'],
            'degenerate'        : sc['degenerate'],
            'box'               : (x, y, w, h),
            'inlier_seed_idx'   : inlier_seed_idx,
            'inlier_scene_kpts' : inlier_scene.tolist(),
            'inlier_confs'      : inlier_confs.tolist(),
            'hull'              : hull,
            'hull_area'         : hull_area,
        })
        return result

    # ── Pyramid matching ──────────────────────────────────────────────────────

    def _run_matching_pyramid(self, seed_bgr_orig, seed_bgr_rot,
                              seed_name, angle) -> dict:
        seed_tensor, seed_scale = self._to_loftr_tensor(seed_bgr_rot)
        best_result = None
        best_score  = -1.0
        t_loftr_total = t_dedup_total = t_fmat_total = 0.0

        empty = self._empty_result(seed_name, angle, seed_bgr_orig, seed_bgr_rot)

        for lvl, (scene_t, scene_s) in enumerate(self.pyramid_tensors):
            t0 = time.time()
            with torch.no_grad():
                out = self.matcher({'image0': seed_tensor, 'image1': scene_t})
            t_loftr_total += (time.time() - t0) * 1000

            pts0 = out['keypoints0'].cpu().numpy() * np.array([seed_scale[0], seed_scale[1]])
            pts1 = out['keypoints1'].cpu().numpy() * np.array([scene_s[0],    scene_s[1]])
            conf = out['confidence'].cpu().numpy()

            if len(conf) == 0:
                continue

            if self.cfg.get('loftr_conf_adaptive', True):
                conf_thr = max(
                    float(self.cfg.get('loftr_conf_threshold', 0.05)),
                    float(conf.mean()) - 0.5 * float(conf.std())
                )
            else:
                conf_thr = float(self.cfg.get('loftr_conf_threshold', 0.05))

            mask_c  = conf >= conf_thr
            m_seed  = pts0[mask_c];  m_scene = pts1[mask_c];  confs = conf[mask_c]
            n_raw   = int(mask_c.sum())

            if n_raw < self.cfg.get('min_matches', 8):
                continue

            t_dd  = time.time()
            _sd   = (seed_bgr_rot.shape[0]**2 + seed_bgr_rot.shape[1]**2) ** 0.5
            _rd   = (640**2 + 640**2) ** 0.5
            nms_r = max(1, round(int(self.cfg.get('nms_radius', 3)) * _sd / _rd))
            try:
                keep = _nms_dedup(m_seed, m_scene, confs, nms_r)
                if len(keep) < 8:
                    raise ValueError()
            except Exception:
                pk   = np.round(np.hstack([m_seed, m_scene])).astype(np.int32)
                _, u = np.unique(pk, axis=0, return_index=True)
                keep = np.sort(u)
            m_seed  = m_seed[keep];  m_scene = m_scene[keep];  confs = confs[keep]
            n_unique = len(keep)
            t_dedup_total += (time.time() - t_dd) * 1000

            if n_unique < 8:
                continue

            tf            = time.time()
            coord_scale   = (scene_s[0] + scene_s[1]) / 2.0
            inmask        = None
            ransac_method = self.cfg.get('ransac_method', 'magsac++').lower()

            if self._magsac is not None and ransac_method == 'magsac++':
                try:
                    _mi  = KorniaRANSAC(
                        model_type='fundamental',
                        inl_th=self._magsac_base_inl_th * coord_scale,
                        batch_size=2048, max_iter=10,
                        confidence=self._magsac_confidence, max_lo_iters=5,
                    )
                    _, inl_t = _mi(
                        torch.from_numpy(m_seed.astype(np.float32)),
                        torch.from_numpy(m_scene.astype(np.float32)),
                    )
                    inmask = inl_t.squeeze().cpu().numpy().astype(bool)
                except Exception:
                    inmask = None

            if inmask is None:
                cv2_th = float(self.cfg.get('fmatrix_reproj_threshold', 2.0)) * coord_scale
                try:
                    F, fm = cv2.findFundamentalMat(
                        m_seed.astype(np.float32), m_scene.astype(np.float32),
                        cv2.FM_RANSAC, cv2_th,
                        confidence=self.cfg.get('fmatrix_confidence', 0.999),
                    )
                    if F is None or fm is None:
                        t_fmat_total += (time.time() - tf) * 1000
                        continue
                    if fm.shape[0] != n_unique:
                        fm = fm[:n_unique]
                    inmask = fm.ravel().astype(bool)
                except cv2.error:
                    t_fmat_total += (time.time() - tf) * 1000
                    continue
            t_fmat_total += (time.time() - tf) * 1000

            n_inliers    = int(inmask.sum())
            inlier_ratio = n_inliers / n_unique if n_unique > 0 else 0.0

            if (n_inliers < self.cfg.get('min_inliers', 4) or
                    inlier_ratio < self.cfg.get('min_inlier_ratio', 0.0)):
                continue

            inlier_scene = m_scene[inmask]
            inlier_confs = confs[inmask]
            pts_i        = np.int32(inlier_scene)
            hull         = cv2.convexHull(pts_i)
            hull_area    = float(cv2.contourArea(hull))
            x, y, w, h   = cv2.boundingRect(hull)
            x = max(0, x);  y = max(0, y)
            w = min(self.scene_bgr.shape[1] - x, w)
            h = min(self.scene_bgr.shape[0] - y, h)

            _sc_cfg = dict(self.cfg)
            _sc_cfg['_seed_pixel_count'] = seed_bgr_rot.shape[0] * seed_bgr_rot.shape[1]
            sc = _compute_score(inlier_scene, inlier_confs, _sc_cfg,
                                self.scene_bgr.shape, hull_area=hull_area)

            if sc['score'] < self.cfg.get('min_detection_score', 0.0):
                continue

            if sc['score'] > best_score:
                best_score  = sc['score']
                best_result = {
                    **empty,
                    'detected'          : True,
                    'n_seed_kpts'       : n_unique,
                    'n_scene_kpts'      : len(pts1),
                    'n_raw_matches'     : n_unique,
                    'n_inliers'         : n_inliers,
                    'inlier_ratio'      : round(inlier_ratio * 100, 1),
                    'score'             : sc['score'],
                    'match_ratio'       : sc['match_ratio'],
                    'conf_score'        : sc['conf_score'],
                    'spread_score'      : sc['spread_score'],
                    'overlap_score'     : sc['overlap_score'],
                    'degenerate'        : sc['degenerate'],
                    'box'               : (x, y, w, h),
                    'hull'              : hull,
                    'hull_area'         : hull_area,
                    'inlier_seed_idx'   : np.where(inmask)[0].tolist(),
                    'inlier_scene_kpts' : inlier_scene.tolist(),
                    'inlier_confs'      : inlier_confs.tolist(),
                    't_loftr_ms'        : round(t_loftr_total, 1),
                    't_dedup_ms'        : round(t_dedup_total, 1),
                    't_fmatrix_ms'      : round(t_fmat_total,  1),
                    't_extract_ms'      : round(t_loftr_total, 1),
                    'seed_keypoints'    : m_seed,
                }

        if best_result is not None:
            return best_result

        empty['t_loftr_ms']   = round(t_loftr_total, 1)
        empty['t_dedup_ms']   = round(t_dedup_total, 1)
        empty['t_fmatrix_ms'] = round(t_fmat_total,  1)
        return empty

    # ── Tiled matching ────────────────────────────────────────────────────────

    def _run_matching_tiled(self, seed_bgr_orig, seed_bgr_rot,
                            seed_name, angle) -> dict:
        use_color = self.cfg.get('use_color_prefilter', True)
        k_colors  = int(self.cfg.get('color_kmeans_k', 4))
        top_k     = int(self.cfg.get('color_top_k', 5))

        tiles = self.scene_tiles
        if use_color:
            tiles = _rank_tiles_by_color(seed_bgr_orig, tiles, k_colors, top_k)

        best_result = None
        best_score  = -1.0
        orig_tensor = self.scene_tensor
        orig_scale  = self.scene_scale

        for tile_info in tiles:
            tile_idx = self._tile_id_to_idx[id(tile_info)]
            self.scene_tensor, self.scene_scale = self.tile_tensors[tile_idx]

            r  = self._run_matching_single(seed_bgr_orig, seed_bgr_rot, seed_name, angle)
            ox, oy = tile_info['ox'], tile_info['oy']

            if r['detected'] and len(r['inlier_scene_kpts']) > 0:
                remapped = [[kx + ox, ky + oy] for kx, ky in r['inlier_scene_kpts']]
                r['inlier_scene_kpts'] = remapped
                pts      = np.int32(remapped)
                hull     = cv2.convexHull(pts)
                hull_a   = float(cv2.contourArea(hull))
                x, y, w, h = cv2.boundingRect(hull)
                SH, SW   = self.scene_bgr.shape[:2]
                r['box']       = (max(0, x), max(0, y),
                                  min(SW - x, w), min(SH - y, h))
                r['hull']      = hull
                r['hull_area'] = hull_a
                _sc_cfg = dict(self.cfg)
                _sc_cfg['_seed_pixel_count'] = seed_bgr_rot.shape[0] * seed_bgr_rot.shape[1]
                sc = _compute_score(
                    np.array(remapped, dtype=np.float32),
                    np.array(r['inlier_confs'], dtype=np.float32),
                    _sc_cfg, self.scene_bgr.shape, hull_area=hull_a
                )
                r.update({k: sc[k] for k in
                           ['score', 'match_ratio', 'conf_score',
                            'spread_score', 'overlap_score', 'degenerate']})

            if r['score'] > best_score:
                best_score  = r['score']
                best_result = r

        self.scene_tensor = orig_tensor
        self.scene_scale  = orig_scale

        if best_result is None:
            return self._run_matching_single(seed_bgr_orig, seed_bgr_rot,
                                             seed_name, angle)
        return best_result

    # ── Empty result skeleton ─────────────────────────────────────────────────

    def _empty_result(self, seed_name, angle, seed_bgr_orig, seed_bgr_rot) -> dict:
        return {
            'seed_name': seed_name, 'rotation_angle': angle,
            'detected': False, 'n_seed_kpts': 0, 'n_scene_kpts': 0,
            'n_raw_matches': 0, 'n_inliers': 0, 'inlier_ratio': 0.0,
            'score': 0.0, 'match_ratio': 0.0, 'conf_score': 0.0,
            'spread_score': 0.0, 'overlap_score': 0.0, 'degenerate': False,
            'box': None, 'hull': None, 'hull_area': 0.0,
            'inlier_seed_idx': [], 'inlier_scene_kpts': [], 'inlier_confs': [],
            't_loftr_ms': 0.0, 't_dedup_ms': 0.0, 't_fmatrix_ms': 0.0,
            't_heatmap_ms': 0.0, 't_orb_ms': 0.0, 't_total_ms': 0.0,
            't_extract_ms': 0.0, 't_match_ms': 0.0,
            'seed_keypoints': np.zeros((0, 2), dtype=np.float32),
            'seed_img_bgr': seed_bgr_orig, 'seed_img_rot_bgr': seed_bgr_rot,
        }

    # ── Public entry points ───────────────────────────────────────────────────

    def process_seed(self, seed_path: str,
                     heatmap_dir=None) -> dict:
        """
        Full pipeline for one seed image file.
        Used by: bench-video mode, bench-live mode (per grabbed frame).

        Parameters
        ----------
        seed_path   : path to seed image
        heatmap_dir : pathlib.Path or None — writes {seed_name}.npy if set
        """
        t_start  = time.time()
        seed_bgr = cv2.imread(seed_path)
        if seed_bgr is None:
            raise FileNotFoundError(f"Seed not found: {seed_path}")
        seed_name = Path(seed_path).stem
        return self._run_pipeline(seed_bgr, seed_name, t_start, heatmap_dir)

    def process_frame(self, frame_bgr: np.ndarray,
                      heatmap_dir=None) -> dict:
        """
        Full pipeline for one live camera frame.
        The scene IS this frame — call set_scene(frame_bgr) first,
        then call this with the same or a different seed.

        Used by: bench-live mode (frame = webcam frame, seed pre-loaded),
                 run-live mode (navigation).

        Parameters
        ----------
        frame_bgr   : BGR frame from webcam / camera
        heatmap_dir : optional path for heatmap export
        """
        if self._seed_bgr is None:
            raise RuntimeError("No seed loaded — call set_seed() first.")
        t_start = time.time()
        self.set_scene(frame_bgr)
        return self._run_pipeline(self._seed_bgr, self._seed_name,
                                  t_start, heatmap_dir)

    def _run_pipeline(self, seed_bgr: np.ndarray, seed_name: str,
                      t_start: float, heatmap_dir) -> dict:
        """Shared rotation loop + heatmap export for both entry points."""
        angles, t_orb_ms = self._narrow_rotation_angles(seed_bgr)
        best_result      = None

        use_tiling  = self.cfg.get('use_tiling',  False) and self.scene_tiles    is not None
        use_pyramid = self.cfg.get('use_pyramid', False) and self.pyramid_tensors is not None

        for angle in angles:
            rot_bgr = self._rotate_image(seed_bgr, angle)
            if use_tiling:
                r = self._run_matching_tiled(seed_bgr, rot_bgr, seed_name, float(angle))
            elif use_pyramid:
                r = self._run_matching_pyramid(seed_bgr, rot_bgr, seed_name, float(angle))
            else:
                r = self._run_matching_single(seed_bgr, rot_bgr, seed_name, float(angle))
            r['t_orb_ms'] = t_orb_ms
            if best_result is None or r['score'] > best_result['score']:
                best_result = r

        if best_result is None:
            best_result = self._empty_result(seed_name, 0, seed_bgr, seed_bgr)
            best_result['t_orb_ms'] = t_orb_ms

        # ── Heatmap export ────────────────────────────────────────────────────
        t_hm0 = time.time()
        if self.cfg.get('export_heatmap', True) and heatmap_dir is not None:
            from pathlib import Path as _P
            ikpts   = np.array(best_result['inlier_scene_kpts'], dtype=np.float32)
            iconf   = np.array(best_result['inlier_confs'],      dtype=np.float32)
            heatmap = _build_heatmap(ikpts, iconf, self.scene_bgr.shape)
            hm_path = _P(heatmap_dir) / f"{seed_name}.npy"
            np.save(str(hm_path), heatmap)
            log.info(f"  Heatmap → {hm_path}")
        best_result['t_heatmap_ms'] = round((time.time() - t_hm0) * 1000, 1)
        best_result['t_total_ms']   = round((time.time() - t_start) * 1000, 1)
        return best_result

    # ── Visualisation helpers ─────────────────────────────────────────────────

    def draw_annotated_scene(self, result: dict) -> np.ndarray:
        disp = self.scene_bgr.copy()
        if not result['detected'] or result['n_inliers'] == 0:
            return disp

        palette = _make_palette(max(result['n_seed_kpts'], 1))
        for seed_i, (sx, sy) in zip(result['inlier_seed_idx'],
                                    result['inlier_scene_kpts']):
            c = palette[seed_i % len(palette)]
            r = self.cfg.get('kpt_radius', 3)
            cv2.circle(disp, (int(sx), int(sy)), r, c, -1)
            cv2.circle(disp, (int(sx), int(sy)), r + 1, (0, 0, 0), 1)

        if result['box']:
            x, y, w, h = result['box']
            score = result['score']
            t_    = score / 100.0
            bc    = (0, int(510 * t_), 255) if t_ < 0.5 \
                    else (0, 255, int(255 * (2 - 2 * t_)))
            if self.cfg.get('draw_bbox', True):
                cv2.rectangle(disp, (x, y), (x + w, y + h), bc, 2)
            if self.cfg.get('draw_hull', True) and result['hull'] is not None:
                cv2.polylines(disp, [result['hull']], True, (255, 255, 255),
                              1, cv2.LINE_AA)
            rot_str  = f"  rot={result['rotation_angle']}°" if result['rotation_angle'] != 0 else ""
            degen    = "  [DEGEN]" if result.get('degenerate') else ""
            badge    = (f"SCORE {score:.1f}/100  |  {result['n_inliers']} inliers"
                        f"  |  ratio={result['inlier_ratio']:.0f}%{rot_str}{degen}")
            bw, bh   = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(disp, (x, y - bh - 10), (x + bw + 8, y - 2), bc, -1)
            cv2.putText(disp, badge, (x + 4, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

        ov = disp.copy()
        cv2.rectangle(ov, (3, 3), (480, 105), (0, 0, 0), -1)
        disp = cv2.addWeighted(ov, 0.65, disp, 0.35, 0)
        cv2.putText(disp, f"Seed: {result['seed_name']}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)
        status = "DETECTED" if result['detected'] else "NOT DETECTED"
        colour = (0, 255, 0) if result['detected'] else (0, 0, 255)
        cv2.putText(disp, status, (8, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
        cv2.putText(
            disp,
            f"matches:{result['n_raw_matches']}  inliers:{result['n_inliers']}  "
            f"ratio:{result['inlier_ratio']:.0f}%  rot:{result['rotation_angle']}°  "
            f"total:{result['t_total_ms']:.0f}ms",
            (8, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1
        )
        cv2.putText(
            disp,
            f"loftr:{result['t_loftr_ms']:.0f}ms  "
            f"dedup:{result['t_dedup_ms']:.0f}ms  "
            f"fmat:{result['t_fmatrix_ms']:.0f}ms  "
            f"orb:{result['t_orb_ms']:.0f}ms",
            (8, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 160, 160), 1
        )
        cv2.putText(
            disp,
            f"overlap:{result.get('overlap_score', 0):.1f}%  "
            f"{'DEGENERATE' if result.get('degenerate') else 'OK'}",
            (8, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 160, 160), 1
        )
        return disp

    @staticmethod
    def draw_seed_normal(result: dict) -> np.ndarray:
        return result['seed_img_bgr'].copy()

    @staticmethod
    def draw_seed_with_points_marked(result: dict) -> np.ndarray:
        disp       = result['seed_img_rot_bgr'].copy()
        kpts       = result['seed_keypoints']
        palette    = _make_palette(max(len(kpts), 1))
        inlier_set = set(result['inlier_seed_idx'])
        for i, (x, y) in enumerate(kpts):
            c = palette[i % len(palette)]
            cv2.circle(disp, (int(x), int(y)), 3, c, -1)
            if i in inlier_set:
                cv2.circle(disp, (int(x), int(y)), 5, (255, 255, 255), 1)
            else:
                cv2.circle(disp, (int(x), int(y)), 4, (0, 0, 0), 1)
        n_in  = result['n_inliers']
        label = f"{result['seed_name']}  {len(kpts)}matches  {n_in}inliers"
        cv2.putText(disp, label, (2, 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.27, (255, 255, 255), 1)
        return disp

    @staticmethod
    def draw_seed_with_points_text(result: dict, max_pts: int = 18) -> np.ndarray:
        seed       = result['seed_img_rot_bgr'].copy()
        kpts       = result['seed_keypoints']
        sw         = seed.shape[1]
        panel_h    = 80
        panel      = np.full((panel_h, sw, 3), 240, dtype=np.uint8)
        inlier_set = set(result['inlier_seed_idx'])
        cv2.putText(panel, f"matches:{len(kpts)}", (3, 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.27, (0, 120, 200), 1)
        cv2.putText(panel, f"inl:{result['n_inliers']}", (72, 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.27, (0, 160, 60), 1)
        col_w = sw // 2
        show  = kpts[:max_pts]
        row_h = max(8, (panel_h - 16) // max((len(show) + 1) // 2, 1))
        for i, (x, y) in enumerate(show):
            col = i % 2;  row = i // 2
            cx  = 3 + col * col_w;  cy = 16 + row * row_h
            if cy + 8 > panel_h:
                break
            colour = (0, 100, 200) if i in inlier_set else (120, 120, 120)
            cv2.putText(panel, f"{i:2d}({int(x):3d},{int(y):3d})",
                        (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.24, colour, 1)
        if len(kpts) > max_pts:
            cv2.putText(panel, f"+{len(kpts) - max_pts} more",
                        (3, panel_h - 3), cv2.FONT_HERSHEY_SIMPLEX,
                        0.24, (110, 110, 110), 1)
        return np.vstack([seed, panel])
