"""
orb_reporter.py
═══════════════
PDF report builder for the ORB locking stack.

Lifted and adapted from the original orb_bench generate_unified_pdf()
and build_report_text() functions. Decoupled:
  • No imports from orb_core or orb_main
  • Receives timings as plain list of dicts and log_records as parameter
  • build_orb_pdf() is the single public entry point

Called by orb_main.py (bench-video and bench-live modes only).
Never imported in run-live mode.
"""

import os
import statistics
from datetime import datetime
from io import StringIO

import cv2
import numpy as np

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Image,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ── Palette ───────────────────────────────────────────────────────────────────
C_DARK  = '#1a1a2e'
C_RED   = '#c0392b'
C_GREY  = '#555555'
C_LGREY = '#666666'
C_ROW1  = '#f5f5f5'
C_CODE  = '#f8f8f8'
C_GRID  = '#cccccc'


# ─────────────────────────────────────────────────────────────────────────────
# Text report builder
# ─────────────────────────────────────────────────────────────────────────────

def _build_report_text(cfg: dict,
                       timings: list,
                       total_wall: float,
                       total_frames: int,
                       processed_frames: int,
                       video_fps: float,
                       video_duration: float,
                       run_dt: datetime,
                       lock_count: int,
                       run_id: str) -> str:
    buf = StringIO()

    def p(*a, **kw):
        print(*a, **kw, file=buf)

    det   = cfg.get('detection', cfg)
    proc  = cfg.get('processing', {})
    paths = cfg.get('paths', {})
    meta  = cfg.get('run_meta', {})
    sep   = "=" * 70
    sep2  = "-" * 70

    def ms_stats(vals):
        if not vals:
            return "N/A"
        avg = statistics.mean(vals)
        sd  = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return (f"avg={avg:.2f}ms  min={min(vals):.2f}ms  "
                f"max={max(vals):.2f}ms  stdev={sd:.2f}ms")

    decode_vals  = [t.get('decode_ms',    0.0) for t in timings]
    gray_vals    = [t.get('gray_ms',      0.0) for t in timings]
    tmpl_vals    = [t['template_ms']           for t in timings]
    orb_vals     = [t['orb_ms']                for t in timings]
    total_vals   = [t['total_ms']              for t in timings]
    confirmed    = [t for t in timings if t['confirmed']]
    scores       = [t['template_score'] for t in timings if t['template_score'] > 0]
    matches_list = [t['orb_matches']    for t in timings if t['orb_matches']    > 0]

    full_frames  = [t for t in timings if t['search_mode'] == 'FULL']
    roi_frames   = [t for t in timings if 'ROI' in t['search_mode']]
    hint_frames  = [t for t in timings if t['search_mode'] == 'HINT']

    eff_fps    = processed_frames / total_wall if total_wall > 0 else 0
    throughput = total_frames     / total_wall if total_wall > 0 else 0
    n          = max(processed_frames, 1)

    p(f"\n{sep}")
    p(f"  ORB LOCK BENCHMARK REPORT  [PYRAMID + ROI-CONSTRAINED]")
    p(f"{sep}")
    p(f"\n  RUN INFO\n{sep2}")
    p(f"  Run ID        : {run_id}")
    p(f"  Experiment    : {meta.get('experiment_name', 'unnamed')}")
    p(f"  Notes         : {meta.get('notes', '')}")
    p(f"  Run datetime  : {run_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    p(f"\n  CONFIG\n{sep2}")
    p(f"  ref_path               : {paths.get('ref_path', '')}")
    p(f"  template_threshold     : {det.get('template_threshold')}")
    p(f"  orb_confirm_threshold  : {det.get('orb_confirm_threshold')}")
    p(f"  orb_ratio_test         : {det.get('orb_ratio_test')}")
    p(f"  orb_features           : {det.get('orb_features')}")
    p(f"  scales                 : {det.get('scales')}")
    p(f"  zoom_pad               : {det.get('zoom_pad')}")
    p(f"  roi_pad                : {det.get('roi_pad')}")
    p(f"  lost_expand            : {det.get('lost_expand')}")
    p(f"  canny_low / high       : {det.get('canny_low')} / {det.get('canny_high')}")
    p(f"  phase_min_resp         : {det.get('phase_min_resp')}")
    p(f"  pyramid_levels         : {det.get('pyramid_levels')}")
    p(f"  pyramid_coarse_thresh  : {det.get('pyramid_coarse_thresh')}")
    p(f"  pyramid_refine_pad     : {det.get('pyramid_refine_pad')}")
    p(f"  phase_refresh_frames   : {det.get('phase_refresh_frames')}")
    p(f"  frame_step             : {proc.get('frame_step', 1)}")
    p(f"\n  VIDEO\n{sep2}")
    p(f"  Duration      : {video_duration:.2f}s  |  FPS: {video_fps:.2f}")
    p(f"  Total frames  : {total_frames}  |  Processed: {processed_frames}")
    p(f"\n  THROUGHPUT\n{sep2}")
    p(f"  Wall time         : {total_wall:.2f}s")
    p(f"  Effective FPS     : {eff_fps:.2f} fps")
    p(f"  Equiv. full FPS   : {throughput:.2f} fps")
    if video_duration > 0:
        ratio   = total_wall / video_duration * 100
        verdict = 'FASTER' if total_wall < video_duration else 'SLOWER'
        p(f"  Time vs realtime  : {ratio:.1f}%  ({verdict} than realtime)")
    p(f"\n  SEARCH MODE BREAKDOWN\n{sep2}")
    p(f"  Full-frame (pyramid) : {len(full_frames):4d} / {n}  "
      f"({100*len(full_frames)/n:.1f}%)")
    p(f"  ROI (phase/edge)     : {len(roi_frames):4d} / {n}  "
      f"({100*len(roi_frames)/n:.1f}%)")
    p(f"  LoFTR hint           : {len(hint_frames):4d} / {n}  "
      f"({100*len(hint_frames)/n:.1f}%)")
    if roi_frames and full_frames:
        avg_full = statistics.mean([t['template_ms'] for t in full_frames])
        avg_roi  = statistics.mean([t['template_ms'] for t in roi_frames])
        p(f"  Avg template ms FULL : {avg_full:.2f}ms")
        p(f"  Avg template ms ROI  : {avg_roi:.2f}ms")
        if avg_roi > 0:
            p(f"  Speedup from ROI     : {avg_full/avg_roi:.1f}x")
    p(f"\n  PER-OPERATION TIMING  ({processed_frames} frames)\n{sep2}")
    p(f"  Frame decode   : {ms_stats(decode_vals)}")
    p(f"  Grayscale cvt  : {ms_stats(gray_vals)}")
    p(f"  Template match : {ms_stats(tmpl_vals)}")
    p(f"  ORB detect     : {ms_stats(orb_vals)}")
    p(f"  Total/frame    : {ms_stats(total_vals)}")
    p(f"\n  DETECTION RESULTS\n{sep2}")
    thresh = det.get('template_threshold', 0.25)
    p(f"  Template hits (>{thresh}) : {len(scores)} / {n}  "
      f"({100*len(scores)/n:.1f}%)")
    if scores:
        p(f"  Template score    : avg={statistics.mean(scores):.3f}  "
          f"max={max(scores):.3f}  min={min(scores):.3f}")
    p(f"  ORB confirmed     : {len(confirmed)} / {n}  "
      f"({100*len(confirmed)/n:.1f}%)")
    if matches_list:
        p(f"  ORB matches       : avg={statistics.mean(matches_list):.1f}  "
          f"max={max(matches_list)}  min={min(matches_list)}")
    p(f"  Screenshots saved : {lock_count}")
    p(f"\n  BOTTLENECK ANALYSIS\n{sep2}")
    if total_vals:
        avg_t = statistics.mean(total_vals)
        if avg_t > 0:
            ops = {
                "Frame decode  ": statistics.mean(decode_vals) if decode_vals else 0,
                "Grayscale cvt ": statistics.mean(gray_vals)   if gray_vals   else 0,
                "Template match": statistics.mean(tmpl_vals),
                "ORB detect    ": statistics.mean(orb_vals),
            }
            for name, val in sorted(ops.items(), key=lambda x: -x[1]):
                bar = "█" * int(40 * val / avg_t)
                p(f"  {name} : {val:6.2f}ms  {100*val/avg_t:5.1f}%  {bar}")
    p(f"\n  TOP 5 SLOWEST FRAMES\n{sep2}")
    for t in sorted(timings, key=lambda t: -t['total_ms'])[:5]:
        p(f"  Frame {t['frame_idx']:5d} : total={t['total_ms']:.2f}ms  "
          f"tmpl={t['template_ms']:.2f}ms  orb={t['orb_ms']:.2f}ms  "
          f"score={t['template_score']:.3f}  matches={t['orb_matches']}  "
          f"mode={t['search_mode']}  "
          f"{'LOCK' if t['confirmed'] else 'NO LOCK'}")
    p(f"\n  STATE TRANSITIONS\n{sep2}")
    prev_state  = None
    transitions = []
    for t in timings:
        if t['state'] != prev_state:
            transitions.append((t['frame_idx'], t['state']))
            prev_state = t['state']
    for fidx, state in transitions[:20]:
        p(f"  Frame {fidx:5d} -> {state}")
    if len(transitions) > 20:
        p(f"  ... ({len(transitions) - 20} more transitions)")
    p(f"\n  VERDICT\n{sep2}")
    if eff_fps >= video_fps:
        p(f"  Handles 1/{proc.get('frame_step', 1)} in real-time "
          f"({eff_fps:.1f} fps >= {video_fps:.1f} fps source)")
    else:
        needed = int(video_fps / eff_fps) + 1 if eff_fps > 0 else '?'
        p(f"  {eff_fps:.1f} fps below source {video_fps:.1f} fps. "
          f"Try frame_step ~{needed} for real-time.")
    p(f"\n{sep}\n")
    return buf.getvalue()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_tmp_jpg(src: str, max_w: int, max_h: int,
                  tmp_files: list) -> str | None:
    img = cv2.imread(src)
    if img is None:
        return None
    h, w  = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    tmp   = src + "_tmppdf.jpg"
    cv2.imwrite(
        tmp,
        cv2.resize(img, (int(w * scale), int(h * scale))),
        [cv2.IMWRITE_JPEG_QUALITY, 88]
    )
    tmp_files.append(tmp)
    return tmp


def _styles() -> dict:
    base = getSampleStyleSheet()
    return {
        'title': ParagraphStyle(
            'T', parent=base['Title'],
            fontSize=15, spaceAfter=4,
            textColor=colors.HexColor(C_DARK)
        ),
        'runid': ParagraphStyle(
            'R', parent=base['Normal'],
            fontSize=8, fontName='Courier',
            textColor=colors.HexColor(C_GREY)
        ),
        'sec': ParagraphStyle(
            'S', parent=base['Heading2'],
            fontSize=11, spaceBefore=10, spaceAfter=4,
            textColor=colors.HexColor(C_RED)
        ),
        'cap': ParagraphStyle(
            'C', parent=base['Normal'],
            fontSize=8, alignment=TA_CENTER,
            textColor=colors.HexColor(C_LGREY)
        ),
        'lbl': ParagraphStyle(
            'L', parent=base['Normal'],
            fontSize=7, leading=9, alignment=TA_CENTER,
            textColor=colors.HexColor('#333333')
        ),
        'mono': ParagraphStyle(
            'M', parent=base['Code'],
            fontSize=6.5, leading=9, fontName='Courier',
            textColor=colors.HexColor(C_DARK),
            backColor=colors.HexColor(C_CODE),
            leftIndent=4, rightIndent=4,
            spaceBefore=2, spaceAfter=2
        ),
        'normal': base['Normal'],
    }


def _cfg_table(cfg: dict, usable_w: float) -> Table:
    det  = cfg.get('detection', cfg)
    proc = cfg.get('processing', {})
    tdata = [
        ["Parameter",              "Value"],
        ["template_threshold",     str(det.get('template_threshold'))],
        ["orb_confirm_threshold",  str(det.get('orb_confirm_threshold'))],
        ["orb_ratio_test",         str(det.get('orb_ratio_test'))],
        ["orb_features",           str(det.get('orb_features'))],
        ["scales",                 str(det.get('scales'))],
        ["zoom_pad",               str(det.get('zoom_pad'))],
        ["roi_pad",                str(det.get('roi_pad'))],
        ["lost_expand",            str(det.get('lost_expand'))],
        ["canny_low / canny_high",
         f"{det.get('canny_low')} / {det.get('canny_high')}"],
        ["phase_min_resp",         str(det.get('phase_min_resp'))],
        ["pyramid_levels",         str(det.get('pyramid_levels'))],
        ["pyramid_coarse_thresh",  str(det.get('pyramid_coarse_thresh'))],
        ["pyramid_refine_pad",     str(det.get('pyramid_refine_pad'))],
        ["phase_refresh_frames",   str(det.get('phase_refresh_frames'))],
        ["frame_step",             str(proc.get('frame_step', 1))],
    ]
    t = Table(tdata, colWidths=[6 * cm, usable_w - 6 * cm])
    t.setStyle(TableStyle([
        ('BACKGROUND',     (0, 0), (-1, 0),  colors.HexColor(C_DARK)),
        ('TEXTCOLOR',      (0, 0), (-1, 0),  colors.white),
        ('FONTNAME',       (0, 0), (-1, 0),  'Helvetica-Bold'),
        ('FONTSIZE',       (0, 0), (-1, -1), 8),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1),
         [colors.HexColor(C_ROW1), colors.white]),
        ('GRID',           (0, 0), (-1, -1), 0.4, colors.HexColor(C_GRID)),
        ('LEFTPADDING',    (0, 0), (-1, -1), 6),
        ('RIGHTPADDING',   (0, 0), (-1, -1), 6),
        ('TOPPADDING',     (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING',  (0, 0), (-1, -1), 3),
    ]))
    return t


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def build_orb_pdf(
    run_id:           str,
    run_dt:           datetime,
    cfg:              dict,
    ref_path:         str,
    lock_paths:       list,
    timings:          list,
    total_wall:       float,
    total_frames:     int,
    processed_frames: int,
    video_fps:        float,
    video_duration:   float,
    out_path:         str,
    log_records:      list | None = None,
):
    """
    Build the full ORB benchmark PDF report.

    Parameters
    ----------
    run_id            : short run ID string
    run_dt            : datetime of run start
    cfg               : full config dict
    ref_path          : path to reference / seed image
    lock_paths        : list of confirmed lock screenshot paths
    timings           : list of timing dicts from orb_main
    total_wall        : total wall-clock time in seconds
    total_frames      : total frames in video / session
    processed_frames  : frames actually processed
    video_fps         : source FPS
    video_duration    : source duration in seconds
    out_path          : destination .pdf path
    log_records       : list of log strings from orb_main.LOG_RECORDS
    """
    if log_records is None:
        log_records = []

    meta     = cfg.get('run_meta', {})
    exp_name = meta.get('experiment_name', 'unnamed')
    S        = _styles()
    tmp_files= []

    MARGIN   = 1.8 * cm
    PAGE_W   = A4[0]
    usable_w = PAGE_W - 2 * MARGIN

    doc = SimpleDocTemplate(
        out_path, pagesize=A4,
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=MARGIN,  bottomMargin=MARGIN,
    )
    story = []

    def HR():
        story.append(HRFlowable(
            width="100%", thickness=1,
            color=colors.HexColor(C_RED), spaceAfter=8
        ))

    # ── Page 1: header + config + seed ────────────────────────────────────────
    story.append(Paragraph(
        "ORB LOCK BENCHMARK  [PYRAMID + ROI-CONSTRAINED]", S['title']
    ))
    story.append(Paragraph(f"Run ID: {run_id}", S['runid']))
    story.append(Paragraph(
        f"Experiment: {exp_name}   |   "
        f"{run_dt.strftime('%Y-%m-%d %H:%M:%S')}",
        S['runid']
    ))
    HR()

    story.append(Paragraph("Run Configuration", S['sec']))
    story.append(_cfg_table(cfg, usable_w))
    story.append(Spacer(1, 12))

    story.append(Paragraph("Reference (Seed) Image", S['sec']))
    story.append(Paragraph(
        "The target template the detector searches for in every frame.",
        S['cap']
    ))
    story.append(Spacer(1, 6))

    seed_tmp = _make_tmp_jpg(ref_path, 900, 600, tmp_files)
    if seed_tmp:
        si        = cv2.imread(seed_tmp)
        sh, sw    = si.shape[:2]
        w_pt      = usable_w * 0.6
        ri        = Image(seed_tmp, width=w_pt, height=w_pt * sh / sw)
        ri.hAlign = 'CENTER'
        story.append(ri)
        story.append(Spacer(1, 4))
        story.append(Paragraph(f"Path: {ref_path}", S['cap']))

    # ── Page 2: text performance report ───────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("Performance Analysis Report", S['title']))
    story.append(Paragraph(f"Run ID: {run_id}", S['runid']))
    HR()

    report_text = _build_report_text(
        cfg, timings, total_wall, total_frames, processed_frames,
        video_fps, video_duration, run_dt, len(lock_paths), run_id
    )
    story.append(Preformatted(report_text, S['mono']))

    # ── Page 3+: lock screenshot collage ──────────────────────────────────────
    story.append(PageBreak())
    n = len(lock_paths)
    story.append(Paragraph(
        f"Confirmed Lock Screenshots — Collage ({n} frames)", S['title']
    ))
    story.append(Paragraph(f"Run ID: {run_id}", S['runid']))
    HR()

    if n == 0:
        story.append(Spacer(1, 20))
        story.append(Paragraph(
            "No confirmed locks detected in this run.", S['normal']
        ))
    else:
        COLS   = 3
        CELL_W = (usable_w - (COLS - 1) * 3) / COLS
        CELL_H = CELL_W * 0.5625

        t_lookup  = {t['frame_idx']: t for t in timings if t['confirmed']}
        grid_rows = []
        imgs_row  = []
        lbls_row  = []

        for i, lp in enumerate(sorted(lock_paths)):
            fidx, score, matches = 0, 0.0, 0
            try:
                fidx = int(
                    os.path.basename(lp).split('frame')[1].split('_')[0]
                )
                t = t_lookup.get(fidx)
                if t:
                    score   = t['template_score']
                    matches = t['orb_matches']
            except Exception:
                pass

            tmp = _make_tmp_jpg(
                lp, int(CELL_W * 3.8), int(CELL_H * 3.8), tmp_files
            )
            if tmp is None:
                continue

            imgs_row.append(Image(tmp, width=CELL_W, height=CELL_H))
            lbls_row.append(Paragraph(
                f"Frame {fidx}<br/>Score:{score:.3f}  M:{matches}",
                S['lbl']
            ))

            if len(imgs_row) == COLS or i == n - 1:
                while len(imgs_row) < COLS:
                    imgs_row.append(Paragraph("", S['normal']))
                    lbls_row.append(Paragraph("", S['normal']))
                grid_rows.append(imgs_row)
                grid_rows.append(lbls_row)
                imgs_row = []
                lbls_row = []

        if grid_rows:
            gt = Table(
                grid_rows,
                colWidths=[CELL_W] * COLS,
                hAlign='CENTER'
            )
            gt.setStyle(TableStyle([
                ('ALIGN',         (0, 0), (-1, -1), 'CENTER'),
                ('VALIGN',        (0, 0), (-1, -1), 'MIDDLE'),
                ('TOPPADDING',    (0, 0), (-1, -1), 4),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
                ('LEFTPADDING',   (0, 0), (-1, -1), 3),
                ('RIGHTPADDING',  (0, 0), (-1, -1), 3),
                ('ROWBACKGROUNDS',(0, 0), (-1, -1),
                 [colors.HexColor('#f9f9f9'), colors.white]),
                ('BOX',           (0, 0), (-1, -1),
                 0.3, colors.HexColor('#dddddd')),
            ]))
            story.append(gt)

    # ── Full run log ───────────────────────────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("Full Run Log", S['sec']))
    for line in log_records:
        story.append(Paragraph(
            line.replace('<', '&lt;').replace('>', '&gt;'),
            S['mono']
        ))

    doc.build(story)

    for tmp in tmp_files:
        try:
            os.remove(tmp)
        except Exception:
            pass

    print(f"  [PDF] ORB report → {out_path}")
    return out_path
