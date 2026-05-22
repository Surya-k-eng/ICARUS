"""
reporter.py
═══════════
PDF report builder — v5 light theme.

Lifted verbatim from benchmarker_loftr_v5.py and decoupled:
  • No imports from loftr_core or main
  • Receives log_records as a parameter instead of reading a global
  • build_pdf() signature unchanged except for the added log_records arg

Called by main.py (bench-video and bench-live modes only).
Never imported in run-live mode.
"""

import os
import platform
import sys
import tempfile
from datetime import datetime

import cv2
import numpy as np

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

try:
    import torch
    _TORCH_VERSION = torch.__version__
    _CUDA_AVAILABLE = str(torch.cuda.is_available())
except Exception:
    _TORCH_VERSION  = "unavailable"
    _CUDA_AVAILABLE = "unavailable"

# ── Colour palette ─────────────────────────────────────────────────────────────
PAGE_BG     = colors.HexColor('#FAFAFA')
HDR_BLUE    = colors.HexColor('#1A5276')
ACCENT_AMB  = colors.HexColor('#E67E22')
TBL_ALT     = colors.HexColor('#F0F0F0')
TBL_WHT     = colors.white
TBL_HDR_TXT = colors.white
TBL_TXT     = colors.HexColor('#1A252F')
TBL_TXT_L   = colors.HexColor('#2C3E50')
SCORE_GRN   = colors.HexColor('#1E8449')
SCORE_ORG   = colors.HexColor('#CA6F1E')
SCORE_RED   = colors.HexColor('#C0392B')
GREY_TXT    = colors.HexColor('#707B7C')
BORDER_CLR  = colors.HexColor('#BFC9CA')
LOG_BG      = colors.HexColor('#F2F3F4')
LOG_TXT     = colors.HexColor('#2C3E50')
HR_CLR      = colors.HexColor('#D5D8DC')
CYAN_MARK   = colors.HexColor('#1A6E9E')


def _score_colour(score: float):
    if score >= 75:
        return SCORE_GRN
    if score >= 45:
        return SCORE_ORG
    return SCORE_RED


def _styles() -> dict:
    S = {}

    def s(name, **kw):
        S[name] = ParagraphStyle(name, **kw)

    s('Title',      fontSize=22, textColor=HDR_BLUE,    alignment=TA_CENTER,
                    fontName='Helvetica-Bold', spaceAfter=4)
    s('Subtitle',   fontSize=11, textColor=ACCENT_AMB,  alignment=TA_CENTER,
                    fontName='Helvetica', spaceAfter=2)
    s('Meta',       fontSize=8,  textColor=GREY_TXT,    alignment=TA_CENTER,
                    fontName='Helvetica', spaceAfter=12)
    s('H1',         fontSize=13, textColor=HDR_BLUE,    fontName='Helvetica-Bold',
                    spaceBefore=14, spaceAfter=4)
    s('H2',         fontSize=10, textColor=HDR_BLUE,    fontName='Helvetica-Bold',
                    spaceBefore=8,  spaceAfter=3)
    s('Body',       fontSize=8,  textColor=TBL_TXT,     fontName='Helvetica',
                    spaceAfter=3,   leading=12)
    s('BodyGrey',   fontSize=7,  textColor=GREY_TXT,    fontName='Helvetica',
                    spaceAfter=2,   leading=10)
    s('Code',       fontSize=7,  textColor=HDR_BLUE,    fontName='Courier',
                    spaceAfter=2,   leading=10, backColor=LOG_BG,
                    borderPadding=(4, 6, 4, 6))
    s('Log',        fontSize=6,  textColor=LOG_TXT,     fontName='Courier',
                    spaceAfter=1,   leading=8,  backColor=LOG_BG)
    s('TableHdr',   fontSize=8,  textColor=TBL_HDR_TXT, fontName='Helvetica-Bold',
                    alignment=TA_CENTER)
    s('TableCell',  fontSize=8,  textColor=TBL_TXT,     fontName='Helvetica',
                    alignment=TA_CENTER)
    s('TableCellL', fontSize=8,  textColor=TBL_TXT_L,   fontName='Helvetica',
                    alignment=TA_LEFT)
    s('Footer',     fontSize=7,  textColor=GREY_TXT,    fontName='Helvetica',
                    alignment=TA_RIGHT)
    return S


def _cv_to_rl_image(bgr_img: np.ndarray, max_w_cm: float, max_h_cm: float):
    tmp    = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False)
    cv2.imwrite(tmp.name, bgr_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    tmp.close()
    h, w   = bgr_img.shape[:2]
    aspect = w / h
    max_w  = max_w_cm * cm
    max_h  = max_h_cm * cm
    if max_w / aspect <= max_h:
        img = RLImage(tmp.name, width=max_w, height=max_w / aspect)
    else:
        img = RLImage(tmp.name, width=max_h * aspect, height=max_h)
    return img, tmp.name


def _timing_bar(fraction: float, bar_width: int = 20) -> str:
    filled = int(round(fraction * bar_width))
    return '█' * filled + '░' * (bar_width - filled)


def _tbl_style_base(hdr_col=HDR_BLUE):
    return [
        ('BACKGROUND',     (0, 0), (-1, 0),  hdr_col),
        ('TEXTCOLOR',      (0, 0), (-1, 0),  TBL_HDR_TXT),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [TBL_WHT, TBL_ALT]),
        ('GRID',           (0, 0), (-1, -1), 0.4, BORDER_CLR),
        ('TOPPADDING',     (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING',  (0, 0), (-1, -1), 4),
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def build_pdf(
    run_id:        str,
    cfg:           dict,
    results:       list,
    bench,                   # Benchmarker instance (for draw helpers + scene)
    out_path:      str,
    annotated_dir: str,
    t_run_total:   float,
    config_path:   str = '',
    log_records:   list | None = None,
):
    """
    Build the complete PDF report (v5 light theme).

    Parameters
    ----------
    run_id        : short run identifier string
    cfg           : config dict
    results       : list of result dicts from Benchmarker
    bench         : Benchmarker instance (used for draw_* helpers)
    out_path      : destination .pdf path
    annotated_dir : directory containing annotated scene .jpg files
    t_run_total   : total wall-clock run time in seconds
    config_path   : path to config file (embedded in report)
    log_records   : list of log line strings (from main.py LOG_RECORDS)
    """
    if log_records is None:
        log_records = []

    S        = _styles()
    doc      = SimpleDocTemplate(
        out_path,
        pagesize     = A4,
        leftMargin   = 1.5 * cm,
        rightMargin  = 1.5 * cm,
        topMargin    = 1.5 * cm,
        bottomMargin = 1.5 * cm,
        title        = cfg.get('report_title', 'Benchmark Report'),
    )
    W        = A4[0] - 3 * cm
    story    = []
    tmpfiles = []

    def HR():
        story.append(Spacer(1, 3))
        story.append(HRFlowable(width='100%', thickness=0.5, color=HR_CLR))
        story.append(Spacer(1, 3))

    # ── Cover ──────────────────────────────────────────────────────────────────
    story.append(Spacer(1, 1.5 * cm))
    story.append(Paragraph(cfg.get('report_title', 'Benchmark Report'), S['Title']))
    story.append(Paragraph(cfg.get('author', ''), S['Subtitle']))
    story.append(Paragraph(cfg.get('institution', ''), S['Meta']))
    ts = datetime.now().strftime('%Y-%m-%d  %H:%M:%S')
    story.append(Paragraph(
        f"Run ID: <b>{run_id}</b>   |   Generated: {ts}   |   v5",
        S['Meta']
    ))
    HR()

    # ── System info ────────────────────────────────────────────────────────────
    story.append(Paragraph("System Information", S['H1']))
    sys_rows = [
        [Paragraph("Field",          S['TableHdr']), Paragraph("Value", S['TableHdr'])],
        [Paragraph("Platform",       S['TableCellL']), Paragraph(platform.platform(),       S['TableCellL'])],
        [Paragraph("Python",         S['TableCellL']), Paragraph(sys.version.split()[0],    S['TableCellL'])],
        [Paragraph("OpenCV",         S['TableCellL']), Paragraph(cv2.__version__,           S['TableCellL'])],
        [Paragraph("PyTorch",        S['TableCellL']), Paragraph(_TORCH_VERSION,            S['TableCellL'])],
        [Paragraph("CUDA",           S['TableCellL']), Paragraph(_CUDA_AVAILABLE,           S['TableCellL'])],
        [Paragraph("CPU cores",      S['TableCellL']), Paragraph(str(os.cpu_count()),       S['TableCellL'])],
        [Paragraph("Run ID",         S['TableCellL']), Paragraph(run_id,                   S['TableCellL'])],
        [Paragraph("RANSAC method",  S['TableCellL']), Paragraph(cfg.get('ransac_method', 'magsac++'), S['TableCellL'])],
        [Paragraph("LoFTR model",    S['TableCellL']), Paragraph(cfg.get('loftr_pretrained', 'outdoor'), S['TableCellL'])],
        [Paragraph("Rotations",      S['TableCellL']), Paragraph(str(cfg.get('rotation_angles', [0])), S['TableCellL'])],
        [Paragraph("Total time",     S['TableCellL']), Paragraph(f"{t_run_total:.1f} s",   S['TableCellL'])],
    ]
    t_si = Table(sys_rows, colWidths=[4.5 * cm, W - 4.5 * cm])
    t_si.setStyle(TableStyle(_tbl_style_base()))
    story.append(t_si)
    HR()

    # ── Configuration dump ─────────────────────────────────────────────────────
    story.append(Paragraph("Configuration", S['H1']))
    cfg_rows = [[Paragraph("Parameter", S['TableHdr']), Paragraph("Value", S['TableHdr'])]]
    for k, v in cfg.items():
        if k == 'notes' or str(k).startswith('_'):
            continue
        cfg_rows.append([Paragraph(str(k), S['TableCellL']), Paragraph(str(v), S['TableCellL'])])
    tc = Table(cfg_rows, colWidths=[6.5 * cm, W - 6.5 * cm])
    tc.setStyle(TableStyle(_tbl_style_base()))
    story.append(tc)
    if cfg.get('notes'):
        story.append(Spacer(1, 4))
        story.append(Paragraph(f"<i>Notes: {cfg['notes']}</i>", S['BodyGrey']))

    # ── Raw YAML ───────────────────────────────────────────────────────────────
    story.append(Spacer(1, 6))
    story.append(Paragraph("Full Config File (raw YAML)", S['H2']))
    story.append(Paragraph(
        f"Source: <font face='Courier'>{config_path or 'unknown'}</font>",
        S['BodyGrey']
    ))
    story.append(Spacer(1, 3))
    raw_yaml_text = ''
    if config_path:
        try:
            with open(config_path, 'r') as _f:
                raw_yaml_text = _f.read()
        except Exception as e:
            raw_yaml_text = f"(could not read config file: {e})"
    if not raw_yaml_text:
        import yaml as _yaml
        raw_yaml_text = _yaml.dump(cfg, default_flow_style=False, sort_keys=False)
    for line in raw_yaml_text.splitlines():
        if line.strip().startswith('_'):
            continue
        safe = (line.replace('&', '&amp;')
                    .replace('<', '&lt;')
                    .replace('>', '&gt;'))
        story.append(Paragraph(
            f"<font face='Courier' size='7'>{safe if safe.strip() else '&nbsp;'}</font>",
            S['BodyGrey']
        ))
    HR()

    # ── Aggregate stats ────────────────────────────────────────────────────────
    story.append(Paragraph("Aggregate Statistics", S['H1']))
    detected = [r for r in results if r['detected']]
    scores   = [r['score']      for r in detected]
    t_totals = [r['t_total_ms'] for r in results]
    n_total  = len(results)
    n_det    = len(detected)
    det_rate = n_det / n_total * 100 if n_total else 0

    agg_rows = [
        [Paragraph("Metric", S['TableHdr']),                 Paragraph("Value", S['TableHdr'])],
        [Paragraph("Total seeds",            S['TableCellL']), Paragraph(str(n_total),                                       S['TableCell'])],
        [Paragraph("Detected",               S['TableCellL']), Paragraph(f"{n_det} ({det_rate:.1f}%)",                       S['TableCell'])],
        [Paragraph("Avg score (detected)",   S['TableCellL']), Paragraph(f"{np.mean(scores):.2f}/100" if scores else "N/A",  S['TableCell'])],
        [Paragraph("Best score",             S['TableCellL']), Paragraph(f"{np.max(scores):.2f}/100"  if scores else "N/A",  S['TableCell'])],
        [Paragraph("Worst score (detected)", S['TableCellL']), Paragraph(f"{np.min(scores):.2f}/100"  if scores else "N/A",  S['TableCell'])],
        [Paragraph("Avg total time / seed",  S['TableCellL']), Paragraph(f"{np.mean(t_totals):.1f} ms",                     S['TableCell'])],
        [Paragraph("Min total time",         S['TableCellL']), Paragraph(f"{np.min(t_totals):.1f} ms",                      S['TableCell'])],
        [Paragraph("Max total time",         S['TableCellL']), Paragraph(f"{np.max(t_totals):.1f} ms",                      S['TableCell'])],
    ]
    ta = Table(agg_rows, colWidths=[7 * cm, W - 7 * cm])
    ta.setStyle(TableStyle(_tbl_style_base()))
    story.append(ta)
    HR()

    # ── Per-seed results table ─────────────────────────────────────────────────
    story.append(Paragraph("Per-Seed Results", S['H1']))
    story.append(Paragraph(
        "Rot° = best rotation.  Ratio = inliers / deduped matches.  "
        "Overlap = hull area / scene area.  [D] = degenerate geometry flag.",
        S['BodyGrey']
    ))
    hdr = ['Seed', 'Rot°', 'Det', 'Raw', 'Inl', 'Ratio',
           'Score', 'Match%', 'Conf%', 'Spread%', 'Overlap%', '[D]',
           'LoFTR ms', 'FMat ms', 'Total ms']
    tbl_rows = [[Paragraph(h, S['TableHdr']) for h in hdr]]

    for r in results:
        n_raw     = r['n_raw_matches']
        n_in      = r['n_inliers']
        ratio_str = f"{n_in / n_raw * 100:.0f}%" if n_raw > 0 else "—"
        row = [
            Paragraph(r['seed_name'],                              S['TableCellL']),
            Paragraph(f"{r['rotation_angle']}°",                   S['TableCell']),
            Paragraph("Y" if r['detected'] else "N",               S['TableCell']),
            Paragraph(str(n_raw),                                  S['TableCell']),
            Paragraph(str(n_in),                                   S['TableCell']),
            Paragraph(ratio_str,                                   S['TableCell']),
            Paragraph(f"{r['score']:.1f}",                         S['TableCell']),
            Paragraph(f"{r['match_ratio']}%",                      S['TableCell']),
            Paragraph(f"{r['conf_score']}%",                       S['TableCell']),
            Paragraph(f"{r['spread_score']}%",                     S['TableCell']),
            Paragraph(f"{r.get('overlap_score', 0):.1f}%",         S['TableCell']),
            Paragraph("Y" if r.get('degenerate') else "N",         S['TableCell']),
            Paragraph(f"{r['t_loftr_ms']}",                        S['TableCell']),
            Paragraph(f"{r['t_fmatrix_ms']}",                      S['TableCell']),
            Paragraph(f"{r['t_total_ms']}",                        S['TableCell']),
        ]
        tbl_rows.append(row)

    col_w = [2.0*cm, 0.75*cm, 0.6*cm, 0.7*cm, 0.65*cm, 0.85*cm,
             1.0*cm, 1.0*cm,  1.0*cm, 1.1*cm, 1.1*cm,  0.5*cm,
             1.3*cm, 1.2*cm,  1.2*cm]
    tp = Table(tbl_rows, colWidths=col_w, repeatRows=1)
    ts_style = _tbl_style_base()
    for i, r in enumerate(results, start=1):
        ts_style.append(('TEXTCOLOR', (6, i), (6, i), _score_colour(r['score'])))
        ts_style.append(('FONTNAME',  (6, i), (6, i), 'Helvetica-Bold'))
        det_col = SCORE_GRN if r['detected'] else SCORE_RED
        ts_style.append(('TEXTCOLOR', (2, i), (2, i), det_col))
        if r['rotation_angle'] != 0 and r['detected']:
            ts_style.append(('TEXTCOLOR', (1, i), (1, i), CYAN_MARK))
        if r.get('degenerate'):
            ts_style.append(('TEXTCOLOR', (11, i), (11, i), SCORE_RED))
    tp.setStyle(TableStyle(ts_style))
    story.append(tp)
    story.append(PageBreak())

    # ── Per-seed timing breakdown ──────────────────────────────────────────────
    story.append(Paragraph("Per-Seed Timing Breakdown", S['H1']))
    story.append(Paragraph(
        "Wall-clock time (ms) per pipeline stage.",
        S['BodyGrey']
    ))
    t_hdr = ['Seed', 'LoFTR ms', 'Dedup ms', 'F-RANSAC ms',
             'Heatmap ms', 'ORB ms', 'Total ms']
    t_timing_rows = [[Paragraph(h, S['TableHdr']) for h in t_hdr]]
    for r in results:
        t_timing_rows.append([
            Paragraph(r['seed_name'],               S['TableCellL']),
            Paragraph(f"{r.get('t_loftr_ms',   0)}", S['TableCell']),
            Paragraph(f"{r.get('t_dedup_ms',   0)}", S['TableCell']),
            Paragraph(f"{r.get('t_fmatrix_ms', 0)}", S['TableCell']),
            Paragraph(f"{r.get('t_heatmap_ms', 0)}", S['TableCell']),
            Paragraph(f"{r.get('t_orb_ms',     0)}", S['TableCell']),
            Paragraph(f"{r.get('t_total_ms',   0)}", S['TableCell']),
        ])
    t_tw = [2.5*cm, 1.8*cm, 1.8*cm, 2.0*cm, 2.0*cm, 1.6*cm, 1.8*cm]
    t_timing = Table(t_timing_rows, colWidths=t_tw, repeatRows=1)
    t_timing.setStyle(TableStyle(_tbl_style_base()))
    story.append(t_timing)
    story.append(Spacer(1, 8))

    # ── Computation cost summary ───────────────────────────────────────────────
    story.append(Paragraph("Computation Cost Summary", S['H2']))
    story.append(Paragraph(
        "Total CPU time per component (sum across all seeds).",
        S['BodyGrey']
    ))
    comp_loftr   = sum(r.get('t_loftr_ms',   0.0) for r in results)
    comp_dedup   = sum(r.get('t_dedup_ms',   0.0) for r in results)
    comp_fmat    = sum(r.get('t_fmatrix_ms', 0.0) for r in results)
    comp_heatmap = sum(r.get('t_heatmap_ms', 0.0) for r in results)
    comp_orb     = sum(r.get('t_orb_ms',     0.0) for r in results)
    comp_total   = max(comp_loftr + comp_dedup + comp_fmat +
                       comp_heatmap + comp_orb, 1.0)
    components = [
        ("LoFTR forward pass",  comp_loftr),
        ("NMS dedup",           comp_dedup),
        ("F-RANSAC (MAGSAC++)", comp_fmat),
        ("Heatmap export",      comp_heatmap),
        ("ORB pre-alignment",   comp_orb),
    ]
    cost_hdr  = ['Component', 'Total ms', 'Share %', 'Bar (relative)']
    cost_rows = [[Paragraph(h, S['TableHdr']) for h in cost_hdr]]
    for name, ms in components:
        pct  = ms / comp_total * 100
        bar  = _timing_bar(ms / comp_total, bar_width=18)
        cost_rows.append([
            Paragraph(name,          S['TableCellL']),
            Paragraph(f"{ms:.1f}",   S['TableCell']),
            Paragraph(f"{pct:.1f}%", S['TableCell']),
            Paragraph(bar,           S['TableCell']),
        ])
    n_comp = len(components) + 1
    cost_rows.append([
        Paragraph("<b>TOTAL</b>",              S['TableCellL']),
        Paragraph(f"<b>{comp_total:.1f}</b>",  S['TableCell']),
        Paragraph("<b>100%</b>",               S['TableCell']),
        Paragraph("",                          S['TableCell']),
    ])
    cost_tbl   = Table(cost_rows, colWidths=[4.5*cm, 2.0*cm, 1.8*cm, W - 8.3*cm])
    cost_style = _tbl_style_base()
    cost_style.append(('BACKGROUND', (0, n_comp), (-1, n_comp), ACCENT_AMB))
    cost_style.append(('TEXTCOLOR',  (0, n_comp), (-1, n_comp), TBL_HDR_TXT))
    cost_tbl.setStyle(TableStyle(cost_style))
    story.append(cost_tbl)
    story.append(PageBreak())

    # ── Visual collage ─────────────────────────────────────────────────────────
    story.append(Paragraph("Visual Results", S['H1']))
    story.append(Paragraph(
        "Each row: <b>① Clean seed</b>  ·  "
        "<b>② Marked seed</b> (LoFTR matches + coord table)  ·  "
        "<b>③ Annotated scene</b> (inlier dots + hull + bbox).",
        S['Body']
    ))
    story.append(Spacer(1, 6))

    PAGE_W_CM  = 16.5
    SEED_W_CM  = 3.5
    SCENE_W_CM = PAGE_W_CM - 2 * SEED_W_CM - 0.3

    for r in results:
        img_clean  = bench.draw_seed_normal(r)
        img_marked = bench.draw_seed_with_points_marked(r)
        img_points = bench.draw_seed_with_points_text(r)

        scene_ann_path = os.path.join(annotated_dir, f"{r['seed_name']}.jpg")
        img_scene = cv2.imread(scene_ann_path)
        if img_scene is None:
            img_scene = bench.scene_bgr

        rl_clean,  t1 = _cv_to_rl_image(img_clean,  SEED_W_CM,  3.5)
        rl_marked, t2 = _cv_to_rl_image(img_marked, SEED_W_CM,  3.5)
        rl_points, t3 = _cv_to_rl_image(img_points, SEED_W_CM,  5.0)
        rl_scene,  t4 = _cv_to_rl_image(img_scene,  SCENE_W_CM, 6.0)
        tmpfiles.extend([t1, t2, t3, t4])

        rot_str   = f"  (best rot: {r['rotation_angle']}°)" if r['rotation_angle'] != 0 else ""
        degen_str = "  [DEGENERATE]" if r.get('degenerate') else ""
        story.append(Paragraph(
            f"<b>{r['seed_name']}</b>{rot_str}{degen_str} — "
            f"Score: <b>{r['score']:.1f}/100</b> | "
            f"{r['n_inliers']} inliers / {r['n_raw_matches']} deduped | "
            f"ratio: {r['inlier_ratio']:.0f}% | "
            f"overlap: {r.get('overlap_score', 0):.1f}%",
            S['H2']
        ))

        label_row = Table(
            [[Paragraph("① Clean", S['BodyGrey']),
              Paragraph("② Marked", S['BodyGrey']),
              Paragraph("③ Scene",  S['BodyGrey'])]],
            colWidths=[SEED_W_CM * cm, SEED_W_CM * cm, SCENE_W_CM * cm]
        )
        label_row.setStyle(TableStyle([
            ('ALIGN',  (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'BOTTOM'),
        ]))

        marked_col = Table(
            [[rl_marked], [rl_points]],
            colWidths=[SEED_W_CM * cm]
        )
        marked_col.setStyle(TableStyle([
            ('ALIGN',         (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN',        (0, 0), (-1, -1), 'TOP'),
            ('TOPPADDING',    (0, 0), (-1, -1), 2),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
        ]))

        img_row = Table(
            [[rl_clean, marked_col, rl_scene]],
            colWidths=[SEED_W_CM * cm, SEED_W_CM * cm, SCENE_W_CM * cm]
        )
        img_row.setStyle(TableStyle([
            ('VALIGN',        (0, 0), (-1, -1), 'TOP'),
            ('ALIGN',         (0, 0), (-1, -1), 'CENTER'),
            ('TOPPADDING',    (0, 0), (-1, -1), 3),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ]))

        story.append(label_row)
        story.append(img_row)
        story.append(Spacer(1, 4))
        HR()

    story.append(PageBreak())

    # ── Full run log ───────────────────────────────────────────────────────────
    story.append(Paragraph("Full Run Log", S['H1']))
    for line in log_records:
        story.append(Paragraph(
            line.replace('<', '&lt;').replace('>', '&gt;'),
            S['Log']
        ))

    # ── Page background + footer ───────────────────────────────────────────────
    def _on_page(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(PAGE_BG)
        canvas.rect(0, 0, A4[0], A4[1], fill=1, stroke=0)
        canvas.setFont('Helvetica', 7)
        canvas.setFillColor(GREY_TXT)
        canvas.drawRightString(
            A4[0] - 1.5 * cm, 0.8 * cm,
            f"Run {run_id}  |  LoFTR drone stack  |  Page {doc.page}"
        )
        canvas.restoreState()

    doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)

    for f in tmpfiles:
        try:
            os.unlink(f)
        except Exception:
            pass
