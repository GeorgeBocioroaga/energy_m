"""Generate the 12-slide 16:9 executive deck from ``reports/metrics_summary.json`` and the 300 DPI figures.

Strict grid (inches): header band 0.00-1.05 (category tag + action title), content zone 1.20-7.05,
footer band 7.12-7.42. ``assert_no_shape_overlaps`` verifies every pair of shapes on every slide
(containers named ``BG_*`` may hold children) and ``assert_text_fits`` estimates text overflow.
"""
from __future__ import annotations

import json
import sys

import pandas as pd
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import AUTHOR, DELIVERABLES_DIR, FIGURES_DIR, GEMINI_CACHE_PATH, METRICS_PATH  # noqa: E402
from src.plotting import FIG_FILES  # noqa: E402
from src.preprocessing import STRICT_CUTOFF_ONLY_COLS  # noqa: E402

OUT = DELIVERABLES_DIR / "Executive_Presentation_Energy_AI_Trading.pptx"
SW, SH = 13.333, 7.5
NAVY, BLUE, EMERALD, AMBER, CORAL, VIOLET = "0F172A", "2563EB", "059669", "D97706", "DC2626", "7C3AED"
SLATE, SLATE_BG, GRID, WHITE, ICE = "64748B", "F8FAFC", "E2E8F0", "FFFFFF", "CBD5E1"
FONT = "Calibri"
FIT_REGISTRY: list[dict] = []
SHORT_TITLE = "Day-Ahead DE-LU Power Forecasting & AI-Guided Procurement"


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


def eur(x: float) -> str:
    return f"€{x / 1e6:,.2f}m" if abs(x) >= 1e6 else f"€{x / 1e3:,.0f}k"


# ============================================================================ primitives
def text(slide, name, x, y, w, h, paras, size=14, color=NAVY, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, bullets=False, space_after=4):
    """paras: list of str or list of (text, {bold,color,size}) run tuples."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(0.04))
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        runs = para if isinstance(para, list) else [(para, {})]
        for j, (t, o) in enumerate(runs):
            r = p.add_run()
            r.text = (("• " if bullets and j == 0 else "") + t).replace(" €", "\u00a0€").replace(" MW", "\u00a0MW")
            f = r.font
            f.name, f.size, f.bold = FONT, Pt(o.get("size", size)), o.get("bold", bold)
            f.color.rgb = rgb(o.get("color", color))
    FIT_REGISTRY.append({"slide_id": slide.slide_id, "name": name, "size": size, "w": w, "h": h, "paras": [("".join(t for t, _ in (p if isinstance(p, list) else [(p, {})])), (p[0][1].get("size", size) if isinstance(p, list) else size)) for p in paras]})
    return tb


def rect(slide, name, x, y, w, h, fill=SLATE_BG, line=None, rounded=True):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.name = name
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(fill)
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(0.75)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    if rounded:
        shp.adjustments[0] = 0.06
    return shp


def arrow(slide, name, x, y, w, h, fill=ICE):
    shp = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.name = name
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(fill)
    shp.line.fill.background()
    return shp


def picture(slide, name, fig: int, x, y, w, h):
    """Fit a figure inside the (w, h) box preserving aspect ratio; centred horizontally."""
    path = FIGURES_DIR / FIG_FILES[fig]
    with Image.open(path) as im:
        ar = im.height / im.width
    pw, ph = (w, w * ar) if w * ar <= h else (h / ar, h)
    pic = slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    pic.name = name
    return pic


def header(slide, tag, title, dark=False):
    text(slide, "HDR_tag", 0.55, 0.12, 12.2, 0.26, [tag.upper()], size=10, color=(ICE if dark else BLUE), bold=True)
    text(slide, "HDR_title", 0.55, 0.40, 12.2, 0.64, [title], size=18, color=(WHITE if dark else NAVY), bold=True)


def footer(slide, n, dark=False):
    text(slide, "FTR_text", 0.55, 7.12, 10.5, 0.3, [f"{SHORT_TITLE} · EPEX SPOT DE-LU 2019-2025"], size=9, color=(ICE if dark else SLATE))
    text(slide, "FTR_num", 11.6, 7.12, 1.2, 0.3, [f"{n} / 12"], size=9, color=(ICE if dark else SLATE), align=PP_ALIGN.RIGHT)


def new_slide(prs, dark=False):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(NAVY if dark else WHITE)
    return s


def kpi_card(slide, name, x, y, w, h, value, label, sub, color):
    rect(slide, f"BG_{name}", x, y, w, h, fill=SLATE_BG, line=GRID)
    text(slide, f"{name}_value", x + 0.2, y + 0.1, w - 0.4, 0.56, [value], size=30, color=color, bold=True)
    text(slide, f"{name}_label", x + 0.2, y + 0.68, w - 0.4, 0.28, [label], size=13, color=NAVY, bold=True)
    text(slide, f"{name}_sub", x + 0.2, y + 0.98, w - 0.4, 0.46, [sub], size=11, color=SLATE)


def insight_card(slide, name, x, y, w, h, title, bullets, size=13):
    rect(slide, f"BG_{name}", x, y, w, h, fill=SLATE_BG, line=GRID)
    text(slide, f"{name}_title", x + 0.2, y + 0.15, w - 0.4, 0.4, [title], size=15, color=NAVY, bold=True)
    text(slide, f"{name}_body", x + 0.2, y + 0.6, w - 0.4, h - 0.75, bullets, size=size, bullets=True, space_after=7)


# ============================================================================ QA
def _box(shape):
    return (shape.left, shape.top, shape.left + shape.width, shape.top + shape.height)


def assert_no_shape_overlaps(prs) -> int:
    """No two shapes intersect, except a BG_* container fully enclosing a child; all inside the slide."""
    checked, problems = 0, []
    for i, slide in enumerate(prs.slides, start=1):
        shapes = list(slide.shapes)
        for s in shapes:
            l, t, r, b = _box(s)
            assert l >= 0 and t >= 0 and r <= prs.slide_width and b <= prs.slide_height, f"slide {i}: {s.name} off-slide"
        for a in range(len(shapes)):
            for c in range(a + 1, len(shapes)):
                A, B = shapes[a], shapes[c]
                la, ta, ra, ba = _box(A)
                lb, tb, rb, bb = _box(B)
                inter = min(ra, rb) - max(la, lb) > 0 and min(ba, bb) - max(ta, tb) > 0
                checked += 1
                if not inter:
                    continue
                contains = lambda o, n: _box(o)[0] <= _box(n)[0] and _box(o)[1] <= _box(n)[1] and _box(o)[2] >= _box(n)[2] and _box(o)[3] >= _box(n)[3]
                if (A.name.startswith("BG_") and contains(A, B)) or (B.name.startswith("BG_") and contains(B, A)):
                    continue
                problems.append(f"slide {i}: '{A.name}' overlaps '{B.name}'")
    assert not problems, "\n".join(problems)
    return checked


def assert_text_fits(prs) -> None:
    """Conservative overflow estimate: Calibri average glyph width ~0.50 em, line height 1.2 em."""
    order = {sl.slide_id: i for i, sl in enumerate(prs.slides, start=1)}
    problems = []
    for fit in FIT_REGISTRY:
        i = order[fit["slide_id"]]
        need = 0.0
        for t, size in fit["paras"]:
            cpl = max(1, int((fit["w"] - 0.1) * 72 / (size * 0.50)))
            lines = max(1, -(-len(t) // cpl))
            need += lines * size * 1.2 / 72 + 6 / 72
        if need > fit["h"] + 0.12:
            problems.append(f"slide {i}: text overflow in '{fit['name']}' (needs {need:.2f}in, has {fit['h']:.2f}in)")
    assert not problems, "\n".join(problems)


# ============================================================================ deck
def build(m: dict, cache: dict) -> Presentation:
    k, d, p, fin = m["headline_kpis"], m["demand"], m["price"], m["financials"]
    p1, p2 = fin["pillar1_spot_arbitrage"], fin["pillar2_quantile_hedge"]
    st = {s["series"]: s for s in m["econometrics"]["stationarity"]}
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(SW), Inches(SH)
    notes = []

    # 1 · Cover ---------------------------------------------------------------------------
    s = new_slide(prs, dark=True)
    text(s, "cover_tag", 0.8, 1.0, 11.5, 0.35, ["DATA SCIENCE TECHNICAL ASSESSMENT · EPEX SPOT DE-LU"], size=12, color=ICE, bold=True)
    text(s, "cover_title", 0.8, 1.45, 11.7, 1.5, ["Day-Ahead European Power Forecasting & AI-Guided Procurement Optimization"], size=36, color=WHITE, bold=True)
    text(s, "cover_sub", 0.8, 3.05, 11.5, 0.5, ["Four coupled engines — demand, price, HiGHS MILP and a guardrailed Gemini 4 copilot — audited on all 8,760 hours of 2025"], size=16, color=ICE)
    text(s, "cover_author", 0.8, 3.7, 11.5, 0.4, [AUTHOR], size=16, color=WHITE, bold=True)
    for j, (v, lab, col) in enumerate([(f"−{k['demand_improvement_vs_entsoe_pct']:.0f}%", "demand error vs ENTSO-E", "34D399"),
                                       (f"{k['price_mae_eur']:.1f} €", "price MAE per MWh, 2025", "93C5FD"),
                                       (eur(k["combined_annual_eur"]), "audited 2025 value, 1 GW book", "FCD34D")]):
        x = 0.8 + j * 4.0
        text(s, f"cover_kpi{j}_v", x, 4.75, 3.6, 0.8, [v], size=40, color=col, bold=True)
        text(s, f"cover_kpi{j}_l", x, 5.55, 3.6, 0.4, [lab], size=13, color=ICE)
    footer(s, 1, dark=True)
    notes.append("Cover. Real Kaggle data only; every figure in this deck is injected from reports/metrics_summary.json.")

    # 2 · Executive summary ------------------------------------------------------------------
    s = new_slide(prs)
    header(s, "Executive summary", f"Four engines turn a 14-37 h forecasting problem into {eur(k['combined_annual_eur'])} of audited 2025 value for a 1 GW supplier")
    cards = [(f"−{k['demand_improvement_vs_entsoe_pct']:.1f}%", "Demand error vs ENTSO-E", f"MAE {k['demand_mae_mw']:,.0f} vs {k['entsoe_mae_mw']:,.0f} MW · DM p={k['demand_dm_pvalue']:.0e}", EMERALD),
             (f"{k['price_mae_eur']:.2f} €", "Price MAE per MWh", f"Weekly naive {k['naive_price_mae_eur']:.2f} € · −{k['price_improvement_vs_naive_pct']:.0f}%", BLUE),
             (f"{k['neg_price_roc_auc']:.3f}", "ROC-AUC, price ≤ 0 €", f"{k['nonpositive_hours_2025']} non-positive hours in 2025", VIOLET),
             (eur(k["combined_annual_eur"]), "Audited 2025 value", f"MILP {eur(k['pillar1_annual_eur'])} + hedge {eur(k['pillar2_annual_eur'])}", AMBER)]
    for j, c in enumerate(cards):
        kpi_card(s, f"kpi{j}", 0.55 + j * 3.1, 1.2, 2.9, 1.5, *c)
    steps = [("Problem", "Bid 24 hours before 12:00 CET with data only to D-1 10:00 — 14-37 h ahead, through negative-price and scarcity regimes."),
             ("4-engine architecture", "Demand ensemble + CQR · anchored price blend + regime classifiers · HiGHS MILP + newsvendor hedge · Gemini 4 copilot with guardrails."),
             ("Audited 2025 impact", f"Spot arbitrage settled on real EPEX prices: {eur(p1['annual_gain_eur'])} (95% CI {eur(p1['bootstrap_ci95'][0])}-{eur(p1['bootstrap_ci95'][1])}), {p1['oracle_capture_ratio_pct']:.0f}% of the oracle.")]
    for j, (h, b) in enumerate(steps):
        x = 0.55 + j * 4.15
        rect(s, f"BG_step{j}", x, 2.85, 3.75, 2.55, fill=SLATE_BG, line=GRID)
        text(s, f"step{j}_h", x + 0.2, 2.98, 3.35, 0.4, [h], size=16, color=BLUE, bold=True)
        text(s, f"step{j}_b", x + 0.2, 3.45, 3.35, 1.85, [b], size=14)
        if j < 2:
            arrow(s, f"arrow{j}", x + 3.8, 3.95, 0.3, 0.35)
    text(s, "exec_takeaway", 0.55, 5.65, 12.2, 1.3, [
        [("Decision asked: ", {"bold": True, "color": NAVY}), ("approve a 90-day production pilot on GCP (Cloud Run at 10:45 CET, bids to the desk by 11:05 CET) with the PICP and drift monitors as go/no-go gates.", {})],
        [("Leakage guarantee: ", {"bold": True, "color": NAVY}), (f"{len(STRICT_CUTOFF_ONLY_COLS)} realised and market-coupled columns are reachable only at or before D-1 10:00 — proven bit-for-bit by a corruption test.", {})]], size=14)
    footer(s, 2)
    notes.append("Executive summary: the four KPI cards are the headline gates; the three boxes tell the story from problem to audited value.")

    # 3 · Market context ----------------------------------------------------------------------
    s = new_slide(prs)
    y25 = m["data"]["annual_regimes"]["2025"]
    header(s, "Market context 2019-2025", f"Negative prices became structural: {y25['negative_hours']} hours below 0 € in 2025, while scarcity spikes still reach {y25['max_price']:.0f} €/MWh")
    picture(s, "fig01", 1, 0.55, 1.25, 7.4, 5.75)
    rect(s, "BG_gate", 8.2, 1.2, 4.6, 5.85, fill=SLATE_BG, line=GRID)
    text(s, "gate_title", 8.4, 1.32, 4.2, 0.4, ["The 12:00 CET gate-closure challenge"], size=15, bold=True)
    tl = [("D-1 10:00", "Last realised data (cutoff)", BLUE), ("D-1 11:00", "Pipeline runs: forecasts, MILP, Gemini", EMERALD),
          ("D-1 12:00", "EPEX SPOT gate closure", CORAL), ("D 00-23h", "Delivery: horizon 14-37 h", VIOLET)]
    for j, (t, lab, col) in enumerate(tl):
        yy = 1.9 + j * 0.78
        rect(s, f"tl_dot{j}", 8.4, yy + 0.05, 0.28, 0.28, fill=col)
        text(s, f"tl_t{j}", 8.8, yy - 0.04, 1.3, 0.4, [t], size=14, bold=True, color=col)
        text(s, f"tl_l{j}", 10.1, yy - 0.04, 2.55, 0.62, [lab], size=13)
    text(s, "ctx_body", 8.4, 5.05, 4.2, 1.9, [
        f"2025 mean {y25['mean_price']:.2f} €/MWh; min {y25['min_price']:.2f}, max {y25['max_price']:.2f}",
        f"Nuclear exit 15 Apr 2023 removed {m['data']['D6_nuclear_phaseout']['pre']['mean_nuclear_mw'] / 1000:.1f} GW of average baseload"], size=13, bullets=True)
    footer(s, 3)
    notes.append("Fig 1 plus the causal timeline. Everything after D-1 10:00 is invisible to the models.")

    # 4 · Forensic audit --------------------------------------------------------------------------
    s = new_slide(prs)
    fs = m["feature_selection"]
    header(s, "Forensic data audit & feature selection", "Six data traps neutralised before modelling; a shadow-noise funnel keeps only features that beat pure noise")
    npct = [v for v in m["data"]["D3_ntc_null_pct"].values() if v > 0]
    rows = [("D1", f"Coupling & realised-data leakage ({len(STRICT_CUTOFF_ONLY_COLS)} cols)", "Cutoff-only lookup at D-1 10:00"),
            ("D2", f"2026 boundary row ({m['data']['raw_rows']:,} raw)", f"Exactly {m['data']['clean_rows']:,} local hours"),
            ("D3", f"NTC gaps {min(npct):.0f}-{max(npct):.0f}% (FBMC)", "Regime flag, never dropna()"),
            ("D4", "Gas/carbon weekend gaps", "Causal forward-fill only"),
            ("D5", f"{m['data']['D5_load_forecast_nulls']} missing TSO forecasts", "Same hour, previous week"),
            ("D6", "Nuclear phase-out 15 Apr 2023", "Structural break dummy")]
    tbl = s.shapes.add_table(len(rows) + 1, 3, Inches(0.55), Inches(1.3), Inches(6.3), Inches(4.2)).table
    s.shapes[-1].name = "trap_table"
    for c, (h, wdt) in enumerate([("Trap", 0.7), ("Anomaly found", 2.9), ("Rule implemented", 2.7)]):
        tbl.columns[c].width = Inches(wdt)
        cell = tbl.cell(0, c)
        cell.text = h
    for r, row in enumerate(rows, start=1):
        for c, v in enumerate(row):
            tbl.cell(r, c).text = v
    for r in range(len(rows) + 1):
        for c in range(3):
            cell = tbl.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(NAVY if r == 0 else (SLATE_BG if r % 2 else WHITE))
            for para in cell.text_frame.paragraphs:
                for run in para.runs:
                    run.font.size, run.font.name = Pt(13), FONT
                    run.font.bold = r == 0 or c == 0
                    run.font.color.rgb = rgb(WHITE if r == 0 else NAVY)
    text(s, "funnel_note", 0.55, 5.75, 6.3, 1.25, [
        f"Shadow filter kept {fs['load']['n_selected_shadow']}/{fs['load']['n_candidates']} demand and {fs['price']['n_selected_shadow']}/{fs['price']['n_candidates']} price features",
        f"Ablation chose k = {fs['load']['final_k']} (demand) and k = {fs['price']['final_k']} (price) on walk-forward CV"], size=14, bullets=True)
    picture(s, "fig06", 6, 7.1, 1.25, 5.7, 5.75)
    footer(s, 4)
    notes.append("Forensic table and Fig 6.")

    # 5 · Physical drivers -------------------------------------------------------------------------
    s = new_slide(prs)
    e = m["econometrics"]
    header(s, "Physical market drivers", f"Residual load sets the price (Spearman ρ = {e['spearman_resload_price_2023_2025']:.2f}); the solar trough at 10-16 h is the cheapest window of the day")
    picture(s, "fig02", 2, 0.55, 1.25, 6.1, 3.75)
    picture(s, "fig03", 3, 6.85, 1.25, 5.95, 3.75)
    raw, res = st["price_eur_mwh (raw)"], st["price_residual (7d anchor)"]
    stats = [(f"p = {raw['kpss_pvalue']:.2f}", "KPSS, raw price: stationarity rejected", CORAL),
             (f"p = {res['kpss_pvalue']:.2f}", "KPSS, 7-day-anchor residual: stationary", EMERALD),
             (f"{y25['non_positive_hours']} h", "hours ≤ 0 € in 2025, mostly April-September", VIOLET)]
    for j, (v, lab, col) in enumerate(stats):
        x = 0.55 + j * 4.15
        rect(s, f"BG_stat{j}", x, 5.3, 3.9, 1.65, fill=SLATE_BG, line=GRID)
        text(s, f"stat{j}_v", x + 0.2, 5.42, 3.5, 0.65, [v], size=28, bold=True, color=col)
        text(s, f"stat{j}_l", x + 0.2, 6.1, 3.5, 0.75, [lab], size=13)
    footer(s, 5)
    notes.append("Figs 2 and 3 plus the ADF/KPSS evidence for the anchor decomposition.")

    # 6 · Methodology ------------------------------------------------------------------------------
    s = new_slide(prs)
    header(s, "Methodology & validation", "Four paradigms per engine, a 48 h purged walk-forward CV and a strict out-of-time 2025 holdout")
    eng = [("Engine 1 · Demand", "Spline Ridge · LightGBM · CatBoost · 24h PyTorch net on the TSO residual; rolling 60-day CQR", BLUE),
           ("Engine 2 · Price", "Anchored + level LightGBM, CatBoost, 24h net; CQR P10-P90; isotonic P(≤0), P(>150)", VIOLET),
           ("Engine 3 · Optimiser", "HiGHS MILP ±100 MW / 400 MWh, η = 92%; newsvendor quantile hedge; block bootstrap", EMERALD),
           ("Engine 4 · Gemini 4", "decision-1 risk gate + hydrogen JSON memo + deterministic EPEX guardrails", AMBER)]
    for j, (h, b, col) in enumerate(eng):
        x = 0.55 + j * 3.1
        rect(s, f"BG_eng{j}", x, 1.2, 2.9, 2.6, fill=SLATE_BG, line=GRID)
        rect(s, f"eng{j}_dot", x + 0.2, 1.38, 0.3, 0.3, fill=col)
        text(s, f"eng{j}_h", x + 0.6, 1.32, 2.2, 0.45, [h], size=15, bold=True, color=col)
        text(s, f"eng{j}_b", x + 0.2, 1.85, 2.55, 1.85, [b], size=13)
    text(s, "cv_title", 0.55, 4.0, 12.2, 0.4, ["Walk-forward validation: expanding train · 48 h embargo · validation"], size=15, bold=True)
    from src.validation import CV_FOLDS
    fmt = lambda a: pd.Timestamp(a).strftime("%Y-%m")
    folds = [(f"Fold {i + 1}", f"{fmt(a)} → {fmt(b)}") for i, (a, b) in enumerate(CV_FOLDS)] + [("Holdout", "2025 · 8,760 h")]
    for j, (f, rng) in enumerate(folds):
        yy = 4.5 + j * 0.4
        hold = j == len(folds) - 1
        tr_w = 7.1 if hold else 2.6 + j * 0.9
        vw = 1.6 if hold else 1.0
        text(s, f"fold{j}_lab", 0.55, yy, 1.0, 0.34, [f], size=12, bold=True)
        rect(s, f"fold{j}_train", 1.6, yy + 0.04, tr_w, 0.26, fill=ICE, rounded=False)
        rect(s, f"fold{j}_val", 1.6 + tr_w + 0.12, yy + 0.04, vw, 0.26, fill=(CORAL if hold else BLUE), rounded=False)
        text(s, f"fold{j}_rng", 1.6 + tr_w + vw + 0.25, yy, 2.2, 0.34, [rng], size=11, color=SLATE)
    footer(s, 6)
    notes.append("Validation: 5 folds over the post-nuclear regime; the 2025 holdout uses quarterly expanding refits with the same 48 h embargo.")

    # 7 · Engine 1 results ---------------------------------------------------------------------------
    s = new_slide(prs)
    header(s, "Engine 1 · Demand", f"The flagship ensemble cuts the official ENTSO-E forecast error by {k['demand_improvement_vs_entsoe_pct']:.1f}% with {k['demand_picp80_pct']:.1f}% calibrated P10-P90 coverage")
    picture(s, "fig07", 7, 0.55, 1.25, 7.4, 5.75)
    dmv = d["diebold_mariano"]["M4_vs_ENTSOE"]
    insight_card(s, "e1", 8.2, 1.2, 4.6, 5.85, "Why it wins", [
        f"MAE {k['demand_mae_mw']:,.0f} MW vs ENTSO-E {k['entsoe_mae_mw']:,.0f} MW on all 8,760 hours of 2025",
        f"HAC Diebold-Mariano: DM = {dmv['dm_stat']:.1f}, p = {dmv['p_value']:.0e}",
        f"Learns the TSO's drifting hourly bias from data observed by 10:00 on D-1",
        f"Rolling CQR lifts coverage from {100 * d['intervals_2025_uncalibrated']['picp_80']:.0f}% to {k['demand_picp80_pct']:.1f}% with 0 quantile crossings",
        f"Realistic forecast-weather noise costs only +{d['nwp_stress_test']['degradation_pct']:.1f}% MAE"])
    footer(s, 7)
    notes.append("Fig 7 and the Diebold-Mariano evidence.")

    # 8 · Engine 2 & SHAP -------------------------------------------------------------------------------
    s = new_slide(prs)
    header(s, "Engine 2 · Price & SHAP", f"Price MAE of {k['price_mae_eur']:.2f} €/MWh and a {k['neg_price_roc_auc']:.3f} ROC-AUC negative-price detector, with physically explainable drivers")
    picture(s, "fig08", 8, 0.55, 1.25, 6.1, 3.9)
    picture(s, "fig12", 12, 6.85, 1.25, 5.95, 3.9)
    pf = p["anchoring_finding"]
    stats = [(f"{k['price_mae_eur']:.2f} €", f"MAE vs {k['naive_price_mae_eur']:.2f} naive and {k['unanchored_price_mae_eur']:.2f} level-only LGBM", BLUE),
             (f"{k['price_picp80_pct']:.1f}%", "P10-P90 coverage after rolling CQR", EMERALD),
             (f"{k['spike_roc_auc']:.3f}", "ROC-AUC for scarcity spikes above 150 €", CORAL)]
    for j, (v, lab, col) in enumerate(stats):
        x = 0.55 + j * 4.15
        rect(s, f"BG_pst{j}", x, 5.35, 3.9, 1.6, fill=SLATE_BG, line=GRID)
        text(s, f"pst{j}_v", x + 0.2, 5.45, 3.5, 0.6, [v], size=28, bold=True, color=col)
        text(s, f"pst{j}_l", x + 0.2, 6.1, 3.5, 0.75, [lab], size=13)
    footer(s, 8)
    notes.append(f"Anchoring finding: anchored LGBM CV MAE {pf['cv_mae_anchored_lgbm']:.2f} vs level LGBM {pf['cv_mae_level_lgbm']:.2f}. {pf['note']}")

    # 9 · Engine 3 ------------------------------------------------------------------------------------
    s = new_slide(prs)
    header(s, "Engine 3 · Financial backtest", f"MILP arbitrage settled on real 2025 prices earns {eur(p1['annual_gain_eur'])} ({p1['oracle_capture_ratio_pct']:.0f}% of perfect foresight); both pillars are positive at 95% confidence")
    picture(s, "fig10", 10, 0.55, 1.25, 6.1, 3.85)
    picture(s, "fig11", 11, 6.85, 1.25, 5.95, 3.85)
    pills = [("Pillar 1 · 100% real spot arbitrage", f"{eur(p1['annual_gain_eur'])} · CI {eur(p1['bootstrap_ci95'][0])} to {eur(p1['bootstrap_ci95'][1])} · {p1['equivalent_full_cycles']:.0f} full cycles", EMERALD),
             ("Pillar 2 · quantile stress-test", f"{eur(p2['annual_saving_eur'])} · CI {eur(p2['bootstrap_ci95'][0])} to {eur(p2['bootstrap_ci95'][1])} · CVaR95 −{p2['cvar95_reduction_pct']:.0f}%", BLUE)]
    for j, (h, b, col) in enumerate(pills):
        x = 0.55 + j * 6.25
        rect(s, f"BG_pill{j}", x, 5.35, 6.0, 1.6, fill=SLATE_BG, line=GRID)
        text(s, f"pill{j}_h", x + 0.2, 5.45, 5.6, 0.45, [h], size=16, bold=True, color=col)
        text(s, f"pill{j}_b", x + 0.2, 5.95, 5.6, 0.9, [b], size=14)
    footer(s, 9)
    notes.append("Pillar 1 is realised on actual prices; Pillar 2 is a transparent parametric imbalance stress-test with a 3x3 sensitivity matrix.")

    # 10 · Engine 4 Gemini -------------------------------------------------------------------------------
    s = new_slide(prs)
    br = cache["briefings"]
    header(s, "Engine 4 · Gemini 4 copilot", "A calibrated risk gate and a schema-bound order memo, every number audited against EPEX limits before it reaches the desk")
    flow = [("gemini-decision-1", "Calibrated regime, load-shift and tail-risk scores"), ("gemini-4-hydrogen", "JSON-schema order memo per block"),
            ("EPEX guardrails", "[-500, 4000] €, ±100 MW, τ in [0.10, 0.90]")]
    for j, (h, b) in enumerate(flow):
        x = 0.55 + j * 2.5
        rect(s, f"BG_fl{j}", x, 1.2, 2.2, 1.35, fill=SLATE_BG, line=GRID)
        text(s, f"fl{j}_h", x + 0.12, 1.28, 1.96, 0.38, [h], size=13, bold=True, color=AMBER if j < 2 else EMERALD)
        text(s, f"fl{j}_b", x + 0.12, 1.68, 1.96, 0.8, [b], size=11)
        if j < 2:
            arrow(s, f"flarr{j}", x + 2.22, 1.72, 0.26, 0.3)
    picture(s, "fig13", 13, 0.55, 2.75, 7.4, 4.25)
    rows = []
    for key, lab in (("solar_negative_cliff", "Solar cliff"), ("winter_dunkelflaute_peak", "Dunkelflaute")):
        b = br[key]
        peak = max(b["memo"]["block_orders"], key=lambda o: abs(o["flex_dispatch_mw"]))
        rows.append([(f"{lab} · {b['packet']['delivery_date']}: ", {"bold": True}),
                     (f"{b['risk_gate']['desk_execution_regime'].replace('_', ' ')}, tail risk {b['risk_gate']['tail_risk_severity']:.1f}/3; "
                      f"{peak['block']} h {peak['action'].replace('_', ' ').lower()}, flex {peak['flex_dispatch_mw']:+.0f} MW, cap {peak['limit_price_cap_eur_mwh']:.0f} €", {})])
    n_pass = sum(b["guardrail_audit"]["passed"] for b in br.values())
    rows.append([("Audit: ", {"bold": True}), (f"{n_pass}/4 iconic days passed all guardrails · served from {cache['served_from'].replace('_', ' ')}", {})])
    rect(s, "BG_orders", 8.2, 1.2, 4.6, 5.85, fill=SLATE_BG, line=GRID)
    text(s, "orders_title", 8.4, 1.32, 4.2, 0.4, ["Concrete orders on the two extremes"], size=15, bold=True)
    text(s, "orders_body", 8.4, 1.85, 4.2, 5.05, rows, size=13, space_after=12)
    footer(s, 10)
    notes.append("Gemini 4 copilot: dual-mode live API or verified cache; deterministic fallback keeps the pipeline crash-free.")

    # 11 · Error forensics & GCP ------------------------------------------------------------------------
    s = new_slide(prs)
    header(s, "Error forensics & production", "Errors concentrate in winter evening ramps; the pipeline is robust to forecast weather and ready for a monitored GCP deployment")
    picture(s, "fig14", 14, 0.55, 1.25, 7.4, 3.0)
    steps = ["BigQuery", "Cloud Run 10:45", "Gemini API", "Drift / PICP", "Dash & BI 11:05"]
    for j, st_ in enumerate(steps):
        x = 0.55 + j * 1.5
        rect(s, f"BG_gcp{j}", x, 4.75, 1.3, 0.85, fill=(NAVY if j % 2 == 0 else BLUE))
        text(s, f"gcp{j}_t", x + 0.05, 4.8, 1.2, 0.75, [st_], size=12, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, "gcp_note", 0.55, 5.8, 7.4, 1.2, ["Scheduler at 10:45 CET; bids reach the desk at 11:05 CET, 55 minutes before gate closure. "
                                              "PICP drift outside [75%, 85%] or weekly MAE drift above 15% triggers an automatic refit."], size=13)
    insight_card(s, "e11", 8.2, 1.2, 4.6, 5.85, "Robustness evidence", [
        f"Demand MAE +{d['nwp_stress_test']['degradation_pct']:.1f}% under AR(1) NWP noise",
        f"Price MAE +{p['nwp_stress_test']['degradation_pct']:.1f}% under the same noise",
        f"Price MAE on non-positive hours {p['regime_mae_2025']['non_positive_hours']:.1f} €, on spikes {p['regime_mae_2025']['spike_hours_gt150']:.1f} €",
        "Same code path in backtest and production: no leakage-prone refactor"])
    footer(s, 11)
    notes.append("Fig 14 and the target production architecture.")

    # 12 · Roadmap ---------------------------------------------------------------------------------------
    s = new_slide(prs, dark=True)
    header(s, "Strategic roadmap", "Three takeaways and a 90-day plan to put the copilot in front of the trading desk", dark=True)
    take = [("Forecast edge", f"−{k['demand_improvement_vs_entsoe_pct']:.0f}% vs ENTSO-E and {k['price_mae_eur']:.1f} € price MAE, calibrated at ~80%"),
            ("Money, not metrics", f"{eur(k['combined_annual_eur'])} audited 2025 value; both pillars positive at 95%"),
            ("Trustworthy AI", "Gemini 4 memos pass deterministic EPEX guardrails before any order")]
    for j, (h, b) in enumerate(take):
        x = 0.55 + j * 4.15
        rect(s, f"BG_take{j}", x, 1.3, 3.9, 2.3, fill="1E293B")
        text(s, f"take{j}_h", x + 0.2, 1.42, 3.5, 0.45, [h], size=18, bold=True, color="34D399")
        text(s, f"take{j}_b", x + 0.2, 1.95, 3.5, 1.5, [b], size=14, color=WHITE)
    road = [("Days 1-30", "Intraday continuous (SIDC/XBID) re-optimisation of the flexible asset"),
            ("Days 31-60", "EPEX multi-step bid curves from the full conformal quantile fan"),
            ("Days 61-90", "ECMWF 50-member ensembles for weather-driven quantiles")]
    for j, (h, b) in enumerate(road):
        x = 0.55 + j * 4.15
        text(s, f"road{j}_h", x, 4.0, 3.9, 0.45, [h], size=16, bold=True, color="FCD34D")
        text(s, f"road{j}_b", x, 4.5, 3.9, 1.2, [b], size=14, color=WHITE)
    text(s, "close", 0.55, 6.0, 12.2, 0.8, ["Ask: green-light the 90-day pilot with PICP and drift monitors as the go/no-go gates"], size=18, bold=True, color=WHITE)
    footer(s, 12, dark=True)
    notes.append("Close with the decision.")

    for slide, n in zip(prs.slides, notes):
        slide.notes_slide.notes_text_frame.text = n
    return prs


def main() -> None:
    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    cache = json.loads(GEMINI_CACHE_PATH.read_text(encoding="utf-8"))
    prs = build(m, cache)
    assert len(prs.slides) == 12
    pairs = assert_no_shape_overlaps(prs)
    assert_text_fits(prs)
    DELIVERABLES_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"Saved {OUT.name}: 12 slides, {pairs:,} shape pairs checked, 0 overlaps, 0 estimated text overflows")


if __name__ == "__main__":
    main()
