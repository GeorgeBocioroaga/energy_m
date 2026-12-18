"""Generate the 14-slide v2 executive deck, written to about 80% ASD-STE100 (Simplified Technical English).

v2 sits next to v1 (``scripts/build_presentation.py``) for a side-by-side comparison and never overwrites it.
It reuses the v1 design system: the same grid, palette, primitives and QA checks (``assert_no_shape_overlaps``
and ``assert_text_fits``). It adds two plain-English context slides after the executive summary: a primer on
the Day-Ahead market and the purpose of the project. Every title, bullet and speaker note uses short,
active sentences and one fixed name per concept.

Two more gates run before the file is saved:

* ``assert_text_fits_metrics`` wraps every paragraph with real Calibri glyph widths, including table cells,
  and fails on any text that needs more height than its box or on any word that is wider than its box.
* ``lint_style`` fails on banned filler words, em dashes, titles over 16 words and sentences over 25 words.

All numbers come from ``reports/metrics_summary.json`` and ``reports/gemini_cached_briefings.json``.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path

import pandas as pd
from PIL import ImageFont
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_presentation as v1  # noqa: E402
from build_presentation import (  # noqa: E402
    AMBER, BLUE, CORAL, EMERALD, FONT, GRID, ICE, NAVY, SLATE, SLATE_BG, SW, SH, VIOLET, WHITE,
    arrow, eur, header, insight_card, new_slide, picture, pm, rect, rgb, text,
)
from src.config import AUTHOR, DELIVERABLES_DIR, GEMINI_CACHE_PATH, METRICS_PATH  # noqa: E402
from src.gemini_advisor import REGIME_NAMES  # noqa: E402
from src.preprocessing import STRICT_CUTOFF_ONLY_COLS  # noqa: E402
from src.validation import CV_FOLDS  # noqa: E402

OUT = DELIVERABLES_DIR / "Executive_Presentation_Energy_AI_Trading_v2_STE80.pptx"
FINAL_DIR = PROJECT_ROOT / "FINAL_DE_TRIMIS_GEORGE_BOCIOROAGA"
FINAL_COPY = FINAL_DIR / "DE_LU_Energy_Forecasting_Presentation_v2_STE80.pptx"
N_SLIDES = 14
RED_TINT, BLUE_TINT = "FEF2F2", "EFF6FF"
MINUS = "\u2212"
P_SIG = "p\u00a0<\u00a00.0001"  # no-break spaces keep the test result on one line
ACTION_TEXT = {"BUY_BASE": "buy the base volume", "BUY_UPPER_QUANTILE": "buy at an upper load quantile",
               "HOLD_MEDIAN": "buy the median forecast", "REDUCE_TO_LOWER_QUANTILE": "buy at a lower load quantile"}


def battery_move(mw: float) -> str:
    """Plain-English battery instruction: positive flex charges, negative flex discharges."""
    return f"battery {'charges' if mw > 0 else 'discharges'} {abs(mw):.0f} MW" if round(mw) else "battery idle"


def num(x: float, d: int = 1) -> str:
    """Plain number with a true minus sign, e.g. −15.3."""
    return f"{MINUS if x < 0 else ''}{abs(x):.{d}f}"


def pct(x: float, d: int = 1, signed: bool = False) -> str:
    """Percentage with a true minus sign, e.g. −42.5% or +0.40%."""
    sign = MINUS if x < 0 else ("+" if signed else "")
    return f"{sign}{abs(x):.{d}f}%"


# ============================================================================ primitives (v2 additions)
def footer(slide, n: int, dark: bool = False) -> None:
    col = ICE if dark else SLATE
    text(slide, "FTR_text", 0.55, 7.12, 10.5, 0.3, [f"{v1.SHORT_TITLE} · EPEX SPOT DE-LU 2019-2025"], size=9, color=col)
    text(slide, "FTR_num", 11.6, 7.12, 1.2, 0.3, [f"{n} / {N_SLIDES}"], size=9, color=col, align=PP_ALIGN.RIGHT)


def oval(slide, name: str, x: float, y: float, d: float, fill: str, label: str = "", size: int = 14):
    """Filled circle; with a label it becomes a numbered badge (the text lives in the shape itself)."""
    shp = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    shp.name = name
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(fill)
    shp.line.fill.background()
    shp.shadow.inherit = False
    if label:
        tf = shp.text_frame
        for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, side, 0)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = label
        r.font.name, r.font.size, r.font.bold = FONT, Pt(size), True
        r.font.color.rgb = rgb(WHITE)
    return shp


def kpi_card(slide, name, x, y, w, h, value, label, sub, color):
    """v1 KPI card with value and label boxes sized to real Calibri line heights (v1 clips ~0.03in)."""
    rect(slide, f"BG_{name}", x, y, w, h, fill=SLATE_BG, line=GRID)
    text(slide, f"{name}_value", x + 0.2, y + 0.07, w - 0.4, 0.6, [value], size=30, color=color, bold=True)
    text(slide, f"{name}_label", x + 0.2, y + 0.67, w - 0.4, 0.3, [label], size=13, color=NAVY, bold=True)
    text(slide, f"{name}_sub", x + 0.2, y + 0.98, w - 0.4, 0.47, [sub], size=11, color=SLATE)


# ============================================================================ QA gates (v2 additions)
LINE_EM = 1.22  # Calibri single line spacing: ascent + descent + line gap, in em


class GlyphMeter:
    """Measures text with the real Calibri / Calibri Bold outlines that PowerPoint uses."""

    def __init__(self) -> None:
        fonts = Path(os.environ.get("WINDIR", "")) / "Fonts"
        self.files = {False: fonts / "calibri.ttf", True: fonts / "calibrib.ttf"}
        self.ok = bool(os.environ.get("WINDIR")) and all(f.exists() for f in self.files.values())
        self._fonts: dict[bool, ImageFont.FreeTypeFont] = {}

    def width_pt(self, s: str, size: float, bold: bool) -> float:
        if bold not in self._fonts:
            self._fonts[bold] = ImageFont.truetype(str(self.files[bold]), size=100)
        return self._fonts[bold].getlength(s) * size / 100


def _paragraph_lines(paragraph, width_pt: float, meter: GlyphMeter) -> tuple[int, float, list[str]]:
    """Greedy word wrap of one paragraph across runs of different size and weight."""
    chars = []
    for r in paragraph.runs:
        size = r.font.size.pt if r.font.size else 18.0
        chars += [(ch, size, bool(r.font.bold)) for ch in r.text]
    if not chars:
        return 0, 0.0, []

    def width(seq) -> float:
        total, i = 0.0, 0
        while i < len(seq):
            j = i
            while j < len(seq) and seq[j][1:] == seq[i][1:]:
                j += 1
            total += meter.width_pt("".join(c[0] for c in seq[i:j]), seq[i][1], seq[i][2])
            i = j
        return total

    words, cur = [], []
    for c in chars:
        if c[0] == " ":  # a no-break space (U+00A0) keeps a value and its unit together, as in PowerPoint
            if cur:
                words.append((cur, c))
                cur = []
        else:
            cur.append(c)
    if cur:
        words.append((cur, None))
    lines, line_w, gap, too_wide = 1, 0.0, 0.0, []
    for word, space in words:
        ww = width(word)
        if ww > width_pt:
            too_wide.append("".join(c[0] for c in word))
        if line_w == 0:
            line_w = ww
        elif line_w + gap + ww <= width_pt:
            line_w += gap + ww
        else:
            lines, line_w = lines + 1, ww
        gap = width([space]) if space else 0.0
    return lines, max(c[1] for c in chars), too_wide


def _frame_need(tf, width_in: float, meter: GlyphMeter) -> tuple[float, list[str]]:
    paras = [p for p in tf.paragraphs if p.runs and "".join(r.text for r in p.runs).strip()]
    need, wide = 0.0, []
    for k, p in enumerate(paras):
        n, size, tw = _paragraph_lines(p, width_in * 72, meter)
        need += n * size * LINE_EM / 72
        if k < len(paras) - 1 and p.space_after is not None:
            need += p.space_after.pt / 72
        wide += tw
    return need, wide


def assert_text_fits_metrics(prs) -> int | None:
    """Every text box and table cell holds its text at real Calibri widths. Returns frames checked."""
    meter = GlyphMeter()
    if not meter.ok:
        print("Calibri font files not found: glyph-metric text check skipped (the v1 estimate still ran)")
        return None
    problems, frames = [], 0
    inch = lambda e: Emu(e).inches  # noqa: E731
    for i, slide in enumerate(prs.slides, start=1):
        for shp in slide.shapes:
            if shp.has_text_frame and shp.text_frame.text.strip():
                tf = shp.text_frame
                w = inch(shp.width - tf.margin_left - tf.margin_right)
                h = inch(shp.height - tf.margin_top - tf.margin_bottom)
                need, wide = _frame_need(tf, w, meter)
                frames += 1
                if need > h + 0.02:
                    problems.append(f"slide {i}: '{shp.name}' needs {need:.2f}in, has {h:.2f}in")
                problems += [f"slide {i}: '{shp.name}' word wider than its box: {t!r}" for t in wide]
            if shp.has_table:
                tbl = shp.table
                for r, row in enumerate(tbl.rows):
                    for c, col in enumerate(tbl.columns):
                        cell = tbl.cell(r, c)
                        w = inch(col.width - cell.margin_left - cell.margin_right)
                        h = inch(row.height - cell.margin_top - cell.margin_bottom)
                        need, wide = _frame_need(cell.text_frame, w, meter)
                        frames += 1
                        if need > h + 0.02:
                            problems.append(f"slide {i}: table cell ({r},{c}) needs {need:.2f}in, has {h:.2f}in")
                        problems += [f"slide {i}: table cell ({r},{c}) word wider than its box: {t!r}" for t in wide]
    assert not problems, "\n".join(problems)
    return frames


BANNED = re.compile(
    r"\b(delve\w*|robust\w*|seamless\w*|leverag\w*|utili[sz]\w*|harness\w*|holistic|cutting-edge|paradigm\w*|"
    r"comprehensive|actionable insights?|crucial|landscape|realm|unlock\w*|elevate\w*|foster\w*|streamlin\w*|"
    r"ensur\w*|facilitat\w*|in order to|prior to|approximately|numerous|game-changer|tapestry)\b", re.IGNORECASE)
MAX_TITLE_WORDS, MAX_SENTENCE_WORDS = 16, 25


def _words(s: str) -> list[str]:
    return [t for t in s.split() if re.search(r"[A-Za-z0-9€]", t)]


def lint_style(prs) -> dict:
    """80% STE gate on slide text and speaker notes: banned words, em dashes, title and sentence length."""
    problems, n_sent, longest = [], 0, 0
    for i, slide in enumerate(prs.slides, start=1):
        paras = []
        for shp in slide.shapes:
            if shp.has_text_frame:
                paras += [p.text for p in shp.text_frame.paragraphs]
                if shp.name == "HDR_title" and len(_words(shp.text_frame.text)) > MAX_TITLE_WORDS:
                    problems.append(f"slide {i}: title has {len(_words(shp.text_frame.text))} words")
            if shp.has_table:
                paras += [cell.text for row in shp.table.rows for cell in row.cells]
        paras += slide.notes_slide.notes_text_frame.text.split("\n")
        for para in paras:
            if "\u2014" in para:
                problems.append(f"slide {i}: em dash in {para[:60]!r}")
            hit = BANNED.search(para)
            if hit:
                problems.append(f"slide {i}: banned word {hit.group(0)!r} in {para[:60]!r}")
            for sent in re.split(r"(?<=[.!?])\s+", para.replace("\u2022 ", "")):
                n = len(_words(sent))
                if n:
                    n_sent, longest = n_sent + 1, max(longest, n)
                if n > MAX_SENTENCE_WORDS:
                    problems.append(f"slide {i}: {n}-word sentence {sent[:60]!r}")
    assert not problems, "\n".join(problems)
    return {"sentences": n_sent, "longest": longest}


# ============================================================================ deck
def build(m: dict, cache: dict) -> Presentation:
    k, d, p, fin = m["headline_kpis"], m["demand"], m["price"], m["financials"]
    p1, p2, asset = fin["pillar1_spot_arbitrage"], fin["pillar2_quantile_hedge"], fin["asset"]
    y25, regimes = m["data"]["annual_regimes"]["2025"], m["data"]["annual_regimes"]
    nuc = m["data"]["D6_nuclear_phaseout"]
    st = {s["series"]: s for s in m["econometrics"]["stationarity"]}
    br = cache["briefings"]
    alpha = fin["ml_alpha_vs_naive_desk_eur"]
    net_lo, net_hi = fin["combined_net_wear_range_eur"]
    ws = p1["wear_sensitivity"]
    w10 = ws.get("10", list(ws.values())[-1])
    n_cols = len(STRICT_CUTOFF_ONLY_COLS)
    n_checks = len(next(iter(br.values()))["guardrail_audit"]["checks"])
    n_pass = sum(b["guardrail_audit"]["passed"] for b in br.values())
    n_days = len(br)
    battery = f"Battery ({asset['power_mw']:.0f} MW / {asset['capacity_mwh']:.0f} MWh)"
    comp = fin["ml_alpha_components"]
    alpha_bat, alpha_hedge = comp["battery_uplift_vs_d7_price_plan_eur"], comp["hedge_saving_vs_p50_bid_eur"]
    refits = m["holdout_refits"]
    seen_2025 = ", ".join(f"{r['train_hours_from_test_year']:,}" for r in refits)
    bf = m["data"]["D4_warmup_backfilled_hours"]
    dem_err = pct(-k["demand_improvement_vs_entsoe_pct"])
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(SW), Inches(SH)
    notes = []

    # 1 · Cover ---------------------------------------------------------------------------------------
    s = new_slide(prs, dark=True)
    text(s, "cover_tag", 0.8, 1.0, 11.5, 0.35, ["DATA SCIENCE TECHNICAL ASSESSMENT · EPEX SPOT DE-LU"], size=12, color=ICE, bold=True)
    text(s, "cover_title", 0.8, 1.45, 11.7, 1.5, ["Day-Ahead European Power Forecasting & AI-Guided Procurement Optimization"], size=36, color=WHITE, bold=True)
    text(s, "cover_sub", 0.8, 3.0, 11.5, 0.65, [f"Four engines forecast German power demand and price, schedule a battery and write a checked trader memo. "
                                                f"The test year is 2025: all {k['test_hours_2025']:,} hours."], size=16, color=ICE)
    text(s, "cover_author", 0.8, 3.8, 11.5, 0.4, [AUTHOR], size=16, color=WHITE, bold=True)
    for j, (v, lab, col) in enumerate([(dem_err, "demand error vs the official ENTSO-E forecast", "34D399"),
                                       (pm(k["price_mae_eur"]), "price error (MAE) in the 2025 test year", "93C5FD"),
                                       (eur(alpha), "forecasting alpha in 2025: battery vs a D-7 plan, hedge vs a P50 bid", "FCD34D")]):
        x = 0.8 + j * 4.0
        text(s, f"cover_kpi{j}_v", x, 4.75, 3.6, 0.8, [v], size=40, color=col, bold=True)
        text(s, f"cover_kpi{j}_l", x, 5.55, 3.6, 0.7, [lab], size=13, color=ICE)
    footer(s, 1, dark=True)
    notes.append("A German supplier with 1 GW of average load must bid tomorrow's power by 12:00 the day before. "
                 "The models may use data only up to 10:00. I built the forecasts, the battery optimiser and the trader memo "
                 "for that problem. I tested all of it on 2025. No model or setting was tuned on 2025. "
                 "Each quarterly refit trains only on hours delivered before its quarter.")

    # 2 · Executive summary ---------------------------------------------------------------------------
    s = new_slide(prs)
    header(s, "Executive summary", f"{eur(k['combined_annual_eur'])} of 2025 value for a 1 GW supplier; the models add {eur(alpha)} over two baselines")
    cards = [(dem_err, "Demand error vs ENTSO-E", f"MAE {k['demand_mae_mw']:,.0f} vs {k['entsoe_mae_mw']:,.0f} MW. DM test {P_SIG}", EMERALD),
             (pm(k["price_mae_eur"]), "Price MAE, 2025", f"{k['price_improvement_vs_naive_pct']:.0f}% lower than the naive {pm(k['naive_price_mae_eur'])}", BLUE),
             (f"{k['neg_price_roc_auc']:.3f}", "ROC-AUC, price ≤ €0", f"{k['nonpositive_hours_2025']} hours at or below €0 in 2025", VIOLET),
             (eur(alpha), "Forecasting alpha", f"Battery +{eur(alpha_bat)} vs a D-7 plan. Hedge +{eur(alpha_hedge)} vs a P50 bid", AMBER)]
    for j, c in enumerate(cards):
        kpi_card(s, f"kpi{j}", 0.55 + j * 3.1, 1.2, 2.9, 1.5, *c)
    steps = [("Problem", "Bid all 24 hours of tomorrow by 12:00 CET. Use only data known by 10:00 the day before. "
                         "Prices swing from below zero to scarcity spikes."),
             ("Approach", "Four engines do the work. Two forecast demand and price with 80% bands. "
                          "One schedules the battery and sizes the hedge. Gemini writes the checked trader memo."),
             ("2025 result", f"The battery and the hedge earn {eur(k['combined_annual_eur'])} gross, {eur(net_lo)} to {eur(net_hi)} after battery wear. "
                             f"The same battery on last week's prices earns {eur(k['pillar1_naive_dispatch_eur'])}.")]
    for j, (h, b) in enumerate(steps):
        x = 0.55 + j * 4.15
        rect(s, f"BG_step{j}", x, 2.85, 3.75, 2.55, fill=SLATE_BG, line=GRID)
        text(s, f"step{j}_h", x + 0.2, 2.98, 3.35, 0.4, [h], size=16, color=BLUE, bold=True)
        text(s, f"step{j}_b", x + 0.2, 3.45, 3.35, 1.85, [b], size=16)
        if j < 2:
            arrow(s, f"arrow{j}", x + 3.8, 3.95, 0.3, 0.35)
    text(s, "exec_takeaway", 0.55, 5.6, 12.2, 1.4, [
        [("Decision: ", {"bold": True}), ("approve a 90-day shadow pilot that sends bids to the desk by 11:05 CET. "
                                          "Continue while the 80% bands cover 75–85% of hours. Stop after two weeks outside that range.", {})],
        [("No look-ahead: ", {"bold": True}), (f"the models read all {n_cols} realised and market-coupled columns only up to D-1 10:00. "
                                               f"A corruption test proves it. Only the first {bf['carbon_price_usd']} h (carbon) and {bf['gas_price_usd']} h (gas) "
                                               "of 2019 are back-filled, inside the warm-up.", {})]], size=14, space_after=8)
    footer(s, 2)
    notes.append(f"Two numbers matter. The battery and the hedge are worth {eur(k['combined_annual_eur'])} a year on 2025 prices. "
                 f"A desk that runs the same optimiser on last week's prices already makes {eur(k['pillar1_naive_dispatch_eur'])} from the battery. "
                 f"The models add {eur(alpha)} against two reference points. The battery adds {eur(alpha_bat)} against a plan "
                 f"on last week's prices. The hedge saves {eur(alpha_hedge)} against a P50 bid. Against one D-7 desk for both, "
                 f"the stack is worth {eur(fin['ml_alpha_single_reference']['gross_eur'])}. I lead with the smaller figure.")

    # 3 · NEW: Day-Ahead market primer ---------------------------------------------------------------------
    s = new_slide(prs)
    header(s, "Market primer in plain English", "How the European Day-Ahead power market works, in three rules")
    cols = [(BLUE, "The 12:00 CET deadline"), (AMBER, "Merit order and extremes"), (CORAL, "The imbalance penalty")]
    for j, (col, h) in enumerate(cols):
        x = 0.55 + j * 4.15
        rect(s, f"BG_rule{j}", x, 1.2, 3.95, 4.95, fill=SLATE_BG, line=GRID)
        oval(s, f"rule{j}_badge", x + 0.22, 1.36, 0.44, col, str(j + 1))
        text(s, f"rule{j}_h", x + 0.78, 1.36, 2.95, 0.46, [h], size=16, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    # rule 1: timeline
    x = 0.55
    for r, (t, lab, col) in enumerate([("D-1 10:00", "Data cutoff for the models", BLUE),
                                       ("D-1 12:00", "Bids for all 24 hours are due", CORAL),
                                       ("D 00–23h", "Delivery, 14 to 37 h later on a 24-hour day", VIOLET)]):
        yy = 2.0 + r * 0.68
        oval(s, f"r1_dot{r}", x + 0.26, yy + 0.07, 0.22, col)
        text(s, f"r1_time{r}", x + 0.6, yy, 1.12, 0.36, [t], size=13, bold=True, color=col)
        text(s, f"r1_lab{r}", x + 1.76, yy, 1.98, 0.56, [lab], size=12)
    text(s, "r1_body", x + 0.22, 4.3, 3.51, 1.75, [
        "Day-Ahead auction: a daily auction at 12:00 CET that sets tomorrow's 24 hourly prices.",
        "Suppliers commit all 24 hourly volumes before noon. Nobody can wait for tomorrow's weather."], size=13, bullets=True, space_after=8)
    # rule 2: schematic merit order + the 2025 extremes
    x = 0.55 + 4.15
    text(s, "r2_schematic", x + 0.22, 1.98, 1.7, 0.24, ["Schematic, not to scale"], size=9, color=SLATE)
    for b, (lab, hgt, col) in enumerate([("Wind & solar", 0.2, EMERALD), ("Lignite", 0.4, SLATE), ("Coal", 0.6, "475569"), ("Gas", 0.85, CORAL)]):
        bx = x + 0.22 + b * 0.903
        rect(s, f"r2_bar{b}", bx, 2.85 - hgt, 0.8, hgt, fill=col, rounded=False)
        text(s, f"r2_lab{b}", bx, 2.88, 0.8, 0.4, [lab], size=10, color=NAVY, align=PP_ALIGN.CENTER)
    for c, (v, lab, col) in enumerate([(pm(y25["min_price"]), "2025 low, on a sunny midday", BLUE),
                                       (pm(y25["max_price"]), "2025 high, on a winter evening", CORAL)]):
        cx = x + 0.22 + c * 1.81
        rect(s, f"BG_r2chip{c}", cx, 3.36, 1.7, 0.84, fill=WHITE, line=GRID)
        text(s, f"r2chip{c}_v", cx + 0.06, 3.38, 1.58, 0.33, [v], size=14, bold=True, color=col)
        text(s, f"r2chip{c}_l", cx + 0.06, 3.71, 1.58, 0.44, [lab], size=10, color=SLATE)
    text(s, "r2_body", x + 0.22, 4.3, 3.51, 1.75, [
        "Merit order: the cheapest plants run first; the last one sets the price.",
        "Sunny middays push prices below zero: buyers get paid to take power.",
        "Dunkelflaute (dark, windless winter days): gas runs and prices spike."], size=13, bullets=True, space_after=6)
    # rule 3: short vs long
    x = 0.55 + 2 * 4.15
    for r, (yy, h, b, col, tint) in enumerate([
            (2.0, "Buy too little: SHORT", "Pay the imbalance price for the gap. Worst in scarcity spikes, often in the evening.", CORAL, RED_TINT),
            (3.06, "Buy too much: LONG", "The surplus settles at the imbalance price. Worst when prices are negative.", BLUE, BLUE_TINT)]):
        rect(s, f"BG_r3box{r}", x + 0.22, yy, 3.51, 0.98, fill=tint, line=GRID)
        text(s, f"r3box{r}_h", x + 0.34, yy + 0.06, 3.27, 0.3, [h], size=13, bold=True, color=col)
        text(s, f"r3box{r}_b", x + 0.34, yy + 0.38, 3.27, 0.54, [b], size=11)
    text(s, "r3_body", x + 0.22, 4.3, 3.51, 1.75, [
        "reBAP: the German imbalance price. It settles every gap between bought and used power.",
        "The cost is asymmetric, so forecast errors cost real money. Engine 3 sizes each bid to cut that cost."], size=13, bullets=True, space_after=8)
    text(s, "primer_takeaway", 0.55, 6.3, 12.2, 0.65, [[("How the project uses these rules: ", {"bold": True}),
                                                          ("forecast before the 10:00 cutoff, predict the price regime, and size every bid against the imbalance cost.", {})]], size=14)
    footer(s, 3)
    notes.append("This slide is for readers outside power trading. Three rules drive every number in the deck. "
                 "First, the bid deadline comes before tomorrow's weather is known. Second, the merit order makes prices jump "
                 "between below zero and scarcity levels. Third, every forecast error becomes a cost at the imbalance price. "
                 "The project models that cost with a parametric penalty, not with settled reBAP data.")

    # 4 · NEW: Project purpose ------------------------------------------------------------------------------
    s = new_slide(prs)
    header(s, "Project purpose", f"Turn price swings into {eur(alpha)} a year of forecasting alpha for a 1 GW supplier")
    rect(s, "BG_question", 0.55, 1.2, 12.25, 1.38, fill=SLATE_BG, line=GRID)
    text(s, "q_tag", 0.75, 1.26, 11.85, 0.26, ["THE BUSINESS QUESTION"], size=10, bold=True, color=BLUE)
    text(s, "q_text", 0.75, 1.53, 11.85, 0.42, ["How much should the desk buy for each hour of tomorrow, and when should the battery charge or discharge?"], size=16, bold=True)
    text(s, "q_profile", 0.75, 1.98, 11.85, 0.52, [f"Client: a German supplier with 1,000 MW average load and a {battery}. "
                                                   "Rule: use only data known by 10:00 CET on the day before delivery."], size=12, color=SLATE)
    engines = [("Engine 1 · Demand", "Predicts hourly demand (load) with an 80% uncertainty band.", dem_err, "error vs the official ENTSO-E forecast", EMERALD),
               ("Engine 2 · Price", "Predicts the hourly price. Flags negative-price and spike hours.", pm(k["price_mae_eur"]),
                f"MAE · ROC-AUC {k['neg_price_roc_auc']:.3f} (negative) and {k['spike_roc_auc']:.3f} (spike)", BLUE),
               ("Engine 3 · Optimiser", "Schedules the battery with a MILP optimiser. Sizes the hedge every hour.", eur(k["combined_annual_eur"]),
                f"gross value · {eur(alpha)} forecasting alpha · CVaR95 {pct(-p2['cvar95_reduction_pct'])}", AMBER),
               ("Engine 4 · Gemini copilot", "Turns the forecasts into a daily trader memo with clear orders.", f"{n_checks}/{n_checks}",
                f"guardrail checks pass on all {n_days} reference days", VIOLET)]
    y0 = 2.8
    for j, (h, role, val, lab, col) in enumerate(engines):
        x = 0.55 + j * 3.1
        rect(s, f"BG_eng{j}", x, y0, 2.86, 2.3, fill=WHITE, line=GRID)
        oval(s, f"eng{j}_dot", x + 0.18, y0 + 0.16, 0.2, col)
        text(s, f"eng{j}_h", x + 0.44, y0 + 0.06, 2.34, 0.4, [h], size=13, bold=True, color=col)
        text(s, f"eng{j}_role", x + 0.18, y0 + 0.5, 2.55, 0.75, [role], size=12)
        text(s, f"eng{j}_v", x + 0.18, y0 + 1.28, 2.55, 0.45, [val], size=22, bold=True, color=col)
        text(s, f"eng{j}_l", x + 0.18, y0 + 1.74, 2.55, 0.5, [lab], size=11, color=SLATE)
        if j < 3:
            arrow(s, f"eng_arrow{j}", x + 2.88, y0 + 1.0, 0.19, 0.3)
    text(s, "defs", 0.55, 5.24, 12.25, 0.44, [[("Terms: ", {"bold": True, "color": NAVY}),
                                                ("forecasting alpha = battery value above the same plan on last week's prices, plus the hedge saving against a P50 bid. "
                                                 "CVaR95 = mean cost of the worst 5% of days. MILP = an exact scheduling optimiser.", {})]], size=11, color=SLATE)
    text(s, "role_tag", 0.55, 5.8, 12.25, 0.26, ["WHY IT MATTERS FOR THE ROLE"], size=10, bold=True, color=BLUE)
    chips = [("No look-ahead", "Hard data cutoff at D-1 10:00"), ("Out-of-time test", "No tuning on 2025; refits use earlier hours"),
             ("Statistical tests", "Diebold-Mariano tests, bootstrap CIs"), ("Results in euros", "Each engine reports its value in euros")]
    for j, (h, b) in enumerate(chips):
        x = 0.55 + j * 3.1
        rect(s, f"BG_chip{j}", x, 6.1, 2.86, 0.88, fill=SLATE_BG, line=GRID)
        text(s, f"chip{j}_h", x + 0.15, 6.15, 2.58, 0.3, [h], size=13, bold=True, color=NAVY)
        text(s, f"chip{j}_b", x + 0.15, 6.46, 2.58, 0.46, [b], size=11, color=SLATE)
    footer(s, 4)
    notes.append("The business question is simple: how much to buy for each hour, and when to run the battery. "
                 "Four engines answer it in sequence. Each engine reports its result in euros, not only as an error score. "
                 "The 1,000 MW client is the national load scaled down, so every euro figure is for that size.")

    # 5 · Market context ------------------------------------------------------------------------------------
    s = new_slide(prs)
    y19, y22 = regimes["2019"], regimes["2022"]
    header(s, "Market context 2019-2025", f"Negative prices are now structural: {y25['negative_hours']} hours below €0 in 2025, up from {y19['negative_hours']} in 2019")
    picture(s, "fig01", 1, 0.55, 1.25, 7.4, 5.75)
    insight_card(s, "ctx", 8.2, 1.2, 4.6, 5.85, "What changed, 2019 to 2025", [
        f"2022: the gas crisis lifts the mean price to {pm(y22['mean_price'])}.",
        f"15 Apr 2023: Germany shuts its last nuclear plants. This removes {nuc['pre']['mean_nuclear_mw'] / 1000:.1f} GW of average baseload.",
        f"Negative-price hours rise from {nuc['pre']['negative_price_share_pct']:.2f}% of all hours before the exit to {nuc['post']['negative_price_share_pct']:.2f}% after it.",
        f"2025: mean {pm(y25['mean_price'])}, low {pm(y25['min_price'])}, high {pm(y25['max_price'])}.",
        "Solar growth drives the negative hours. Gas still sets the price in scarcity hours."], size=14)
    stats = [(f"{y19['negative_hours']} → {y25['negative_hours']} h", "hours below €0, 2019 vs 2025", VIOLET),
             (f"{y22['spike_hours_gt_200']:,} h", "hours above €200/MWh in 2022, the gas crisis", AMBER),
             (f"{y25['spike_hours_gt_200']} h", "hours above €200/MWh in 2025: spikes remain", CORAL)]
    for j, (v, lab, col) in enumerate(stats):
        x = 0.55 + j * 2.5
        rect(s, f"BG_ctxst{j}", x, 5.4, 2.4, 1.6, fill=SLATE_BG, line=GRID)
        text(s, f"ctxst{j}_v", x + 0.15, 5.5, 2.1, 0.5, [v], size=24, bold=True, color=col)
        text(s, f"ctxst{j}_l", x + 0.15, 6.05, 2.1, 0.85, [lab], size=13)
    footer(s, 5)
    notes.append("Seven years show several regimes: the 2022 gas crisis, the nuclear exit and fast solar growth. "
                 "Solar now pushes prices below zero on many spring and summer middays. The models must handle both extremes.")

    # 6 · Data hygiene ------------------------------------------------------------------------------------------
    s = new_slide(prs)
    fs = m["feature_selection"]
    header(s, "Data hygiene & market-coupling causality", "The pipeline fixes six data traps without look-ahead and tests every feature against noise")
    npct = [v for v in m["data"]["D3_ntc_null_pct"].values() if v > 0]
    rows = [("1", f"Neighbour prices and flows clear with DE ({n_cols} columns)", "Read only up to D-1 10:00"),
            ("2", f"One extra 2026 row ({m['data']['raw_rows']:,} raw rows)", f"Keep exactly {m['data']['clean_rows']:,} local hours"),
            ("3", f"Cross-border capacity (NTC) gaps of {min(npct):.0f}–{max(npct):.0f}% after flow-based coupling", "Add a regime flag, keep the rows"),
            ("4", "Gas and carbon prices missing on weekends", f"Carry forward; back-fill only the first {bf['gas_price_usd']} h of 2019"),
            ("5", f"{m['data']['D5_load_forecast_nulls']} missing TSO load forecasts", "Copy the same hour of the previous week"),
            ("6", "Nuclear exit on 15 Apr 2023", "Add a structural-break flag")]
    tbl = s.shapes.add_table(len(rows) + 1, 3, Inches(0.55), Inches(1.3), Inches(6.3), Inches(4.2)).table
    s.shapes[-1].name = "trap_table"
    for c, (h, wdt) in enumerate([("#", 0.45), ("Trap in the raw data", 3.35), ("Causal fix", 2.5)]):
        tbl.columns[c].width = Inches(wdt)
        tbl.cell(0, c).text = h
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
    text(s, "funnel_note", 0.55, 5.72, 6.3, 1.3, [
        f"A noise test keeps a feature only if it beats random noise columns: {fs['load']['n_selected_shadow']} of {fs['load']['n_candidates']} "
        f"demand and {fs['price']['n_selected_shadow']} of {fs['price']['n_candidates']} price features pass.",
        f"A walk-forward test then sets how many to keep: {fs['load']['final_k']} for demand, all {fs['price']['final_k']} for price."],
        size=13, bullets=True, space_after=6)
    picture(s, "fig06", 6, 7.1, 1.3, 5.7, 5.7)
    footer(s, 6)
    notes.append("The first trap breaks many day-ahead models. Neighbour prices clear in the same EUPHEMIA auction run as the German price. "
                 "A model that uses them at delivery time sees the future. The pipeline reads every realised value at 10:00 on D-1 or earlier.")

    # 7 · Physical drivers --------------------------------------------------------------------------------------
    s = new_slide(prs)
    e = m["econometrics"]
    header(s, "Physical market drivers", f"Residual load (demand minus wind and solar) moves with the price: Spearman ρ = {e['spearman_resload_price_2023_2025']:.2f}")
    picture(s, "fig02", 2, 0.55, 1.25, 6.1, 3.85)
    picture(s, "fig03", 3, 6.85, 1.25, 5.95, 3.85)
    raw, res = st["price_eur_mwh (raw)"], st["price_residual (7d anchor)"]
    stats = [(f"p = {raw['kpss_pvalue']:.2f}", "KPSS test (null: stationary). Raw price: null rejected, the level drifts", CORAL),
             (f"p = {res['kpss_pvalue']:.2f}", "KPSS test, price minus its 7-day average: null not rejected", EMERALD),
             (f"{y25['non_positive_hours']} h", "at or below €0 in 2025, mostly 10–16h from April to September", VIOLET)]
    for j, (v, lab, col) in enumerate(stats):
        x = 0.55 + j * 4.15
        rect(s, f"BG_stat{j}", x, 5.3, 3.9, 1.65, fill=SLATE_BG, line=GRID)
        text(s, f"stat{j}_v", x + 0.2, 5.42, 3.5, 0.65, [v], size=28, bold=True, color=col)
        text(s, f"stat{j}_l", x + 0.2, 6.1, 3.5, 0.75, [lab], size=13)
    footer(s, 7)
    notes.append("Residual load and price move together, with a rank correlation of 0.86. The merit order is the physical reason, "
                 "but the number is an association, not a causal estimate. Gas prices set the slope of the upper part of the curve. "
                 "The raw price is not stationary. The gap to its own 7-day average is stationary, so several models predict that gap.")

    # 8 · Methodology ---------------------------------------------------------------------------------------------
    s = new_slide(prs)
    header(s, "Methodology & validation", "Four model types per engine, a purged walk-forward test and four quarterly refits in 2025")
    eng = [("Engine 1 · Demand", "Spline Ridge, LightGBM, CatBoost and a 24-hour PyTorch net correct the TSO forecast. A rolling 60-day CQR calibrates the band.",
            "hourly load with a P10–P90 band", EMERALD),
           ("Engine 2 · Price", "The same four model types, in level and 7-day-anchored form. CQR calibrates the band. Isotonic models calibrate the flags.",
            "price band, P(≤ €0), P(> €150)", BLUE),
           ("Engine 3 · Optimiser", f"A HiGHS MILP schedules the battery: ±{asset['power_mw']:.0f} MW, {asset['capacity_mwh']:.0f} MWh, "
                                    f"{asset['roundtrip_eff']:.0%} round trip. A newsvendor rule sizes the hedge.", "battery schedule and bid volumes", AMBER),
           ("Engine 4 · Gemini copilot", "gemini-decision-1 scores the risk regime. gemini-4-hydrogen writes the JSON memo, with flash-lite as failover.",
            f"one memo a day, {n_checks} checks", VIOLET)]
    for j, (h, b, out, col) in enumerate(eng):
        x = 0.55 + j * 3.1
        rect(s, f"BG_eng{j}", x, 1.2, 2.9, 2.6, fill=SLATE_BG, line=GRID)
        oval(s, f"eng{j}_dot", x + 0.18, 1.42, 0.22, col)
        text(s, f"eng{j}_h", x + 0.48, 1.3, 2.32, 0.48, [h], size=14, bold=True, color=col)
        text(s, f"eng{j}_b", x + 0.2, 1.85, 2.55, 1.2, [b], size=13)
        text(s, f"eng{j}_out", x + 0.2, 3.1, 2.55, 0.62, [[("Output: ", {"bold": True, "color": col}), (out, {})]], size=13)
    text(s, "cv_title", 0.55, 4.0, 12.2, 0.4, ["Walk-forward test: train on all past data, skip 48 hours, then validate on the next block"], size=15, bold=True)
    fmt = lambda a: pd.Timestamp(a).strftime("%Y-%m")  # noqa: E731
    folds = [(f"Fold {i + 1}", f"{fmt(a)} → {fmt(b)}") for i, (a, b) in enumerate(CV_FOLDS)] + [("Test year", "4 refits: Jan, Apr, Jul, Oct")]
    for j, (f, rng) in enumerate(folds):
        yy = 4.5 + j * 0.4
        hold = j == len(folds) - 1
        tr_w = 7.1 if hold else 2.6 + j * 0.9
        vw = 1.6 if hold else 1.0
        text(s, f"fold{j}_lab", 0.55, yy, 1.0, 0.34, [f], size=12, bold=True)
        rect(s, f"fold{j}_train", 1.6, yy + 0.04, tr_w, 0.26, fill=ICE, rounded=False)
        if hold:   # one scored segment per quarterly refit
            for q in range(4):
                rect(s, f"fold{j}_val{q}", 1.6 + tr_w + 0.12 + q * 0.41, yy + 0.04, 0.36, 0.26, fill=CORAL, rounded=False)
        else:
            rect(s, f"fold{j}_val", 1.6 + tr_w + 0.12, yy + 0.04, vw, 0.26, fill=BLUE, rounded=False)
        text(s, f"fold{j}_rng", 1.6 + tr_w + vw + 0.25, yy, 2.2, 0.34, [rng], size=11, color=SLATE)
    footer(s, 8)
    notes.append(f"{len(CV_FOLDS)} folds cover the market after the nuclear exit. The folds choose the hyper-parameters, the blend weights "
                 "and the battery's price signal. No choice uses 2025. The 2025 forecasts come from four quarterly refits. "
                 f"Each refit also trains on the 2025 hours before its quarter ({seen_2025} hours), with a 48-hour gap. "
                 "The gap is set in local days, so it is 47 hours in UTC for the April refit.")

    # 9 · Engine 1 results ----------------------------------------------------------------------------------------
    s = new_slide(prs)
    header(s, "Engine 1 · Demand", f"Engine 1 cuts the ENTSO-E demand error by {k['demand_improvement_vs_entsoe_pct']:.1f}%; "
                                   f"its 80% band covers {k['demand_picp80_pct']:.1f}% of hours")
    picture(s, "fig07", 7, 0.55, 1.25, 7.4, 5.75)
    dmv = d["diebold_mariano"]["M4_vs_ENTSOE"]
    insight_card(s, "e1", 8.2, 1.2, 4.6, 5.85, "Why it wins", [
        f"MAE {k['demand_mae_mw']:,.0f} MW vs {k['entsoe_mae_mw']:,.0f} MW for ENTSO-E, over all {k['test_hours_2025']:,} hours of 2025.",
        f"A Diebold-Mariano test confirms the gain: DM\u00a0=\u00a0{num(dmv['dm_stat'])}, {P_SIG}.",
        "The model learns the TSO's hourly bias from data known by D-1 10:00.",
        f"Rolling CQR lifts band coverage from {100 * d['intervals_2025_uncalibrated']['picp_80']:.0f}% to {k['demand_picp80_pct']:.1f}%, with 0 quantile crossings.",
        f"With realistic forecast-weather noise, the MAE changes by only {pct(d['nwp_stress_test']['degradation_pct'], 2, True)}."], size=14)
    text(s, "fig07_read", 0.55, 5.3, 7.4, 1.7, [
        [("How to read Fig 7. ", {"bold": True}), ("(a) A shorter bar means a smaller error.", {})],
        "(b) The shaded fan is the 80% band; the black line is the actual load.",
        "(c) Dots on the diagonal mean that each quantile covers the share of hours it claims."], size=13, space_after=6)
    footer(s, 9)
    notes.append("The TSO forecast is good on average, but its bias changes by hour and season. The ensemble learns that bias "
                 "from data known at 10:00. It corrects the TSO's model. It does not replace it.")

    # 10 · Engine 2 & SHAP -----------------------------------------------------------------------------------------
    s = new_slide(prs)
    header(s, "Engine 2 · Price & SHAP", f"Engine 2 predicts the price within {pm(k['price_mae_eur'])} MAE and flags negative prices at {k['neg_price_roc_auc']:.3f} ROC-AUC")
    picture(s, "fig08", 8, 0.55, 1.25, 6.1, 3.9)
    picture(s, "fig12", 12, 6.85, 1.25, 5.95, 3.9)
    stats = [(pm(k["price_mae_eur"]), f"MAE. Naive forecast: {pm(k['naive_price_mae_eur'])}. Best single model: {pm(k['unanchored_price_mae_eur'])}.", BLUE),
             (f"{k['price_picp80_pct']:.1f}%", "of hours inside the 80% band after rolling CQR", EMERALD),
             (f"{k['spike_roc_auc']:.3f}", "ROC-AUC for spike hours above €150/MWh", CORAL)]
    for j, (v, lab, col) in enumerate(stats):
        x = 0.55 + j * 4.15
        rect(s, f"BG_pst{j}", x, 5.35, 3.9, 1.6, fill=SLATE_BG, line=GRID)
        text(s, f"pst{j}_v", x + 0.2, 5.45, 3.5, 0.6, [v], size=28, bold=True, color=col)
        text(s, f"pst{j}_l", x + 0.2, 6.1, 3.5, 0.75, [lab], size=13)
    footer(s, 10)
    dmu = p["diebold_mariano"]["M5_vs_Unanchored"]
    notes.append(f"The blend scores {pm(k['price_mae_eur'])} MAE against {pm(k['unanchored_price_mae_eur'])} for the best single model. "
                 f"That gap alone is not significant (DM p = {dmu['p_value']:.2f}). The blend still wins on every error measure "
                 "in both validation periods. The SHAP panel explains the blend itself, so each waterfall adds up to the price the desk sees.")

    # 11 · Engine 3 --------------------------------------------------------------------------------------------------
    s = new_slide(prs)
    header(s, "Engine 3 · Financial backtest", f"The battery earns {eur(p1['annual_gain_eur'])} on 2025 prices, {eur(p1['ml_uplift_vs_naive_eur'])} more than a D-7 price plan")
    picture(s, "fig10", 10, 0.55, 1.25, 6.1, 3.85)
    picture(s, "fig11", 11, 6.85, 1.25, 5.95, 3.85)
    pills = [("Pillar 1 · Battery arbitrage (buy low, sell high)",
              f"{eur(p1['annual_gain_eur'])} gross over {p1['equivalent_full_cycles']:.0f} full cycles. The forecasts add {eur(p1['ml_uplift_vs_naive_eur'])} "
              f"vs a plan on last week's prices (95% CI from {eur(p1['ml_uplift_bootstrap_ci95'][0])}). "
              f"At €{w10['wear_eur_mwh_per_leg']:.0f}/MWh wear the optimiser re-plans: {eur(w10['net_gain_eur'])} net, {w10['equivalent_full_cycles']:.0f} cycles.", EMERALD),
             ("Pillar 2 · Quantile hedge",
              f"Saves {eur(p2['annual_saving_eur'])} vs bidding the median forecast (95% CI {eur(p2['bootstrap_ci95'][0])} to {eur(p2['bootstrap_ci95'][1])}). "
              f"One τ fixed from 2024 gives {eur(p2['static_tau_saving_eur'])}; regime switching adds {eur(p2['dynamic_regime_uplift_eur'])}. "
              f"CVaR95 falls {p2['cvar95_reduction_pct']:.1f}%.", BLUE)]
    for j, (h, b, col) in enumerate(pills):
        x = 0.55 + j * 6.25
        rect(s, f"BG_pill{j}", x, 5.3, 6.0, 1.68, fill=SLATE_BG, line=GRID)
        text(s, f"pill{j}_h", x + 0.2, 5.36, 5.6, 0.4, [h], size=16, bold=True, color=col)
        text(s, f"pill{j}_b", x + 0.2, 5.8, 5.6, 1.12, [b], size=13)
    footer(s, 11)
    notes.append(f"Most of the battery value comes from the asset, not the model. A plan on last week's prices captures {p1['naive_oracle_capture_pct']:.0f}% "
                 f"of the perfect-foresight value. The forecasts lift that to {p1['oracle_capture_ratio_pct']:.0f}%. At a realistic wear cost "
                 "of €5 to €10/MWh per leg, the optimiser re-plans, cycles less and the net value falls. The gross and net figures are "
                 "therefore different schedules, not one schedule with a cost subtracted. The fixed τ of the hedge benchmark comes from "
                 f"2024 prices ({p2['static_tau']:.3f}), so it does not borrow the test year.")

    # 12 · Engine 4 Gemini -------------------------------------------------------------------------------------------
    s = new_slide(prs)
    header(s, "Engine 4 · Gemini copilot", f"Gemini writes the daily trader memo; {n_checks} checks test it before the desk sees it")
    flow = [("gemini-decision-1", "Scores the risk regime, the load shift and the tail risk."),
            ("gemini-4-hydrogen", "Writes a JSON memo for each block. Failover: gemini-3.5-flash-lite."),
            ("EPEX guardrails", f"Price in [{MINUS}€500, €4,000]/MWh. Hourly battery plan within ±{asset['power_mw']:.0f} MW, 0–{asset['capacity_mwh']:.0f} MWh. Figures traced to the inputs.")]
    for j, (h, b) in enumerate(flow):
        x = 0.55 + j * 2.5
        rect(s, f"BG_fl{j}", x, 1.2, 2.2, 1.55, fill=SLATE_BG, line=GRID)
        text(s, f"fl{j}_h", x + 0.12, 1.26, 1.96, 0.34, [h], size=13, bold=True, color=AMBER if j < 2 else EMERALD)
        text(s, f"fl{j}_b", x + 0.12, 1.62, 1.96, 1.08, [b], size=11)
        if j < 2:
            arrow(s, f"flarr{j}", x + 2.22, 1.82, 0.26, 0.3)
    picture(s, "fig13", 13, 0.55, 2.92, 7.4, 4.1)
    rows = []
    for key, lab in (("solar_negative_cliff", "Solar cliff"), ("winter_dunkelflaute_peak", "Dunkelflaute")):
        b = br[key]
        peak = max(b["memo"]["block_orders"], key=lambda o: (o["action"] == "BUY_UPPER_QUANTILE", abs(o["flex_dispatch_mw"])))
        if key == "solar_negative_cliff":
            peak = max(b["memo"]["block_orders"], key=lambda o: abs(o["flex_dispatch_mw"]))
        regime = REGIME_NAMES.get(b["risk_gate"]["desk_execution_regime"], b["risk_gate"]["desk_execution_regime"])
        rows.append([(f"{lab} · {b['packet']['delivery_date']}: ", {"bold": True}),
                     (f"{regime}, tail risk {b['risk_gate']['tail_risk_severity']:.1f}/3. Block {peak['block']}h: "
                      f"{ACTION_TEXT.get(peak['action'], peak['action'].replace('_', ' ').lower())}, {battery_move(peak['flex_dispatch_mw'])}, "
                      f"limit €{peak['limit_price_cap_eur_mwh']:,.0f}/MWh.", {})])
    used = sorted({b.get("reasoning_model_used") for b in br.values() if b.get("reasoning_model_used")})
    src = f"live Gemini ({', '.join(used)})" if cache.get("all_live") and used else "the rule-based fallback"
    rows.append([("Guardrails: ", {"bold": True}), (f"{n_pass}/{n_days} reference days pass all {n_checks} checks. Memos by {src}.", {})])
    rows.append([("Why the scarcity-cap check: ", {"bold": True}), ("a buy order capped at the P90 price fails when prices spike. "
                                                                    "The book is then short at the imbalance price.", {})])
    rect(s, "BG_orders", 8.2, 1.2, 4.6, 5.85, fill=SLATE_BG, line=GRID)
    text(s, "orders_title", 8.4, 1.32, 4.2, 0.4, ["Orders on the two extreme days"], size=15, bold=True)
    text(s, "orders_body", 8.4, 1.85, 4.2, 5.05, rows, size=14, space_after=14)
    footer(s, 12)
    notes.append("On a scarcity day, the hedge for firm load goes in at the €4,000/MWh price ceiling. A buy order capped at the P90 forecast "
                 "fails exactly when prices spike. The book is then short at the imbalance price. A guardrail rejects any memo that does that. "
                 "The battery values per block are averages for reading. The battery executes the hourly plan, and the checks test that plan hour by hour. "
                 "A last check traces every figure in the memo to the inputs. It proves that the figure exists, not that the sentence uses it correctly.")

    # 13 · Error analysis & production --------------------------------------------------------------------------------
    s = new_slide(prs)
    header(s, "Error analysis & production", "Errors cluster in autumn and winter evening ramps; a cloud pilot is the proposed next step")
    picture(s, "fig14", 14, 0.55, 1.25, 7.4, 3.0)
    gcp = ["BigQuery", "Cloud Run 10:45", "Gemini API", "Drift / PICP", "Desk BI 11:05"]
    for j, st_ in enumerate(gcp):
        x = 0.55 + j * 1.55
        rect(s, f"BG_gcp{j}", x, 4.75, 1.2, 0.85, fill=(NAVY if j % 2 == 0 else BLUE))
        text(s, f"gcp{j}_t", x + 0.04, 4.8, 1.12, 0.75, [st_], size=12, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        if j < len(gcp) - 1:
            arrow(s, f"gcparr{j}", x + 1.24, 5.04, 0.27, 0.27, fill=SLATE)
    text(s, "gcp_note", 0.55, 5.8, 7.4, 1.2, ["Proposed design, not yet built: a scheduler starts the run at 10:45 CET, and bids reach the desk at 11:05 CET. "
                                              "The pipeline refits when band coverage leaves [75%, 85%] or the weekly MAE drifts by more than 15%."], size=13)
    insight_card(s, "e11", 8.2, 1.2, 4.6, 5.85, "Stress tests", [
        f"Demand MAE changes by {pct(d['nwp_stress_test']['degradation_pct'], 2, True)} with simulated forecast-weather noise.",
        f"Price MAE changes by {pct(p['nwp_stress_test']['degradation_pct'], 2, True)} with the same simulated noise.",
        f"Price MAE is {pm(p['regime_mae_2025']['non_positive_hours'], 1)} on hours at or below €0 and {pm(p['regime_mae_2025']['spike_hours_gt150'], 1)} on spike hours.",
        "A pilot would run the backtest code, so no rewrite step can add leakage."], size=14)
    footer(s, 13)
    notes.append("The largest errors sit in the evening ramp, when solar output falls and gas must follow. Autumn scarcity spikes add more. "
                 "The conformal bands are widest in those hours, and the hedge uses that.")

    # 14 · Roadmap ----------------------------------------------------------------------------------------------------
    s = new_slide(prs, dark=True)
    header(s, "Strategic roadmap", "Three takeaways and a 90-day plan to put the copilot on the trading desk", dark=True)
    take = [("Forecast edge", f"{dem_err} error vs ENTSO-E. {pm(k['price_mae_eur'])} price MAE. "
                              f"Band coverage: {k['demand_picp80_pct']:.1f}% (demand) and {k['price_picp80_pct']:.1f}% (price)."),
            ("Value in euros", f"{eur(k['combined_annual_eur'])} of 2025 value, {eur(net_lo)} to {eur(net_hi)} after wear. "
                               f"Battery +{eur(alpha_bat)} vs a D-7 plan; hedge +{eur(alpha_hedge)} vs a P50 bid."),
            ("Checked memos", f"All {n_days} reference memos pass {n_checks} checks: EPEX limits, the hourly battery plan and figures traced to the inputs.")]
    for j, (h, b) in enumerate(take):
        x = 0.55 + j * 4.15
        rect(s, f"BG_take{j}", x, 1.3, 3.9, 2.3, fill="1E293B")
        text(s, f"take{j}_h", x + 0.2, 1.42, 3.5, 0.45, [h], size=18, bold=True, color="34D399")
        text(s, f"take{j}_b", x + 0.2, 1.95, 3.5, 1.5, [b], size=14, color=WHITE)
    road = [("Days 1–30", "Re-optimise the battery in the intraday market (SIDC/XBID)."),
            ("Days 31–60", "Send EPEX multi-step bid curves built from the full quantile fan."),
            ("Days 61–90", "Add ECMWF 50-member weather ensembles to the quantile forecasts.")]
    for j, (h, b) in enumerate(road):
        x = 0.55 + j * 4.15
        text(s, f"road{j}_h", x, 4.0, 3.9, 0.45, [h], size=16, bold=True, color="FCD34D")
        text(s, f"road{j}_b", x, 4.5, 3.9, 1.2, [b], size=14, color=WHITE)
    text(s, "close", 0.55, 5.85, 12.2, 1.1, ["Ask: approve a 90-day shadow pilot. Continue while the 80% bands cover 75–85% of hours "
                                              "and the battery beats the D-7 plan. Stop after two weeks outside these limits."], size=18, bold=True, color=WHITE)
    footer(s, 14, dark=True)
    notes.append("The pilot starts in shadow mode. The copilot proposes, the desk decides, and every week we compare both against the settled prices.")

    for slide, n in zip(prs.slides, notes):
        slide.notes_slide.notes_text_frame.text = n
    return prs


def main() -> None:
    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    cache = json.loads(GEMINI_CACHE_PATH.read_text(encoding="utf-8"))
    prs = build(m, cache)
    assert len(prs.slides) == N_SLIDES
    pairs = v1.assert_no_shape_overlaps(prs)
    v1.assert_text_fits(prs)
    frames = assert_text_fits_metrics(prs)
    style = lint_style(prs)
    DELIVERABLES_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT, FINAL_COPY)
    metric_msg = f"{frames} text frames fit at real Calibri widths" if frames is not None else "glyph-metric check skipped"
    print(f"Saved {OUT.name} and {FINAL_DIR.name}/{FINAL_COPY.name}: {N_SLIDES} slides, {pairs:,} shape pairs checked, "
          f"0 overlaps, 0 estimated text overflows, {metric_msg}, {style['sentences']} sentences "
          f"(longest {style['longest']} words), 0 banned words, 0 em dashes")


if __name__ == "__main__":
    main()
