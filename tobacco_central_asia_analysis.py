"""Evidence-led analysis and replacement slides for the Central Asia tobacco project.

Run from the project root with the existing environment:
    python tobacco_central_asia_analysis.py

Reads the saved World Bank WDI/WHO prevalence extract, writes auditable tables and
figures, and replaces PDF pages 13–21 while preserving the original first 12 pages.
Requires pandas, matplotlib, and Poppler's pdfseparate/pdfunite commands.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "tobacco_central_asia_outputs"
DATA_FILE = OUT / "central_asia_tobacco_prevalence_wdi.csv"
DECK_FILE = ROOT / "tobacco-use-in-central-asia.pdf"
ORIGINAL_FILE = ROOT / "tobacco-use-in-central-asia_original.pdf"
SECTION_FILE = OUT / "revised_analysis_slides_13-21.pdf"

COUNTRY_ORDER = ["KAZ", "KGZ", "UZB", "TKM", "TJK"]
COUNTRY_NAMES = {
    "KAZ": "Kazakhstan",
    "KGZ": "Kyrgyz Republic",
    "UZB": "Uzbekistan",
    "TKM": "Turkmenistan",
    "TJK": "Tajikistan",
}
COUNTRY_COLORS = {
    "KAZ": "#2563EB",
    "KGZ": "#0F766E",
    "UZB": "#D97706",
    "TKM": "#7C3AED",
    "TJK": "#64748B",
}
SEX_CODES = {
    "SH.PRV.SMOK": "Total",
    "SH.PRV.SMOK.MA": "Male",
    "SH.PRV.SMOK.FE": "Female",
}
NAVY = "#10243A"
INK = "#172B3A"
MUTED = "#607487"
PAPER = "#F7F9FC"
WHITE = "#FFFFFF"
TEAL = "#0F766E"
AMBER = "#D97706"
RED = "#B42318"

# Original source slides are 2560 x 1440 points (16:9); keep that size.
SLIDE_SIZE = (2560 / 72, 1440 / 72)


def load_data() -> pd.DataFrame:
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Missing {DATA_FILE}. Run the WDI data-download cell in the notebook first."
        )
    df = pd.read_csv(DATA_FILE)
    required = {"country_code", "year", "indicator_code", "value_pct"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {sorted(missing)}")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["value_pct"] = pd.to_numeric(df["value_pct"], errors="coerce")
    df = df[df["country_code"].isin(COUNTRY_ORDER)].copy()
    df["country"] = df["country_code"].map(COUNTRY_NAMES)
    invalid = df["value_pct"].dropna().pipe(lambda x: (x < 0) | (x > 100)).any()
    if invalid:
        raise ValueError("Prevalence values must be percentages between 0 and 100.")
    duplicate_keys = ["country_code", "year", "indicator_code"]
    if df.duplicated(duplicate_keys).any():
        raise ValueError("Duplicate country-year-indicator rows found in input data.")
    df["year"] = df["year"].astype("Int64")
    return df.sort_values(["indicator_code", "country_code", "year"])


def slide_base(pdf: PdfPages, number: int, section: str, title: str, subtitle: str = ""):
    fig = plt.figure(figsize=SLIDE_SIZE, facecolor=PAPER)
    fig.text(0.055, 0.942, section.upper(), color=TEAL, fontsize=25, weight="bold")
    fig.text(0.055, 0.875, title, color=NAVY, fontsize=60, weight="bold")
    if subtitle:
        fig.text(0.057, 0.817, subtitle, color=MUTED, fontsize=29)
    fig.text(0.055, 0.035, "CENTRAL ASIA  /  WHO–WORLD BANK WDI  /  15+ PREVALENCE", color=MUTED, fontsize=20)
    fig.text(0.945, 0.035, f"{number:02d}  /  21", color=MUTED, fontsize=20, ha="right")
    return fig


def add_source(fig, text: str):
    fig.text(0.055, 0.072, text, color=MUTED, fontsize=18)


def finish_slide(pdf: PdfPages, fig):
    pdf.savefig(fig, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_tables(df: pd.DataFrame):
    observed = df.dropna(subset=["year", "value_pct"]).copy()
    observed["year"] = observed["year"].astype(int)
    total = observed[observed["indicator_code"] == "SH.PRV.SMOK"].copy()
    rows = []
    for code in COUNTRY_ORDER:
        cdata = total[total["country_code"] == code].sort_values("year")
        latest = cdata.iloc[-1] if not cdata.empty else None
        baseline = cdata[cdata["year"] == 2000]
        base_value = float(baseline.iloc[0]["value_pct"]) if not baseline.empty else np.nan
        current_value = float(latest["value_pct"]) if latest is not None else np.nan
        rows.append({
            "country_code": code,
            "country": COUNTRY_NAMES[code],
            "latest_year": int(latest["year"]) if latest is not None else np.nan,
            "latest_total_pct": current_value,
            "baseline_2000_pct": base_value,
            "change_pp_2000_to_latest": current_value - base_value if pd.notna(current_value) and pd.notna(base_value) else np.nan,
            "relative_change_pct": 100 * (current_value / base_value - 1) if pd.notna(current_value) and pd.notna(base_value) else np.nan,
            "total_observations": int(len(cdata)),
        })
    summary = pd.DataFrame(rows)

    sex_rows = []
    for code in COUNTRY_ORDER:
        row: dict[str, str | int | float] = {"country_code": code, "country": COUNTRY_NAMES[code]}
        for indicator, label in SEX_CODES.items():
            vals = observed[(observed["country_code"] == code) &
                            (observed["indicator_code"] == indicator)]
            if vals.empty:
                row[f"{label.lower()}_year"] = np.nan
                row[f"{label.lower()}_pct"] = np.nan
            else:
                latest = vals.sort_values("year").iloc[-1]
                row[f"{label.lower()}_year"] = int(latest["year"])
                row[f"{label.lower()}_pct"] = float(latest["value_pct"])
        row["male_female_gap_pp"] = (
            float(row["male_pct"]) - float(row["female_pct"])
            if pd.notna(row["male_pct"]) and pd.notna(row["female_pct"])
            else np.nan
        )
        sex_rows.append(row)
    sex_summary = pd.DataFrame(sex_rows)

    coverage_rows = []
    for (code, indicator), group in df.groupby(["country_code", "indicator_code"]):
        coverage_rows.append({
            "country_code": code,
            "country": COUNTRY_NAMES[code],
            "indicator_code": indicator,
            "observed_years": int(group["value_pct"].count()),
            "requested_years": int(group["year"].nunique()),
            "missing_pct": float(100 * group["value_pct"].isna().mean()),
            "first_observed_year": int(group.loc[group["value_pct"].notna(), "year"].min()) if group["value_pct"].notna().any() else np.nan,
            "last_observed_year": int(group.loc[group["value_pct"].notna(), "year"].max()) if group["value_pct"].notna().any() else np.nan,
        })
    coverage = pd.DataFrame(coverage_rows)
    return observed, total, summary, sex_summary, coverage


def make_figures(df, observed, total, summary, sex_summary, coverage):
    # Figure assets for review / reuse, in addition to the deck.
    years = np.arange(2000, 2026)
    country_values = {code: [] for code in COUNTRY_ORDER}
    for code in COUNTRY_ORDER:
        series = total[total["country_code"] == code].set_index("year")["value_pct"]
        country_values[code] = [series.get(y, np.nan) for y in years]

    fig, ax = plt.subplots(figsize=(13, 6.8), facecolor="white")
    for code in COUNTRY_ORDER:
        vals = np.array(country_values[code], dtype=float)
        ax.plot(years, vals, marker="o", markersize=5, linewidth=2.2,
                linestyle=(0, (4, 3)), color=COUNTRY_COLORS[code], label=COUNTRY_NAMES[code])
    ax.set(title="Any tobacco use prevalence, adults 15+ (reported years only)",
           xlabel="Year", ylabel="Age-standardized prevalence (%)")
    ax.grid(axis="y", color="#D9E2EC", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "tobacco_prevalence_trends.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    latest = summary.dropna(subset=["latest_total_pct"]).sort_values("latest_total_pct")
    fig, ax = plt.subplots(figsize=(11, 6.2), facecolor="white")
    bars = ax.barh(latest["country"], latest["latest_total_pct"],
                   color=[COUNTRY_COLORS[c] for c in latest["country_code"]], height=0.62)
    ax.bar_label(bars, fmt="%.1f%%", padding=8, fontsize=11, color=INK)
    ax.set(xlim=(0, max(25, latest["latest_total_pct"].max() * 1.25)),
           xlabel="Prevalence (%)", title="Latest available total estimate by country")
    ax.grid(axis="x", color="#D9E2EC", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "latest_country_prevalence.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    common = sex_summary.dropna(subset=["male_pct", "female_pct"])
    fig, ax = plt.subplots(figsize=(12, 6.5), facecolor="white")
    ypos = np.arange(len(common))
    h = 0.34
    ax.barh(ypos - h / 2, common["male_pct"], h, color="#2563EB", label="Male")
    ax.barh(ypos + h / 2, common["female_pct"], h, color="#D97706", label="Female")
    ax.set_yticks(ypos, common["country"])
    ax.invert_yaxis()
    ax.set(xlim=(0, 47), xlabel="Prevalence (%)", title="Sex-stratified latest estimates (2024)")
    ax.legend(frameon=False, ncol=2)
    ax.grid(axis="x", color="#D9E2EC", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "sex_stratified_prevalence_2024.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Coverage matrix: missing years remain missing, never interpolated.
    matrix = np.zeros((len(COUNTRY_ORDER), len(years)), dtype=float)
    for i, code in enumerate(COUNTRY_ORDER):
        series = total[total["country_code"] == code].set_index("year")["value_pct"]
        matrix[i] = [1.0 if pd.notna(series.get(y, np.nan)) else 0.0 for y in years]
    fig, ax = plt.subplots(figsize=(14, 3.5), facecolor="white")
    ax.imshow(matrix, aspect="auto", cmap=ListedColormap(["#E8EDF3", TEAL]), vmin=0, vmax=1)
    ax.set_yticks(range(len(COUNTRY_ORDER)), [COUNTRY_NAMES[c] for c in COUNTRY_ORDER])
    ax.set_xticks(np.arange(0, len(years), 2), years[::2])
    ax.set_title("Observed data coverage — total prevalence series (teal = value reported)")
    ax.set_xlabel("Year")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "prevalence_data_coverage.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_slides(observed, total, summary, sex_summary, coverage):
    with PdfPages(SECTION_FILE) as pdf:
        # 13 — executive findings
        fig = slide_base(pdf, 13, "Results review", "Four findings from the available data",
                         "The most defensible story is a long-run decline—not a causal explanation.")
        facts = [
            ("4 / 4", "countries with comparable\n2000 and 2024 estimates", TEAL),
            ("−9 to −14 pp", "change in total prevalence\nfrom 2000 to 2024", "#2563EB"),
            ("5.4–22.2%", "range across four reported\n2024 country estimates", AMBER),
        ]
        for i, (metric, label, color) in enumerate(facts):
            x = 0.06 + i * 0.30
            fig.text(x, 0.64, metric, fontsize=54, color=color, weight="bold",
                     bbox={"boxstyle": "round,pad=0.45", "facecolor": WHITE, "edgecolor": "#D9E2EC"})
            fig.text(x + 0.01, 0.48, label, fontsize=31, color=INK, linespacing=1.35)
        fig.text(0.06, 0.27,
                 "Tajikistan has no available estimate in this extract; it is not a zero and is not ranked.",
                 fontsize=29, color=RED, weight="bold")
        add_source(fig, "Source: WDI indicators SH.PRV.SMOK and WHO metadata; 2024 is the latest observed year here.")
        finish_slide(pdf, fig)

        # 14 — measure and coverage
        fig = slide_base(pdf, 14, "Data & measure", "What this measure does—and does not—say",
                         "Definition first: this is broader than cigarette smoking.")
        bullets = [
            ("OUTCOME", "Current use of any tobacco product, smoked and/or smokeless; adults 15+; age-standardized."),
            ("SOURCE", "World Bank WDI, sourced from WHO GHO: total, male, and female series."),
            ("COVERAGE", "Four countries have 9 observed total estimates each (2000–2024); Tajikistan has none."),
            ("SPARSITY", "Annual rows are mostly blank; reported years are 2000, 2005, 2007, 2010, 2015, 2020, 2022–24."),
        ]
        for i, (tag, text) in enumerate(bullets):
            y = 0.68 - i * 0.125
            fig.text(0.07, y, tag, color=TEAL, fontsize=25, weight="bold")
            fig.text(0.24, y, text, color=INK, fontsize=28, wrap=True)
        fig.text(0.07, 0.12, "Missing year ≠ no tobacco use. No interpolation or imputation was used.",
                 fontsize=27, color=RED, weight="bold")
        add_source(fig, "WDI codes: SH.PRV.SMOK (total), SH.PRV.SMOK.MA (male), SH.PRV.SMOK.FE (female).")
        finish_slide(pdf, fig)

        # 15 — 2024 ranking
        fig = slide_base(pdf, 15, "Country comparison", "Latest total prevalence: 2024",
                         "Age-standardized current use of any tobacco product, adults 15+ (%)")
        ax = fig.add_axes((0.17, 0.20, 0.68, 0.52))
        latest = summary.dropna(subset=["latest_total_pct"]).sort_values("latest_total_pct")
        y = np.arange(len(latest))
        bars = ax.barh(y, latest["latest_total_pct"], height=0.58,
                       color=[COUNTRY_COLORS[c] for c in latest["country_code"]])
        ax.set_yticks(y, latest["country"], fontsize=30, color=INK)
        ax.set_xlim(0, 27)
        ax.set_xticks(np.arange(0, 26, 5))
        ax.tick_params(axis="x", labelsize=22)
        ax.set_xlabel("Prevalence (%)", fontsize=26, color=MUTED)
        ax.grid(axis="x", color="#D9E2EC", linewidth=1)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", colors=MUTED)
        ax.bar_label(bars, labels=[f"{v:.1f}%" for v in latest["latest_total_pct"]],
                     padding=13, fontsize=28, color=INK, weight="bold")
        fig.text(0.17, 0.125, "Tajikistan: no estimate in the extract — intentionally omitted, not ranked.",
                 fontsize=23, color=RED, weight="bold")
        add_source(fig, "Latest observed country-year = 2024 for all four countries shown.")
        finish_slide(pdf, fig)

        # 16 — longitudinal trend
        fig = slide_base(pdf, 16, "Change over time", "Prevalence fell in all four observed countries",
                         "Dots are observed estimates; dashed segments only guide the eye between reported years.")
        ax = fig.add_axes((0.12, 0.20, 0.73, 0.52))
        for code in COUNTRY_ORDER:
            vals = total[total["country_code"] == code].sort_values("year")
            if vals.empty:
                continue
            ax.plot(vals["year"], vals["value_pct"], color=COUNTRY_COLORS[code],
                    marker="o", markersize=11, linewidth=4, linestyle=(0, (5, 4)),
                    label=COUNTRY_NAMES[code])
            first, last = vals.iloc[0], vals.iloc[-1]
            ax.annotate(f"{last['value_pct']:.1f}%", (last["year"], last["value_pct"]),
                        xytext=(12, 0), textcoords="offset points", fontsize=22,
                        color=COUNTRY_COLORS[code], weight="bold", va="center")
        ax.set_xlim(1999, 2027)
        ax.set_ylim(0, 40)
        ax.set_xticks([2000, 2005, 2010, 2015, 2020, 2024])
        ax.set_yticks(np.arange(0, 41, 10))
        ax.tick_params(axis="both", labelsize=22)
        ax.set_ylabel("Prevalence (%)", fontsize=25, color=MUTED)
        ax.grid(color="#D9E2EC", linewidth=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, ncol=4, fontsize=22, loc="upper right")
        fig.text(0.13, 0.12, "2000 → 2024: Kazakhstan −14.0 pp  |  Kyrgyz Republic −11.2 pp  |  Uzbekistan −12.6 pp  |  Turkmenistan −9.0 pp",
                 fontsize=21, color=INK, weight="bold")
        add_source(fig, "Reported years only; line segments do not represent annual estimates or a fitted model.")
        finish_slide(pdf, fig)

        # 17 — sex stratification
        fig = slide_base(pdf, 17, "Inequality lens", "Male prevalence is higher in each 2024 comparison",
                         "Total, male, and female estimates describe population averages—not individual risk.")
        common = sex_summary.dropna(subset=["male_pct", "female_pct"]).sort_values("male_pct")
        ax = fig.add_axes((0.18, 0.22, 0.66, 0.50))
        ypos = np.arange(len(common))
        h = 0.32
        ax.barh(ypos - h/2, common["male_pct"], h, color="#2563EB", label="Male")
        ax.barh(ypos + h/2, common["female_pct"], h, color=AMBER, label="Female")
        ax.set_yticks(ypos, common["country"], fontsize=29, color=INK)
        ax.invert_yaxis()
        ax.set_xlim(0, 48)
        ax.set_xticks(np.arange(0, 49, 10))
        ax.tick_params(axis="x", labelsize=21)
        ax.set_xlabel("Prevalence (%)", fontsize=25, color=MUTED)
        ax.grid(axis="x", color="#D9E2EC", linewidth=1)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.legend(frameon=False, ncol=2, fontsize=24, loc="lower right")
        fig.text(0.18, 0.13,
                 "Male–female gaps: Kazakhstan 28.6 pp  |  Kyrgyz Republic 38.0 pp  |  Uzbekistan 30.6 pp  |  Turkmenistan 9.8 pp",
                 fontsize=22, color=INK, weight="bold")
        add_source(fig, "2024 values; Tajikistan has no sex-stratified estimate in this extract.")
        finish_slide(pdf, fig)

        # 18 — coverage review
        fig = slide_base(pdf, 18, "Evidence quality", "A sparse time series limits what we can claim",
                         "The apparent yearly grid in the download is not yearly evidence.")
        ax = fig.add_axes((0.12, 0.25, 0.77, 0.42))
        years = np.arange(2000, 2026)
        matrix = np.zeros((len(COUNTRY_ORDER), len(years)))
        for i, code in enumerate(COUNTRY_ORDER):
            series = total[total["country_code"] == code].set_index("year")["value_pct"]
            matrix[i] = [1 if pd.notna(series.get(year, np.nan)) else 0 for year in years]
        ax.imshow(matrix, aspect="auto", cmap=ListedColormap(["#E5EAF0", TEAL]), vmin=0, vmax=1)
        ax.set_yticks(np.arange(len(COUNTRY_ORDER)), [COUNTRY_NAMES[c] for c in COUNTRY_ORDER], fontsize=23)
        ax.set_xticks(np.arange(0, len(years), 2), years[::2], fontsize=19)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.text(0.12, 0.16, "9 observed total values per country over 26 requested years; no 2025 values.",
                 fontsize=24, color=INK, weight="bold")
        fig.text(0.12, 0.115, "Sparse points argue against annual trend claims, high-capacity ML, or confident forecasts.",
                 fontsize=23, color=RED, weight="bold")
        add_source(fig, "Teal = observed estimate. Gray = missing. No blanks filled.")
        finish_slide(pdf, fig)

        # 19 — reasons audit
        fig = slide_base(pdf, 19, "Finding the reason", "What explains country differences? Not this dataset alone.",
                         "The available prevalence series measures outcomes, not causes.")
        columns = [
            (0.07, "OBSERVED", TEAL, ["Four countries declined", "Male prevalence exceeds female", "2024 levels differ widely"]),
            (0.38, "NOT MEASURED HERE", RED, ["Tobacco tax / retail price", "Policy coverage / enforcement", "Marketing, access, cessation", "Social norms / product mix"]),
            (0.70, "NEXT TEST", "#2563EB", ["Add policy and price timelines", "Align by country and year", "Use lagged, comparable measures", "Test alternatives; report uncertainty"]),
        ]
        for x, heading, color, items in columns:
            fig.text(x, 0.69, heading, color=color, fontsize=25, weight="bold")
            for j, item in enumerate(items):
                fig.text(x, 0.57 - j * 0.10, "•  " + item, color=INK, fontsize=25)
        fig.text(0.07, 0.13,
                 "These are research hypotheses, not findings. A cross-country association would still not prove causation.",
                 fontsize=24, color=RED, weight="bold")
        add_source(fig, "Required next data: tax/price affordability, policy implementation, exposure, cessation and survey metadata.")
        finish_slide(pdf, fig)

        # 20 — methodological review
        fig = slide_base(pdf, 20, "Method review", "Keep the conclusion proportional to the evidence",
                         "A simple, transparent descriptive analysis is stronger than an unstable forecast.")
        checks = [
            ("KEEP", "Use harmonized WDI/WHO prevalence definitions; show missingness; compare like with like."),
            ("AVOID", "Do not call this cigarette-only smoking; do not treat blanks as zero or interpolate them."),
            ("DEFER", "No Random Forest / XGBoost / SHAP: only 9 observed total estimates per country and sparse years."),
            ("LIMIT", "Country-level patterns cannot explain individual behavior or establish policy effects."),
        ]
        for i, (tag, text) in enumerate(checks):
            y = 0.68 - i * 0.135
            color = TEAL if tag == "KEEP" else (RED if tag in {"AVOID", "LIMIT"} else AMBER)
            fig.text(0.08, y, tag, color=color, fontsize=28, weight="bold")
            fig.text(0.25, y, text, color=INK, fontsize=27, wrap=True)
        fig.text(0.08, 0.12, "No forecasting model is reported; forecast performance would not be credible with this panel.",
                 fontsize=23, color=RED, weight="bold")
        add_source(fig, "Validation recommendation if more data become available: temporal holdout + persistence baseline.")
        finish_slide(pdf, fig)

        # 21 — conclusion and next steps
        fig = slide_base(pdf, 21, "Conclusion", "Prevalence declined; the drivers remain an open question",
                         "A useful regional baseline—and a clear agenda for the next analysis.")
        fig.text(0.08, 0.65, "1", color=TEAL, fontsize=45, weight="bold")
        fig.text(0.15, 0.65, "All four countries with observations show lower total prevalence in 2024 than in 2000.",
                 color=INK, fontsize=29)
        fig.text(0.08, 0.51, "2", color=TEAL, fontsize=45, weight="bold")
        fig.text(0.15, 0.51, "Sex differences are pronounced; country estimates are not causal explanations.",
                 color=INK, fontsize=29)
        fig.text(0.08, 0.37, "3", color=TEAL, fontsize=45, weight="bold")
        fig.text(0.15, 0.37, "Next: add policy, price, and exposure data; improve Tajikistan coverage; re-check metadata.",
                 color=INK, fontsize=29)
        fig.text(0.08, 0.20,
                 "Source: World Bank World Development Indicators (SH.PRV.SMOK series, sourced from WHO GHO).",
                 color=MUTED, fontsize=22)
        fig.text(0.08, 0.15,
                 "Definition: current use of any tobacco product, adults 15+, age-standardized. Data vintage should be re-checked before publication.",
                 color=MUTED, fontsize=21)
        finish_slide(pdf, fig)


def write_review_outputs(observed, total, summary, sex_summary, coverage):
    OUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT / "country_prevalence_change_summary.csv", index=False)
    sex_summary.to_csv(OUT / "latest_sex_gap_summary.csv", index=False)
    coverage.to_csv(OUT / "prevalence_coverage_summary.csv", index=False)

    total_2024 = summary.dropna(subset=["latest_total_pct"])
    report = [
        "# Central Asia tobacco-use analysis — review notes",
        "",
        "## Main descriptive findings",
        "- The WDI/WHO age-standardized current use prevalence series covers any tobacco product among adults aged 15+; it is not cigarette-only smoking.",
        "- Four countries have comparable observed total estimates for both 2000 and 2024; all four declined over that span.",
        "- 2024 total prevalence: " + "; ".join(f"{r.country}: {r.latest_total_pct:.1f}%" for r in total_2024.itertuples()) + ".",
        "- Tajikistan is missing from the tobacco series in this extract; no estimate is imputed.",
        "- The male estimate exceeds the female estimate in each of the four countries with 2024 sex-stratified data.",
        "",
        "## Interpretation and limitations",
        "- The source provides only nine observed total values per available country from 2000–2024, not an annual series. Blank years and 2025 are missing, not zero.",
        "- These data describe population-level estimates. They cannot identify individual-level determinants, subnational variation, or causal policy effects.",
        "- Tax/price affordability, policy implementation, marketing exposure, cessation access and social norms are plausible topics for future testing, not causes established by this analysis.",
        "- No machine-learning forecast is reported: the sparse panel is too small for defensible high-capacity models or SHAP interpretation.",
        "",
        "## Reproducibility",
        "Input: tobacco_central_asia_outputs/central_asia_tobacco_prevalence_wdi.csv.",
        "Generated tables: country_prevalence_change_summary.csv, latest_sex_gap_summary.csv, prevalence_coverage_summary.csv.",
        "Figures: tobacco_prevalence_trends.png, latest_country_prevalence.png, sex_stratified_prevalence_2024.png, prevalence_data_coverage.png.",
        "Slide pages 13–21 are generated in revised_analysis_slides_13-21.pdf and assembled into the presentation while preserving original pages 1–12.",
        "",
        "## Source review required before publication",
        "Recheck the WDI indicator metadata, 2024 values, age-standardization, estimation method, and current data vintage. Cite the World Bank WDI indicator page and WHO GHO source explicitly.",
    ]
    (OUT / "analysis_review_notes.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    manifest_path = OUT / "reproducibility_manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
    else:
        manifest = {}
    manifest["analysis_target"] = "SH.PRV.SMOK"
    manifest["analysis_definition"] = "Age-standardized current use of any tobacco product, adults 15+; sourced from WHO GHO via World Bank WDI."
    manifest["analysis_data_file"] = str(DATA_FILE.relative_to(ROOT))
    manifest["analysis_observed_total_values"] = int(len(total.dropna(subset=["value_pct"])))
    manifest["analysis_note"] = "Descriptive evidence only; missing values are not imputed; reasons and causal effects are not identified."
    manifest["analysis_generated_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def assemble_deck():
    required = ("pdfseparate", "pdfunite")
    missing = [command for command in required if shutil.which(command) is None]
    if missing:
        raise RuntimeError(f"Missing Poppler commands: {', '.join(missing)}")
    if not DECK_FILE.exists() and not ORIGINAL_FILE.exists():
        raise FileNotFoundError(f"Presentation not found: {DECK_FILE}")
    if not ORIGINAL_FILE.exists():
        shutil.copy2(DECK_FILE, ORIGINAL_FILE)
    source = ORIGINAL_FILE
    with tempfile.TemporaryDirectory(prefix="central-asia-slides-") as tmp:
        tmp_path = Path(tmp)
        prefix = tmp_path / "original-%d.pdf"
        subprocess.run([
            "pdfseparate", "-f", "1", "-l", "12", str(source), str(prefix)
        ], check=True, capture_output=True, text=True)
        first_pages = [tmp_path / f"original-{i}.pdf" for i in range(1, 13)]
        missing_pages = [p.name for p in first_pages if not p.exists()]
        if missing_pages:
            raise RuntimeError(f"Could not extract original pages 1–12: {missing_pages}")
        assembled = tmp_path / "revised-full-deck.pdf"
        subprocess.run([
            "pdfunite", *map(str, first_pages), str(SECTION_FILE), str(assembled)
        ], check=True, capture_output=True, text=True)
        shutil.copy2(assembled, DECK_FILE.with_suffix(".revised.tmp.pdf"))
    DECK_FILE.with_suffix(".revised.tmp.pdf").replace(DECK_FILE)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_data()
    observed, total, summary, sex_summary, coverage = make_tables(df)
    if total.empty:
        raise ValueError("The CSV contains no total-prevalence records (SH.PRV.SMOK).")
    make_figures(df, observed, total, summary, sex_summary, coverage)
    make_slides(observed, total, summary, sex_summary, coverage)
    write_review_outputs(observed, total, summary, sex_summary, coverage)
    assemble_deck()
    print(f"Analysis complete. Revised presentation: {DECK_FILE}")
    print(f"Original presentation preserved at: {ORIGINAL_FILE}")
    print(f"Analysis outputs: {OUT}")


if __name__ == "__main__":
    main()

