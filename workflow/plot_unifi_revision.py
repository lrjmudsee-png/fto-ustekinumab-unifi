"""Create the main and supplementary figures for the UNIFI revision."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import NullLocator, PercentFormatter

from analyze_unifi import HERE, load

ACTIVE = "#075670"
PLACEBO = "#66635f"
INK = "#1e282b"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "text.color": INK,
                     "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#6e767a", "xtick.color": INK, "ytick.color": INK,
                     "pdf.fonttype": 42})


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def save(fig, folder, stem):
    for ext in ("png", "pdf", "tiff"):
        options = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}
        fig.savefig(folder / f"{stem}.{ext}", dpi=600 if ext == "tiff" else 320,
                    facecolor="white", **options)
    plt.close(fig)


def flow_and_curve(primary, rows, folder):
    fig, (flow, curve) = plt.subplots(1, 2, figsize=(7.5, 3.55), gridspec_kw={"width_ratios": [1, 1.24]})
    fig.subplots_adjust(left=0.028, right=0.98, bottom=0.16, top=0.86, wspace=0.37)
    flow.set_axis_off()
    for ax, label in ((flow, "A  Participant flow"), (curve, "B  Predicted week 8 healing")):
        ax.set_title(label, loc="left", fontsize=11, fontweight="bold", pad=10, x=0.01)

    def box(y, heading, detail):
        flow.add_patch(FancyBboxPatch((0.025, y - 0.09), 0.95, 0.176, boxstyle="round,pad=.014",
                                     ec="#829296", fc="#f5f8f9", lw=0.7, transform=flow.transAxes))
        flow.text(0.50, y + 0.024, heading, ha="center", va="center", weight="bold",
                  fontsize=8.5, transform=flow.transAxes)
        flow.text(0.50, y - 0.037, detail, ha="center", va="center", fontsize=7.3, transform=flow.transAxes)

    for y, label, details in ((0.90, "UNIFI induction randomized (n=961)", "319 placebo / 320 at 130 mg / 322 at ~6 mg/kg"),
                              (0.51, "GEO baseline UC biopsies (n=550)", "186 placebo / 180 at 130 mg / 184 at ~6 mg/kg"),
                              (0.12, "Mucosal healing analysis (n=542)", "184 placebo / 176 at 130 mg / 182 at ~6 mg/kg")):
        box(y, label, details)
    for y, label in ((0.715, "411 not represented in the GEO subset"), (0.325, "8 missing week 8 healing labels")):
        flow.annotate("", xy=(.075, y-.10), xytext=(.075, y+.075), xycoords="axes fraction",
                      arrowprops={"arrowstyle": "->", "color": PLACEBO, "lw": 0.8})
        flow.text(0.12, y-.01, label, size=7.5, va="center", transform=flow.transAxes)

    data = primary["curve"]
    x = np.array([row["fto"] for row in data])
    series = [("ust", "Ustekinumab (pooled)", ACTIVE, "-"), ("placebo", "Placebo", PLACEBO, "--")]
    highest = 0
    for group, label, color, line in series:
        curve.plot(x, [row[group] for row in data], ls=line, color=color, lw=1.8, label=label)
        lower, upper = ([row[f"{group}_{bound}"] for row in data] for bound in ("low", "high"))
        highest = max(highest, max(upper))
        curve.fill_between(x, lower, upper, color=color, alpha=0.15, linewidth=0)
        support = sorted(value for arm, outcome, value, *_ in rows if outcome is not None
                         and (arm == "placebo") == (group == "placebo") and x[0] <= value <= x[-1])
        floor = .005 if group == "ust" else .018
        curve.vlines(support, floor, floor+.008, color=color, lw=.48, alpha=.31)
    curve.set(xlim=(x[0], x[-1]), ylim=(0, np.ceil(highest * 10) / 10),
              xlabel="Baseline mucosal FTO (log₂)", ylabel="Estimated healing probability")
    curve.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    curve.legend(frameon=False, loc="upper right", fontsize=7.5)
    save(fig, folder, "UNIFI_FTO_Fig1_Flow_and_healing")


def forest(primary, revision, pursuit, folder):
    groups = [
        ("UNIFI · week 8 mucosal healing", [
            ("Primary (Wald)", 542, primary["primary"]["interaction"]),
            ("Firth penalized likelihood", 542, revision["firth"]),
            ("130 mg vs placebo", primary["dose"]["130mg"]["n"], primary["dose"]["130mg"]["interaction"]),
            ("~6 mg/kg vs placebo", primary["dose"]["6mgkg"]["n"], primary["dose"]["6mgkg"]["interaction"]),
            ("Adjusted for Mayo score and prior anti-TNF", 542, primary["covariate_adjusted"]["interaction"]),
            ("Histology subset, unadjusted", 489, revision["histology"]["reference"]["interaction"]),
            ("Histology subset, adjusted with interactions", 489,
             revision["histology"]["grade_main_and_treatment_interactions"]["interaction"])]),
        ("UNIFI · week 8 clinical remission", [("Separate outcome", 550, revision["clinical_remission"]["interaction"])]),
        ("PURSUIT-SC · week 6 clinical response", [("Golimumab vs placebo", 87, pursuit["primary"]["interaction"])])]
    fig, (labels, graph, numbers) = plt.subplots(1, 3, figsize=(7.5, 4.25),
                                                  gridspec_kw={"width_ratios": [1.8, 1.15, 1.08]})
    fig.subplots_adjust(left=.035, right=.99, bottom=.15, top=.95, wspace=.055)
    row_count = sum(len(items) + 1 for _, items in groups)
    for ax in (labels, graph, numbers):
        ax.set_ylim(-.56, row_count-.10)
        ax.set_yticks([])
    labels.set_axis_off()
    numbers.set_axis_off()
    graph.axvline(1, ls=(0, (3, 3)), color="#6a6a6a", lw=.8)
    graph.spines["left"].set_visible(False)
    position = row_count-1
    numbers.text(0.01, position, "n", fontsize=8.2, fontweight="bold", va="center")
    numbers.text(0.24, position, "OR (95% CI)", fontsize=8.2, fontweight="bold", va="center")
    for heading, items in groups:
        labels.text(0, position, heading, fontsize=9, fontweight="bold", va="center")
        position -= 1
        for label, n, result in items:
            labels.text(.02, position, label, fontsize=8, va="center")
            point, lo, hi = (result[key] for key in ("or", "low", "high"))
            color = ACTIVE if heading.startswith("UNIFI") else PLACEBO
            graph.errorbar(point, position, xerr=[[point-lo], [hi-point]], fmt="D" if "Primary" in label else "o",
                           color=color, markersize=4.8, capsize=2.5, lw=1.2)
            numbers.text(.01, position, str(n), va="center", fontsize=8)
            numbers.text(.24, position, f"{point:.2f} ({lo:.2f}–{hi:.2f})", va="center", fontsize=8)
            position -= 1
    graph.set_xscale("log")
    graph.set_xlim(.35, 9)
    graph.set_xticks([.5, 1, 2, 4, 8], labels=["0.5", "1", "2", "4", "8"])
    graph.xaxis.set_minor_locator(NullLocator())
    graph.set_xlabel("Interaction OR per 1 SD of FTO", fontsize=8.4)
    save(fig, folder, "UNIFI_FTO_FigS1_Interactions")


def histology(folder):
    from analyze_unifi import ACCESSION, PROBE, STUDIES, SUPPLEMENT, parse_header, parse_supplement

    metadata = parse_header((HERE / "cache" / f"{ACCESSION}.header.txt").read_bytes())
    clinical, _ = parse_supplement((HERE / "cache" / SUPPLEMENT).read_bytes(), metadata)
    expression = json.loads(next((HERE / "cache").glob(f"{ACCESSION}.*.fto.json")).read_text(encoding="utf-8"))[PROBE]
    _, diagnosis, disease, visit, _, _ = STUDIES[ACCESSION]
    ids = [gsm for gsm, meta in metadata.items() if meta.get(diagnosis) == disease and meta.get("visit") == visit]
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.95), sharey=True)
    fig.subplots_adjust(left=.10, right=.985, bottom=.21, top=.84, wspace=.22)
    rng = np.random.default_rng(20261123)
    for ax, letter, name, field in zip(axes, "ABC", ("Mayo total", "Lamina propria", "Epithelium"),
                                       ("Mayo_score", "Neutrophils_LP", "Neutrophils_Epithelium")):
        groups = {}
        for gsm in ids:
            raw = clinical[gsm][f"Field[{field}]"]
            if raw != "NA":
                groups.setdefault(int(raw), []).append(float(expression[gsm]))
        grades = sorted(groups)
        ax.boxplot([groups[grade] for grade in grades], positions=grades, widths=.55, showfliers=False,
                   boxprops={"color": ACTIVE, "linewidth": .8}, medianprops={"color": ACTIVE, "linewidth": 1.3},
                   whiskerprops={"color": ACTIVE, "linewidth": .8}, capprops={"color": ACTIVE, "linewidth": .8})
        for grade in grades:
            values = groups[grade]
            ax.scatter(rng.uniform(grade-.15, grade+.15, len(values)), values, s=6, c=ACTIVE, alpha=.22,
                       linewidths=0, rasterized=True)
        ax.set_xticks(grades, labels=[str(grade) for grade in grades])
        ax.set_title(f"{letter}  {name}", loc="left", fontsize=9.5, fontweight="bold", pad=8)
        ax.set_xlabel("Mayo total score" if letter == "A" else "Neutrophil grade", fontsize=8.5)
    axes[0].set_ylabel("Baseline mucosal FTO (log₂)", fontsize=8.5)
    save(fig, folder, "UNIFI_FTO_FigS2_Baseline_inflammation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    main, revised, pursuit = (read(name) for name in
                              ("analysis_results.json", "unifi_revision_results.json", "pursuit_analysis_results.json"))
    flow_and_curve(main, load()[0], args.output_dir)
    forest(main, revised, pursuit, args.output_dir)
    histology(args.output_dir)
