#!/usr/bin/env python3
"""Run both standalone verification suites and generate three vector PDFs.

Run from any directory: python3 make_figures.py
Requires matplotlib, numpy, pypdf.
All probabilities and moments are exact Fractions; float conversion occurs only
at the plotting boundary. Zero raster images, zero Monte Carlo.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from collections import defaultdict
from fractions import Fraction as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
COLORS = ["#176B87", "#C05B2A", "#6B5794", "#39826B"]
INK = "#172C3C"
GRAY = "#697681"


def run_suites():
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, str(ROOT / "explore.py")], cwd=ROOT, env=env, check=True)
    proc = subprocess.run([sys.executable, str(ROOT / "independent_audit.py")], cwd=ROOT,
                          env=env, capture_output=True, text=True, check=True)
    baseline = json.loads((ROOT / "checks.json").read_text(encoding="utf-8"))
    txt = proc.stdout
    independent = json.loads(txt[txt.index('{\n  "status"'):])
    assert independent["status"] == "PASS"
    numeric = sum(v for k, v in baseline["checks"].items() if k.endswith("_numeric"))
    summary = dict(
        baseline_total=baseline["total_checks"],
        baseline_exact=baseline["total_checks"] - numeric,
        baseline_numeric=numeric,
        independent_exact=independent["total_exact_assertions"],
    )
    summary.update(
        distinct_assertions=summary["baseline_total"] + summary["independent_exact"],
        exact_total=summary["baseline_exact"] + summary["independent_exact"],
    )
    assert summary["baseline_total"] == 5918
    assert summary["independent_exact"] == 1075
    assert summary["distinct_assertions"] == 6993
    assert summary["exact_total"] == 6168
    return summary


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def degree_laws(family, h):
    if family == "half":
        return {F(1): F(1, h), F(1, 2): F(h - 1, h)}, {F(1, 2): F(1)}
    if family == "regular":
        return {F(1, 2): F(1)}, {F(1, 2): F(1)}
    return ({F(1, 2): F(1, 2 * h), F(1, 4): F(h - 1, 2 * h),
             F(1): F(1, 2 * h), F(3, 4): F(h - 1, 2 * h)},
            {F(1, 4): F(1, 2), F(3, 4): F(1, 2)})


def moment(law, k):
    return sum((p * x ** k for x, p in law.items()), F(0))


def binomial_law(n, p):
    return {F(j, n): F(math.comb(n, j)) * p ** j * (1 - p) ** (n - j) for j in range(n + 1)}


def pairing_law(kind, n, dl):
    p = moment(dl, 1)
    if kind == "matching":
        return binomial_law(n, p)
    if kind == "hubs":
        sums = {F(0): F(1)}
        for _ in range(n):
            nxt = defaultdict(F)
            for x, a in sums.items():
                for y, b in dl.items():
                    nxt[x + y] += a * b
            sums = nxt
        return {x / n: a for x, a in sums.items()}
    out = defaultdict(F)
    t = F(2, 5)
    for d, weight in dl.items():
        leaves = binomial_law(n, d)
        for x, a in leaves.items():
            if kind == "star":
                out[x] += weight * a
            else:
                out[(1 - t) * x] += weight * (1 - d) * a
                out[t + (1 - t) * x] += weight * d * a
    return {x: a for x, a in out.items() if a}


def target_law(kind, dl):
    if kind in ("matching", "hubs"):
        return {moment(dl, 1): F(1)}
    if kind == "star":
        return dl
    t = F(2, 5)
    out = defaultdict(F)
    for d, p in dl.items():
        out[(1 - t) * d] += p * (1 - d)
        out[t + (1 - t) * d] += p * d
    return dict(out)


def cdf(ax, law, **kwargs):
    xs = sorted(law)
    accum = [F(0)]
    for x in xs:
        accum.append(accum[-1] + law[x])
    ax.step([-0.025] + list(map(float, xs)) + [1.025],
            list(map(float, accum)) + [1.0], where="post", **kwargs)


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": INK, "text.color": INK, "axes.edgecolor": GRAY,
        "xtick.color": GRAY, "ytick.color": GRAY,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
        "legend.fontsize": 8, "lines.linewidth": 1.5,
        "savefig.facecolor": "white", "axes.grid": False,
    })


def save(fig, name):
    path = FIG / name
    fig.savefig(path, format="pdf", metadata={
        "Title": name.removesuffix(".pdf"),
        "Author": "Yitzchak Shmalo",
        "Creator": "make_figures.py; exact rational data",
        "CreationDate": None,
    })
    plt.close(fig)
    return path


def figure1(ex):
    model = ex.Model("mixed_two_hubs", 2, ((0, 1, F(1, 4)),), (F(1, 8), F(1, 16)), F(3, 8))
    partition = ex.endpoint_law(model, 2)
    groups = defaultdict(F)
    for pi, probability in partition.items():
        groups[len(set(pi))] += probability
    assert groups == {2: F(1, 16), 3: F(17, 64), 4: F(43, 64)}
    fig = plt.figure(figsize=(7.15, 5.65))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")

    def text(x, y, s, **kw):
        ax.text(x, y, s, ha="center", va="center", **kw)

    def box(x, y, w, h, edge=GRAY, face="white"):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0.008,rounding_size=0.012",
                                    linewidth=0.9, edgecolor=edge, facecolor=face))

    def arrow(a, b, color=GRAY):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10,
                                     linewidth=0.9, color=color))

    text(.5, .961, "A   Sources → endpoint partition → simple graph", fontsize=12, fontweight="bold")
    xs = [.175, .5, .825]
    for x, title, formula, mass, color in zip(
        xs,
        ["Atomic pair", "Hub + fresh endpoint", "Two fresh endpoints"],
        [r"$\sum a_{ij}\delta_{(U_i,U_j)}$", r"$\sum b_i(\delta_{U_i}\otimes\lambda+\lambda\otimes\delta_{U_i})$", r"$\theta\lambda^2$"],
        ["total mass 1/4", "total mass 3/8", "total mass 3/8"],
        COLORS,
    ):
        box(x, .837, .296, .17, color, "#F6F8FA")
        text(x, .884, title, fontsize=9, fontweight="bold", color=color)
        text(x, .837, formula, fontsize=10 if x != .5 else 8.3)
        text(x, .789, mass, fontsize=9)
        arrow((x, .742), (.5, .693))
    text(.5, .666, r"$k=2$: identify equal endpoints; reuse one mark per unordered atomic edge", fontsize=10)
    for x, v, name, expression, color in zip(
        xs, [2, 3, 4],
        [r"$K_2$", r"$P_3$", r"$2K_2$"],
        [r"$p_W$", r"$\int d_W(x)^2\,dx$", r"$p_W^2$"],
        COLORS,
    ):
        box(x, .518, .296, .226, color)
        text(x, .598, f"{groups[v]} of sampled pairs", fontsize=9, fontweight="bold", color=color)
        if v == 2:
            coords = [(x - .045, .534), (x + .045, .534)]; edges = [(0, 1)]
        elif v == 3:
            coords = [(x - .068, .52), (x, .557), (x + .068, .52)]; edges = [(0, 1), (1, 2)]
        else:
            coords = [(x - .09, .534), (x - .025, .534), (x + .025, .534), (x + .09, .534)]; edges = [(0, 1), (2, 3)]
        for i, j in edges:
            ax.plot([coords[i][0], coords[j][0]], [coords[i][1], coords[j][1]], color=color, lw=1.8)
        ax.scatter(*zip(*coords), s=25, color=color, zorder=5)
        text(x, .455, name + "   " + expression, fontsize=11)
    text(.5, .366, r"$\mathbb{E}Q^2=\frac{1}{16}p_W+\frac{17}{64}\int d_W^2+\frac{43}{64}p_W^2$", fontsize=14)
    text(.5, .295, r"B   For every $k$:  $\mathbb{E}Q^k=\sum_\pi\Pr(P_k=\pi)\,t(F(\pi),W)$", fontsize=12, fontweight="bold")
    box(.235, .204, .39, .085, COLORS[0]); box(.765, .204, .39, .085, COLORS[1])
    text(.235, .204, r"$d(M_n,M)\to0\ \Rightarrow\ P_k(M_n)\to P_k(M)$ in TV", fontsize=9)
    text(.765, .204, r"$\delta_{\mathrm{cut}}(W_n,W)\to0\ \Rightarrow\ t(F,W_n)\to t(F,W)$", fontsize=9)
    arrow((.235, .151), (.45, .11)); arrow((.765, .151), (.55, .11))
    text(.5, .083, r"$Q(M_n,W_n)\ \Rightarrow\ Q(M,W)$", fontsize=14)
    text(.5, .025, r"Relabeling: $Q(M_n,W_n^\varphi)\ \overset{\mathrm{d}}{=}\ Q(M_n,W_n)$; the grapheur coupling is unchanged.", fontsize=10)
    save(fig, "fig1_endpoint_partition_decomposition.pdf")


def oscillation_data(audit):
    rows = []
    for family in ("half", "regular", "macro"):
        for h in (4, 16, 64, 256, 1024, 4096):
            dl, target = degree_laws(family, h)
            t = F(2, 5)
            core, limit, errors, all_errors = [], [], [], {}
            for k in range(1, 7):
                value = sum(
                    m * sum(F(math.comb(k, j)) * t ** (k - j) * (1 - t) ** j * d ** int(j < k) *
                            audit.bernoulli_average(h, d, j) for j in range(k + 1))
                    for d, m in dl.items()
                )
                target_value = moment(target_law("core", target), k)
                core.append(value); limit.append(target_value); errors.append(abs(value - target_value))
            p = moment(dl, 1)
            degree_moments = [moment(dl, k) for k in range(7)]
            for kind in ("star", "matching", "hubs", "core"):
                err = []
                for k in range(1, 5):
                    if kind == "star":
                        finite = sum(m * audit.bernoulli_average(h, d, k) for d, m in dl.items())
                    elif kind == "matching":
                        finite = audit.bernoulli_average(h, p, k)
                    elif kind == "hubs":
                        finite = audit.average_moment(h, degree_moments, k)
                    else:
                        finite = core[k - 1]
                    err.append(abs(finite - moment(target_law(kind, target), k)))
                all_errors[kind] = err
            root = math.isqrt(h)
            assert root ** 2 == h
            assert all(e <= k * (F(1 - t, 2 * root) + F(1, h)) for k, e in enumerate(errors, 1))
            rows.append(dict(
                family=family, n=h,
                cut_upper_squared=F(1, (16 if family == "macro" else 4) * h),
                L1=F(1, 4 if family == "macro" else 2),
                metric_upper=F(1 - t, 2 * root),
                absolute_moment_errors=errors,
                splitting_errors_k1_to_k4=all_errors,
            ))
    return rows


def figure2(rows):
    fig, axs = plt.subplots(2, 3, figsize=(7.15, 5.55), sharex=True)
    fig.subplots_adjust(left=.092, right=.985, bottom=.13, top=.91, wspace=.3, hspace=.39)
    family_titles = ["Fourier half", "Regular complement lift", "Nonconstant macro limit"]
    for col, (family, title) in enumerate(zip(("half", "regular", "macro"), family_titles)):
        group = [r for r in rows if r["family"] == family]
        n = [r["n"] for r in group]
        ax = axs[0, col]
        ax.loglog(n, [float(r["L1"]) for r in group], color=GRAY, marker="s", ms=3, label=r"$L^1$ distance (exact)")
        ax.loglog(n, [math.sqrt(float(r["cut_upper_squared"])) for r in group], color=COLORS[0], marker="o", ms=3, label="Cut norm upper bound")
        ax.loglog(n, [float(r["metric_upper"]) for r in group], color=COLORS[1], marker="^", ms=3, label=r"$d$ upper bound")
        ax.set_title(title, pad=9); ax.set_ylim(.0015, .8)
        ax.grid(which="major", color="#E5E9EC", lw=.6)
        if col == 0:
            ax.set_ylabel("Distance / bound")
        ax = axs[1, col]
        for k, color, marker in zip(range(1, 5), COLORS, ["o", "s", "^", "D"]):
            yy = [float(r["absolute_moment_errors"][k - 1]) for r in group]
            positive = [(x, y) for x, y in zip(n, yy) if y > 0]
            if positive:
                ax.loglog(*zip(*positive), color=color, marker=marker, ms=3, label=f"k = {k}")
            else:
                ax.text(.05, .08, r"$k=1$: error $=0$ exactly", transform=ax.transAxes, color=color, fontsize=8)
        ax.set_ylim(1e-5, .5)
        ax.grid(which="major", color="#E5E9EC", lw=.6)
        ax.set_xlabel(r"Fourier size $h$ = leaf count $n$")
        if col == 0:
            ax.set_ylabel(r"Exact $|\mathbb{E}Q_n^k-\mathbb{E}Q_\infty^k|$")
        ax.set_xticks([4, 64, 4096]); ax.set_xticklabels(["4", "64", "4096"])
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(.54, 1), frameon=False, columnspacing=1.1)
    handles, labels = axs[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(.53, .005), frameon=False)
    save(fig, "fig2_cut_norm_vs_l1_oscillation.pdf")


def figure3(rows, summary, ex):
    fig, axs = plt.subplots(2, 2, figsize=(7.15, 6.05))
    fig.subplots_adjust(left=.092, right=.985, bottom=.09, top=.94, wspace=.29, hspace=.44)
    full = {}
    for col, kind in enumerate(("star", "core")):
        ax = axs[0, col]
        for n, color in zip((4, 16, 64), COLORS):
            dl, target = degree_laws("macro", n)
            law = pairing_law(kind, n, dl); limit = target_law(kind, target)
            assert sum(law.values()) == 1
            row = next(r for r in rows if r["family"] == "macro" and r["n"] == n)
            errors = [abs(moment(law, k) - moment(limit, k)) for k in range(1, 5)]
            assert errors == row["splitting_errors_k1_to_k4"][kind]
            distance = ex.w1_discrete(law, limit)
            full[f"{kind}_{n}"] = dict(W1=distance)
            cdf(ax, law, color=color, label=rf"$n={n}$")
        cdf(ax, limit, color=INK, linestyle="--", linewidth=1.4, label="Limit")
        ax.set(xlim=(0, 1), ylim=(-.03, 1.04), xlabel=r"Pairing value $q$", ylabel=r"$\Pr(Q\leq q)$")
        ax.set_title(["A   Atoms → a nonconstant hub", "B   Shared atom + splitting star"][col], loc="left", fontsize=9.5)
        ax.legend(loc="upper left", frameon=False, fontsize=7.5)
        ax.text(.97, .045, rf"$W_1$ at $n=64$: {float(full[f'{kind}_64']['W1']):.5f}",
                ha="right", transform=ax.transAxes, fontsize=8)
    ax = axs[1, 0]
    group = [r for r in rows if r["family"] == "macro"]
    n = [r["n"] for r in group]
    names = ["Atoms → hub", "Matching → dust", "Many hubs → dust", "Shared core + star"]
    for kind, label, color, marker in zip(("star", "matching", "hubs", "core"), names, COLORS, ["o", "s", "^", "D"]):
        yy = [float(max(r["splitting_errors_k1_to_k4"][kind])) for r in group]
        ax.loglog(n, yy, color=color, marker=marker, ms=3, label=label)
    bound = [4 * (F(1, 2 * math.isqrt(x)) + F(1, x)) for x in n]
    for r, b in zip(group, bound):
        assert max(e for es in r["splitting_errors_k1_to_k4"].values() for e in es) <= b
    ax.loglog(n, list(map(float, bound)), color=INK, ls="--", lw=1, label=r"$4(1/(2\sqrt{n})+1/n)$")
    ax.set(xlabel=r"$h=n$", ylabel=r"$\max_{1\leq k\leq4}$ moment error")
    ax.set_xticks([4, 64, 4096]); ax.set_xticklabels(["4", "64", "4096"])
    ax.set_title("C   Exact errors and a direct coupling bound", loc="left", fontsize=9.5)
    ax.grid(which="major", color="#E5E9EC", lw=.6)
    ax.legend(loc="lower left", frameon=False, fontsize=7)
    ax = axs[1, 1]
    ax.set_title("D   Reconciled mathematical assertions", loc="left", fontsize=9.5)
    ax.barh([1], [summary["baseline_exact"]], color=COLORS[0], height=.43, label="Exact / symbolic")
    ax.barh([1], [summary["baseline_numeric"]], left=summary["baseline_exact"], color=COLORS[1], height=.43, label="Numerical")
    ax.barh([0], [summary["independent_exact"]], color=COLORS[0], height=.43)
    ax.text(5918 + 120, 1, "5,918", va="center", fontsize=8)
    ax.text(1075 + 120, 0, "1,075", va="center", fontsize=8)
    ax.set_yticks([0, 1], ["Separate suite", "Baseline suite"])
    ax.set_xlim(0, 7300); ax.set_ylim(-1.0, 2.0)
    ax.set_xticks([0, 3000, 6000], ["0", "3,000", "6,000"])
    ax.set_xlabel("Mathematical assertions; no duplicate replays")
    ax.text(.02, .04, "6,993 distinct mathematical assertions\n6,168 exact / symbolic; 825 numerical\nAll rational exact; no Monte Carlo",
            transform=ax.transAxes, fontsize=7.6, linespacing=1.6)
    ax.legend(loc="upper left", frameon=False, fontsize=7, bbox_to_anchor=(0, 1.0))
    save(fig, "fig3_finite_support_exact_audit.pdf")


def verify_vector(paths):
    from pypdf import PdfReader
    for path in paths:
        reader = PdfReader(path)
        for page in reader.pages:
            assert len(page.images) == 0, f"Raster image in {path}"
            resources = page["/Resources"].get_object()
            for font in resources.get("/Font", {}).get_object().values():
                font = font.get_object()
                assert font["/Subtype"] != "/Type3"


def main():
    FIG.mkdir(exist_ok=True)
    summary = run_suites()
    sys.dont_write_bytecode = True
    ex = load_module("baseline_checks", ROOT / "explore.py")
    audit = load_module("independent_checks", ROOT / "independent_audit.py")
    setup_style()
    figure1(ex)
    rows = oscillation_data(audit)
    figure2(rows)
    figure3(rows, summary, ex)
    verify_vector(sorted(FIG.glob("fig[123]_*.pdf")))
    print(json.dumps(summary, indent=2))
    print("Generated three clean vector PDFs in", FIG)


if __name__ == "__main__":
    main()
