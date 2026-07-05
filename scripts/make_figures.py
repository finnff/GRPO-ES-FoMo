#!/usr/bin/env python3
"""Emit all paper figures from the JSON artifacts already on disk (no GPU, no trackio).

Sources per run dir (see FABLE_REPORT_TODO.md §4):
  - held-out curves: eval*.json  (adapters[] with mean_reward / accuracy / kl_to_base /
    mean_length / per_sample_reward; adapter paths name the checkpoint)
  - ES train diagnostics: history.jsonl (fitness_mean/best, mean_len, tokens, theta_dev)
  - cost: token_budget.json (num_tokens, train_runtime, peak_vram_bytes)

Pre-registered checkpoints are baked into CELLS below; the printed cross-check table
must reproduce the Results table in report_sections/05_results.tex.

Usage:  python3 scripts/make_figures.py [--only fig1,fig3] [--png-only]
Output: figures/*.pdf + *.png
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"

# ---------------------------------------------------------------------------
# Style (validated palette; aqua < 3:1 on white -> relief rule: every figure
# carries a legend and direct labels, identity never rides color alone)
# ---------------------------------------------------------------------------
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
C_GRPO = "#2a78d6"  # blue
C_ES = "#1baf7a"    # aqua
C_SHUF = "#898781"  # control -> neutral gray
C_BAD = "#e34948"   # uncapped / hacking arm

plt.rcParams.update({
    "font.size": 8,
    "font.family": "sans-serif",
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.linewidth": 0.8,
    "axes.titlesize": 8,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "legend.fontsize": 7,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

# ---------------------------------------------------------------------------
# Data registry — every path checked against the disk inventory of 2026-07-03
# ---------------------------------------------------------------------------
O = "outputs"


def _cd_lfm_evals(arm, seed):
    """Countdown-LFM evals live at the sweep root; seed-0 disjoint slice sits in
    the combined eval_disjoint_100_200.json (adapter paths disambiguate runs)."""
    sw = f"{O}/prime_countdown_sweep"
    if arm == "es":
        files = [f"{sw}/eval_es_v3_greedy_lr1e4_s{seed}.json"]
        files.append(f"{sw}/eval_disjoint_100_200.json" if seed == 0
                     else f"{sw}/eval_es_v3_s{seed}_disjoint_100_200.json")
    else:
        files = [f"{sw}/eval_grpo_countdown_s{seed}.json"]
        files.append(f"{sw}/eval_disjoint_100_200.json" if seed == 0
                     else f"{sw}/eval_grpo_s{seed}_disjoint_100_200.json")
    return files


CELLS = [
    dict(
        key="countdown_lfm", label="countdown $\\times$ LFM-1.2B", short="cdn/LFM",
        band="dense", recovery="~100% (ns)", seeds=3, theta_cap=13.47,
        es=dict(prereg="checkpoint-final",
                runs=[f"{O}/prime_countdown_sweep/es_v3_greedy_lr1e4_s{s}" for s in range(3)],
                evals=lambda s: _cd_lfm_evals("es", s)),
        grpo=dict(prereg="checkpoint-448",
                  runs=[f"{O}/prime_countdown_sweep/grpo_countdown_s{s}" for s in range(3)],
                  evals=lambda s: _cd_lfm_evals("grpo", s)),
        shuffle=dict(run=f"{O}/prime_countdown_sweep/es_v3_shuffle_s0",
                     evals=[f"{O}/prime_countdown_sweep/eval_es_v3_shuffle_s0.json"]),
    ),
    dict(
        key="alphabet_qwen", label="alphabet $\\times$ Qwen-0.8B", short="alph/Qwen",
        band="dense", recovery="97–107% (both ns)", seeds=3, theta_cap=11.30,
        es=dict(prereg="checkpoint-11",
                runs=[f"{O}/alphabet_qwen/qwen_es_s{s}" for s in range(3)],
                evals=lambda s: [f"{O}/alphabet_qwen/qwen_es_s{s}/eval_s100.json",
                                 f"{O}/alphabet_qwen/qwen_es_s{s}/eval_s200.json"]),
        grpo=dict(prereg="checkpoint-300",
                  runs=[f"{O}/alphabet_qwen/qwen_grpo_s{s}" for s in range(3)],
                  evals=lambda s: [f"{O}/alphabet_qwen/qwen_grpo_s{s}/eval_s100.json",
                                   f"{O}/alphabet_qwen/qwen_grpo_s{s}/eval_s200.json"]),
        shuffle=dict(run=f"{O}/alphabet_qwen/qwen_es_s0_shuf",
                     evals=[f"{O}/alphabet_qwen/qwen_es_s0_shuf/eval_s100.json",
                            f"{O}/alphabet_qwen/qwen_es_s0_shuf/eval_s200.json"]),
    ),
    dict(
        key="alphabet_lfm", label="alphabet $\\times$ LFM-1.2B", short="alph/LFM",
        band="dense", recovery="96% (ns)", seeds=3, theta_cap=13.47,
        es=dict(prereg="checkpoint-33",
                runs=[f"{O}/alphabet_sweep/es_s{s}" for s in range(3)],
                evals=lambda s: [f"{O}/alphabet_sweep/es_s{s}/eval_s100.json",
                                 f"{O}/alphabet_sweep/es_s{s}/eval_s200.json"]),
        grpo=dict(prereg="checkpoint-300",
                  runs=[f"{O}/alphabet_sweep/grpo_s{s}" for s in range(3)],
                  evals=lambda s: [f"{O}/alphabet_sweep/grpo_s{s}/eval_s100.json",
                                   f"{O}/alphabet_sweep/grpo_s{s}/eval_s200.json"]),
        shuffle=dict(run=f"{O}/es-alphabet-sort-lfm1p2b-shuf",
                     evals=[f"{O}/es-alphabet-sort-lfm1p2b-shuf/eval_s100.json",
                            f"{O}/es-alphabet-sort-lfm1p2b-shuf/eval_s200.json"]),
    ),
    dict(
        key="pydantic_qwen", label="pydantic $\\times$ Qwen-0.8B", short="pyd/Qwen",
        band="gated", recovery="73%", seeds=3, theta_cap=11.30,
        es=dict(prereg="checkpoint-36",
                runs=[f"{O}/qwen_pydantic_sweep/es_pydantic_eb16_full_s{s}" for s in range(3)],
                evals=lambda s: [f"{O}/qwen_pydantic_sweep/es_pydantic_eb16_full_s{s}/eval.json"]),
        grpo=dict(prereg="checkpoint-325",
                  runs=[f"{O}/qwen_pydantic_sweep/grpo_pydantic_full_s{s}" for s in range(3)],
                  evals=lambda s: [f"{O}/qwen_pydantic_sweep/grpo_pydantic_full_s{s}/eval.json"]),
        shuffle=dict(run=f"{O}/qwen_pydantic_sweep/es_pydantic_eb16_full_s0_shuf_pop16",
                     evals=[f"{O}/qwen_pydantic_sweep/es_pydantic_eb16_full_s0_shuf_pop16/eval.json"]),
    ),
    dict(
        key="pydantic_lfm", label="pydantic $\\times$ LFM-1.2B", short="pyd/LFM",
        band="gated", recovery="57%", seeds=3, theta_cap=13.47,
        es=dict(prereg="checkpoint-40",
                runs=[f"{O}/lfm_pydantic_p2/es_lfm_pydantic_full_s{s}" for s in range(3)],
                evals=lambda s: [f"{O}/lfm_pydantic_p2/es_lfm_pydantic_full_s{s}/eval.json"]),
        grpo=dict(prereg="checkpoint-500",
                  runs=[f"{O}/lfm_pydantic_p2/grpo_lfm_pydantic_full_s{s}" for s in range(3)],
                  evals=lambda s: [f"{O}/lfm_pydantic_p2/grpo_lfm_pydantic_full_s{s}/eval.json"]),
        shuffle=dict(run=f"{O}/lfm_pydantic_p2/es_lfm_pydantic_full_s0_shuf",
                     evals=[f"{O}/lfm_pydantic_p2/es_lfm_pydantic_full_s0_shuf/eval.json"]),
    ),
    dict(
        key="countdown_qwen", label="countdown $\\times$ Qwen-0.8B*", short="cdn/Qwen*",
        band="gated", recovery="16–24%*", seeds=1, theta_cap=11.30,
        es=dict(prereg="checkpoint-33",  # seed-0 post-hoc peak; final = +0.024
                runs=[f"{O}/qwen_countdown_sweep/es_countdown_v3_full_s0"],
                evals=lambda s: [f"{O}/qwen_countdown_sweep/es_countdown_v3_full_s0/eval.json"]),
        grpo=dict(prereg="checkpoint-final",
                  runs=[f"{O}/qwen_countdown_sweep/grpo_countdown_gen16_full_s0"],
                  evals=lambda s: [f"{O}/qwen_countdown_sweep/grpo_countdown_gen16_full_s0/eval.json"]),
        shuffle=None,
    ),
]

HACK = dict(  # Fig 3: uncapped (trust ratio 4.0) vs capped (ratio 1.0), pydantic-LFM s0
    uncapped=dict(run=f"{O}/prime_sweep/pydantic/diff0_grow_s0",
                  eval=f"{O}/prime_sweep/pydantic/eval_diff0_grow_s0.json"),
    # capped arm has endpoint-only held-out evals (ckpt-48); its train diagnostics
    # come from history.jsonl like the uncapped arm
    capped=dict(run=f"{O}/prime_sweep/pydantic/diff0_big_s0",
                eval=f"{O}/prime_sweep/pydantic/eval_diff0_big_s0_ckpt48.json"),
    theta_cap=13.47,
)

# Small-multiple grids (A1/A3) group by TASK: one task per row, LFM left / Qwen
# right, so graders can scan vertically per task or horizontally per model.
TASK_GRID = [["countdown_lfm", "countdown_qwen"],
             ["alphabet_lfm", "alphabet_qwen"],
             ["pydantic_lfm", "pydantic_qwen"]]


def cell_by_key(key):
    return next(c for c in CELLS if c["key"] == key)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def _read_json(rel):
    p = ROOT / rel
    if not p.exists():
        print(f"  [skip] missing {rel}", file=sys.stderr)
        return None
    return json.loads(p.read_text())


def eval_entries(rel, run_prefix):
    """Adapter entries {ckpt_name: entry} for one run inside one eval file.
    Adapter strings are paths like outputs/.../<run>/checkpoint-33; combined files
    hold several runs, so match on the run prefix, never the bare basename."""
    d = _read_json(rel)
    if d is None:
        return None, {}
    base, out = None, {}
    for a in d["adapters"]:
        name = a["adapter"]
        if name == "base":
            base = a
        elif f"{run_prefix.rstrip('/')}/" in name + "/" or name.startswith(run_prefix):
            out[name.split("/")[-1]] = a
    return base, out


def seed_delta(cell, arm, seed, ckpt=None, field="mean_reward"):
    """Delta vs base at a checkpoint, averaged over that seed's held-out slices."""
    spec = cell[arm]
    ckpt = ckpt or spec["prereg"]
    run = spec["runs"][seed]
    vals = []
    for f in spec["evals"](seed):
        base, ents = eval_entries(f, run)
        if base is not None and ckpt in ents:
            vals.append(ents[ckpt][field] - base[field])
    return float(np.mean(vals)) if vals else None


def _ckpt_step(name, numbered):
    if name != "checkpoint-final":
        return int(name.split("-")[-1])
    if not numbered:
        return None
    spacing = numbered[-1] - numbered[-2] if len(numbered) > 1 else numbered[-1]
    return numbered[-1] + spacing


def curve(eval_files, run_prefix, field="mean_reward", delta=True):
    """(steps, values) held-out trajectory, slices averaged per checkpoint.
    checkpoint-final is dropped when it duplicates the last numbered save."""
    per_ckpt = {}
    for f in eval_files:
        base, ents = eval_entries(f, run_prefix)
        if base is None:
            continue
        for name, e in ents.items():
            v = e[field] - (base[field] if delta else 0.0)
            per_ckpt.setdefault(name, []).append(v)
    if not per_ckpt:
        return np.array([]), np.array([])
    numbered = sorted(int(n.split("-")[-1]) for n in per_ckpt if n != "checkpoint-final")
    pts = []
    for name, vs in per_ckpt.items():
        v = float(np.mean(vs))
        if name == "checkpoint-final":
            last = f"checkpoint-{numbered[-1]}" if numbered else None
            if last in per_ckpt and abs(v - float(np.mean(per_ckpt[last]))) < 1e-9:
                continue  # trainer copies the last numbered save into -final
        s = _ckpt_step(name, numbered)
        if s is not None:
            pts.append((s, v))
    pts.sort()
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def history(run_rel):
    p = ROOT / run_rel / "history.jsonl"
    if not p.exists():
        print(f"  [skip] missing {run_rel}/history.jsonl", file=sys.stderr)
        return {}
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def token_budget(run_rel):
    return _read_json(f"{run_rel}/token_budget.json")


def _save(fig, stem, png_only=False):
    FIG_DIR.mkdir(exist_ok=True)
    if not png_only:
        fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png")
    plt.close(fig)
    print(f"  wrote figures/{stem}.pdf/.png")


def _grid(ax, axis="x"):
    ax.grid(True, axis=axis, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Fig 1 — per-seed paired dot plot, 6 cells ordered by recovery (MAIN FIGURE)
# ---------------------------------------------------------------------------
def fig1(png_only):
    fig, ax = plt.subplots(figsize=(3.6, 1.95))
    rows = CELLS  # already ordered by recovery, best first
    ys = np.arange(len(rows))[::-1]
    for y, cell in zip(ys, rows):
        single = cell["seeds"] == 1
        for arm, color, off in (("grpo", C_GRPO, +0.16), ("es", C_ES, -0.16)):
            ds = [seed_delta(cell, arm, s) for s in range(cell["seeds"])]
            ds = [d for d in ds if d is not None]
            if not ds:
                continue
            # white ring + deterministic vertical fan keep overlapping seed
            # dots legible; single-seed = open markers
            yy = y + off + (np.linspace(-0.07, 0.07, len(ds)) if len(ds) > 1 else 0.0)
            ax.scatter(ds, yy, s=26, zorder=4,
                       facecolors="none" if single else color,
                       edgecolors=color if single else "white",
                       linewidths=1.2 if single else 1.0)
            if not single:
                ax.plot([np.mean(ds)] * 2, [y + off - 0.13, y + off + 0.13],
                        color=color, lw=1.8, zorder=5)
        ax.annotate(cell["recovery"], xy=(1.02, y), xycoords=("axes fraction", "data"),
                    va="center", fontsize=7, color=INK2)
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    sep = (ys[2] + ys[3]) / 2  # dense band | gated/clip band
    ax.axhline(sep, color=AXIS, lw=1.0, ls=(0, (4, 2)), zorder=0)
    # band labels ride the margin between recovery annotations (row midpoints)
    ax.annotate("dense, off-floor", xy=(1.02, ys[1] + 0.5), xycoords=("axes fraction", "data"),
                ha="left", va="center", fontsize=6, color=MUTED, style="italic")
    ax.annotate("gated / clip-noisy", xy=(1.02, ys[4] + 0.5), xycoords=("axes fraction", "data"),
                ha="left", va="center", fontsize=6, color=MUTED, style="italic")
    ax.set_yticks(ys)
    ax.set_yticklabels([c["label"] for c in rows], fontsize=7.5)
    ax.set_xlabel("$\\Delta$ held-out reward vs base (pre-registered ckpt)")
    _grid(ax)
    ax.scatter([], [], c=C_GRPO, s=26, label="GRPO (per seed)")
    ax.scatter([], [], c=C_ES, s=26, label="ES (per seed)")
    ax.scatter([], [], facecolors="none", edgecolors=INK2, s=26, linewidths=1.2,
               label="*single seed (open)")
    ax.legend(loc="upper right", handletextpad=0.2)
    ax.annotate("*countdown $\\times$ Qwen: single seed; ES at post-hoc peak",
                xy=(0, -0.30), xycoords="axes fraction", fontsize=6.5, color=INK2)
    _save(fig, "fig1_parity_dotplot", png_only)


# ---------------------------------------------------------------------------
# Fig 2 — shuffle kill-shot (alphabet-Qwen): held-out curve + theta_dev
# ---------------------------------------------------------------------------
def fig2(png_only):
    cell = next(c for c in CELLS if c["key"] == "alphabet_qwen")
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.4, 3.4),
                               gridspec_kw=dict(hspace=0.55))
    es, shuf = cell["es"], cell["shuffle"]
    sx, sy = curve(es["evals"](0), es["runs"][0])
    hx, hy = curve(shuf["evals"], shuf["run"])
    a.plot(sx, sy, color=C_ES, lw=2, marker="o", ms=4,
           markeredgecolor="white", markeredgewidth=0.8, label="real fitness")
    a.plot(hx, hy, color=C_SHUF, lw=2, marker="o", ms=4,
           markeredgecolor="white", markeredgewidth=0.8, label="shuffled fitness")
    a.axhline(0, color=AXIS, lw=0.8)
    a.set_ylabel("$\\Delta$ held-out reward")
    a.set_xlabel("ES step (checkpoint)")
    a.set_title("(a) reward-aligned selection is the gain", loc="left")
    a.annotate("edge +0.172, $p\\approx 2{\\times}10^{-9}$",
               xy=(0.97, 0.45), xycoords="axes fraction", ha="right",
               fontsize=7, color=INK)
    a.legend(loc="center left", fontsize=6.5)
    _grid(a, "y")

    hr = history(es["runs"][0])
    hs = history(shuf["run"])
    if hr:
        b.plot(hr["step"], hr["theta_dev"], color=C_ES, lw=2, label="real")
    if hs:
        b.plot(hs["step"], hs["theta_dev"], color=C_SHUF, lw=2, label="shuffle")
    b.axhline(cell["theta_cap"], color=AXIS, lw=1.0, ls=(0, (4, 2)))
    b.set_ylim(0, cell["theta_cap"] + 1.6)
    b.annotate(f"trust cap {cell['theta_cap']}", xy=(0.02, cell["theta_cap"]),
               xycoords=("axes fraction", "data"), va="bottom", fontsize=6.5, color=MUTED)
    if hs is not None and len(hs):
        b.annotate("moves farther,\ngains $\\approx$ 0", color=INK, fontsize=7,
                   xy=(0.98, 0.55), xycoords="axes fraction", ha="right")
    # shared x-limits so the two panels compare step-for-step
    xmax = max([v.max() for v in (sx, hx) if len(v)] +
               [h["step"].max() for h in (hr, hs) if h])
    for ax in (a, b):
        ax.set_xlim(-1, xmax * 1.03)
    b.set_ylabel("$\\theta_{dev}$ (L2 from init)")
    b.set_xlabel("ES step")
    b.set_title("(b) distance from init buys nothing", loc="left")
    b.legend(loc="lower right", fontsize=6.5)
    _grid(b, "y")
    _save(fig, "fig2_shuffle_killshot", png_only)


# ---------------------------------------------------------------------------
# Fig 3 — hacking coda: uncapped vs capped ES (pydantic-LFM s0), 2x2 panels
# ---------------------------------------------------------------------------
def fig3(png_only):
    fig, axs = plt.subplots(2, 2, figsize=(3.6, 1.95),
                            gridspec_kw=dict(hspace=0.75, wspace=0.45))
    arms = [("uncapped (ratio 4.0)", HACK["uncapped"], C_BAD),
            ("capped (ratio 1.0)", HACK["capped"], C_ES)]

    for label, spec, color in arms:
        for ax, field in ((axs[0, 0], "mean_reward"), (axs[0, 1], "kl_to_base")):
            x, y = curve([spec["eval"]], spec["run"], field, delta=False)
            if len(x) > 1:
                ax.plot(x, y, color=color, lw=2, marker="o", ms=3,
                        markeredgecolor="white", markeredgewidth=0.6)
            elif len(x):  # endpoint-only eval
                ax.scatter(x, y, s=24, c=color, zorder=4,
                           edgecolors="white", linewidths=0.8)
        h = history(spec["run"])
        if h:
            axs[1, 0].plot(h["step"], h["mean_len"], color=color, lw=2)
            axs[1, 1].plot(h["step"], h["theta_dev"], color=color, lw=2)

    axs[0, 0].set_title("held-out reward", loc="left")
    axs[0, 0].axhline(0.4397, color=MUTED, lw=0.9, ls=(0, (4, 2)))
    axs[0, 0].annotate("base", xy=(0.97, 0.4397), xycoords=("axes fraction", "data"),
                       fontsize=6, color=INK2, va="bottom", ha="right")
    axs[0, 0].annotate("capped arm: endpoint-only\nheld-out eval (ckpt 48)",
                       xy=(0.03, 0.05), xycoords="axes fraction", fontsize=5.5,
                       color=MUTED, va="bottom")
    axs[0, 1].set_title("KL to base (log)", loc="left")
    axs[0, 1].set_yscale("log")
    axs[1, 0].set_title("train mean length", loc="left")
    axs[1, 1].set_title("$\\theta_{dev}$", loc="left")
    axs[1, 1].axhline(HACK["theta_cap"], color=AXIS, lw=1.0, ls=(0, (4, 2)))
    axs[1, 1].annotate(f"cap {HACK['theta_cap']}", xy=(0.45, HACK["theta_cap"]),
                       xycoords=("axes fraction", "data"), fontsize=6, color=MUTED,
                       va="bottom")
    for ax in axs.flat:
        ax.set_xlabel("ES step", labelpad=1)
        _grid(ax, "y")
    fig.legend(handles=[plt.Line2D([], [], color=c, lw=2, label=l)
                        for l, _, c in arms], loc="upper center", ncol=2,
               fontsize=6.5, bbox_to_anchor=(0.5, 1.04))
    _save(fig, "fig3_hacking_coda", png_only)


# ---------------------------------------------------------------------------
# Fig A1 — trajectory small multiples: 6 cells, all seeds, both arms
# ---------------------------------------------------------------------------
def figA1(png_only):
    # grouped by task: one task per row, LFM left / Qwen right
    fig, axs = plt.subplots(3, 2, figsize=(5.4, 5.2),
                            gridspec_kw=dict(hspace=0.55, wspace=0.28))
    for row, keys in zip(axs, TASK_GRID):
        for ax, key in zip(row, keys):
            cell = cell_by_key(key)
            for arm, color in (("grpo", C_GRPO), ("es", C_ES)):
                spec = cell[arm]
                for s in range(cell["seeds"]):
                    x, y = curve(spec["evals"](s), spec["runs"][s])
                    if not len(x):
                        continue
                    ax.plot(x / x.max(), y, color=color, lw=1.4,
                            alpha=1.0 if cell["seeds"] == 1 else 0.75)
                # pre-registered checkpoint marker (seed-mean); dark ring keeps
                # it visible against any panel background
                ds = [seed_delta(cell, arm, s) for s in range(cell["seeds"])]
                ds = [d for d in ds if d is not None]
                x, _ = curve(spec["evals"](0), spec["runs"][0])
                if ds and len(x):
                    pr = spec["prereg"]
                    numbered = [int(v) for v in x]
                    px = (_ckpt_step(pr, sorted(set(numbered[:-1])) or numbered)
                          if pr == "checkpoint-final" else int(pr.split("-")[-1]))
                    ax.scatter([min(px / x.max(), 1.0)], [np.mean(ds)], s=30,
                               c=color, zorder=5, edgecolors=INK, linewidths=0.7)
            ax.axhline(0, color=AXIS, lw=0.8)
            title = cell["label"] + (" (single seed)" if cell["seeds"] == 1 else "")
            ax.set_title(title, loc="left")
            _grid(ax, "y")
    for ax in axs[-1]:
        ax.set_xlabel("training fraction")
    for ax in axs[:, 0]:
        ax.set_ylabel("$\\Delta$ held-out reward")
    handles = [plt.Line2D([], [], color=C_GRPO, lw=1.6, label="GRPO"),
               plt.Line2D([], [], color=C_ES, lw=1.6, label="ES"),
               plt.Line2D([], [], color=INK2, lw=0, marker="o", ms=5,
                          markeredgecolor=INK, markeredgewidth=0.7,
                          label="pre-registered ckpt (seed mean)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=7,
               bbox_to_anchor=(0.5, 1.02))
    _save(fig, "figA1_trajectories", png_only)


# ---------------------------------------------------------------------------
# Fig A2 — exact-match dumbbells (delta accuracy at the pre-registered ckpts)
# ---------------------------------------------------------------------------
def figA2(png_only):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ys = np.arange(len(CELLS))[::-1]
    for y, cell in zip(ys, CELLS):
        pt = {}
        for arm in ("grpo", "es"):
            ds = [seed_delta(cell, arm, s, field="accuracy") for s in range(cell["seeds"])]
            ds = [d for d in ds if d is not None]
            if ds:
                pt[arm] = float(np.mean(ds))
        if len(pt) == 2:
            ax.plot([pt["grpo"], pt["es"]], [y, y], color=AXIS, lw=2.0, zorder=2)
            ax.scatter([pt["grpo"]], [y], c=C_GRPO, s=26, zorder=3,
                       edgecolors="white", linewidths=1.0)
            ax.scatter([pt["es"]], [y], c=C_ES, s=26, zorder=3,
                       edgecolors="white", linewidths=1.0)
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    sep = (ys[2] + ys[3]) / 2  # same dense | gated split as fig 1
    ax.axhline(sep, color=AXIS, lw=1.0, ls=(0, (4, 2)), zorder=0)
    ax.annotate("dense", xy=(1.02, ys[1] + 0.5), xycoords=("axes fraction", "data"),
                ha="left", va="center", fontsize=6, color=MUTED, style="italic")
    ax.annotate("gated", xy=(1.02, ys[4] + 0.5), xycoords=("axes fraction", "data"),
                ha="left", va="center", fontsize=6, color=MUTED, style="italic")
    ax.set_yticks(ys)
    ax.set_yticklabels([c["label"] for c in CELLS], fontsize=7.5)
    ax.set_xlabel("$\\Delta$ exact-match vs base")
    ax.scatter([], [], c=C_GRPO, s=26, label="GRPO")
    ax.scatter([], [], c=C_ES, s=26, label="ES")
    ax.legend(loc="lower right")
    _grid(ax)
    _save(fig, "figA2_exact_dumbbell", png_only)


# ---------------------------------------------------------------------------
# Fig A3 — theta_dev diagnostics for all ES arms (+ lr-3e-4 cap-pinned, shuffle)
# ---------------------------------------------------------------------------
def figA3(png_only):
    # same task-per-row grid as A1 (LFM left / Qwen right)
    fig, axs = plt.subplots(3, 2, figsize=(5.4, 5.0),
                            gridspec_kw=dict(hspace=0.55, wspace=0.28))
    for row, keys in zip(axs, TASK_GRID):
        for ax, key in zip(row, keys):
            cell = cell_by_key(key)
            for s in range(cell["seeds"]):
                h = history(cell["es"]["runs"][s])
                if h:
                    ax.plot(h["step"], h["theta_dev"], color=C_ES, lw=1.4,
                            alpha=0.8, label="ES" if s == 0 else None)
            if cell["shuffle"]:
                h = history(cell["shuffle"]["run"])
                if h:
                    ax.plot(h["step"], h["theta_dev"], color=C_SHUF, lw=1.4,
                            label="shuffle")
            if cell["key"] == "countdown_lfm":  # the cap-pinned overdrive run
                h = history(f"{O}/prime_countdown_sweep/es_v2_greedy_lr3e4_s0")
                if h:
                    ax.plot(h["step"], h["theta_dev"], color=C_BAD, lw=1.4,
                            label="lr $3{\\times}10^{-4}$ (this cell only)")
            ax.axhline(cell["theta_cap"], color=AXIS, lw=1.0, ls=(0, (4, 2)))
            ax.annotate(f"cap {cell['theta_cap']}", xy=(0.02, cell["theta_cap"]),
                        xycoords=("axes fraction", "data"), fontsize=6,
                        color=MUTED, va="bottom")
            title = cell["label"] + (" (single seed)" if cell["seeds"] == 1 else "")
            ax.set_title(title, loc="left")
            ax.legend(loc="lower right", fontsize=6)
            _grid(ax, "y")
    for ax in axs[-1]:
        ax.set_xlabel("ES step")
    for ax in axs[:, 0]:
        ax.set_ylabel("$\\theta_{dev}$")
    _save(fig, "figA3_theta_dev", png_only)


# ---------------------------------------------------------------------------
# Fig A4 — cost: tokens / wall-clock / peak VRAM per arm, faceted by cell
# ---------------------------------------------------------------------------
def figA4(png_only):
    metrics = [("num_tokens", 1e6, "generated tokens (M)"),
               ("train_runtime", 3600.0, "wall-clock (h)"),
               ("peak_vram_bytes", 2**30, "peak VRAM (GB)")]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.3),
                            gridspec_kw=dict(wspace=0.55))
    ys = np.arange(len(CELLS))[::-1]
    for ax, (key, div, label) in zip(axs, metrics):
        for y, cell in zip(ys, CELLS):
            for arm, color, off in (("grpo", C_GRPO, +0.2), ("es", C_ES, -0.2)):
                vals = [b[key] / div for b in
                        (token_budget(r) for r in cell[arm]["runs"]) if b and key in b]
                if vals:
                    v = float(np.mean(vals))
                    ax.barh(y + off, v, height=0.36, color=color,
                            zorder=3, edgecolor="white", linewidth=0.5)
                    # value label at the bar end — many bars are tiny relative
                    # to the panel's max, so the number carries the comparison
                    ax.annotate(f"{v:.0f}" if v >= 10 else f"{v:.1f}",
                                xy=(v, y + off), xytext=(2, 0),
                                textcoords="offset points", va="center",
                                fontsize=5.5, color=INK2, zorder=4)
        ax.set_yticks(ys)
        # every panel gets row labels (short codes off the first panel)
        ax.set_yticklabels([c["label"] if ax is axs[0] else c["short"]
                            for c in CELLS], fontsize=7 if ax is axs[0] else 6)
        ax.set_xlabel(label)
        ax.margins(x=0.14)
        _grid(ax)
    from matplotlib.patches import Patch
    axs[0].legend(handles=[Patch(color=C_GRPO, label="GRPO"),
                           Patch(color=C_ES, label="ES")],
                  loc="upper right", fontsize=6.5)
    _save(fig, "figA4_cost", png_only)


# ---------------------------------------------------------------------------
# Cross-check printout — must reproduce the 05_results.tex table
# ---------------------------------------------------------------------------
def crosscheck():
    print("\ncross-check vs report_sections/05_results.tex "
          "(Delta held-out reward at pre-registered ckpts):")
    print(f"{'cell':<18}{'GRPO':>16}{'ES':>16}{'recov (paper)':>16}")
    for cell in CELLS:
        row = {}
        for arm in ("grpo", "es"):
            ds = [seed_delta(cell, arm, s) for s in range(cell["seeds"])]
            ds = [d for d in ds if d is not None]
            if ds:
                m = np.mean(ds)
                sd = np.std(ds, ddof=1) if len(ds) > 1 else float("nan")
                row[arm] = f"+{m:.4f}±{sd:.3f}" if len(ds) > 1 else f"+{m:.4f}"
            else:
                row[arm] = "MISSING"
        print(f"{cell['key']:<18}{row['grpo']:>16}{row['es']:>16}"
              f"{cell['recovery']:>16}")


FIGS = {"fig1": fig1, "fig2": fig2, "fig3": fig3,
        "figA1": figA1, "figA2": figA2, "figA3": figA3, "figA4": figA4}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", help="comma-separated subset, e.g. fig1,fig3")
    ap.add_argument("--png-only", action="store_true", help="skip PDF output")
    args = ap.parse_args()
    todo = args.only.split(",") if args.only else list(FIGS)
    for name in todo:
        if name not in FIGS:
            ap.error(f"unknown figure {name!r}; choose from {', '.join(FIGS)}")
        print(f"[{name}]")
        FIGS[name](args.png_only)
    crosscheck()


if __name__ == "__main__":
    main()
