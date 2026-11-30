#!/usr/bin/env python3
"""Figures of the paper.

  python figures/make_figures.py --drift-report raw_stats/raw_report.md \
      --signatures paper_results/signatures.md --confusions paper_results/confusions.csv --out figures/

Fig. 1  drift per packet position and per class        (from drift/raw_stats.py)
Fig. 2  architecture diagram
Fig. 3  accuracy per week, 102 services                  (values of Table 1; published rows from Luxemburk et al.)
Fig. S1 signatures and largest W-46 confusions           (from protosig.py --stage paper)
"""
import argparse, os, re
ap = argparse.ArgumentParser()
ap.add_argument("--drift-report", default="raw_stats/raw_report.md")
ap.add_argument("--signatures", default="paper_results/signatures.md")
ap.add_argument("--confusions", default="paper_results/confusions.csv")
ap.add_argument("--out", default="figures")
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C45, C46, C47, CC = "#9ecae1", "#3182bd", "#08519c", "#bdbdbd"
txt = open(A.drift_report).read()
# ---- Fig 1a: PSI per packet position ----
sec = txt.split("### D2.")[1].split("## E.")[0]
rows = [l for l in sec.splitlines() if re.match(r"\| \d+ \|", l)]
pos, cli, srv = [], [], []
for l in rows:
    c = [x.strip() for x in l.strip("|").split("|")]
    pos.append(int(c[0])); cli.append([float(v) for v in c[1:4]]); srv.append([float(v) for v in c[4:7]])
pos, cli, srv = np.array(pos), np.array(cli), np.array(srv)
# ---- Fig 1b: server bytes in packets 1-8, W44 vs W46, per class ----
secE = txt.split("## E.")[1].split("Average over")[0]
cls = []
for l in secE.splitlines():
    if l.startswith("| ") and not l.startswith("| Class") and not l.startswith("|---"):
        c = [x.strip() for x in l.strip("|").split("|")]
        b = [int(v.replace(",", "")) for v in c[8].split("/")]
        cls.append((c[0], float(c[1].rstrip("%")), b))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.25, 1]))
a = ax[0]
a.plot(pos, srv[:, 0], "-o", ms=3, lw=1.8, color="#08519c", label="server sizes, W-45 (development)")
a.plot(pos, cli[:, 0], "-", lw=1.4, color="#636363", label="client sizes, W-45")
a.plot(pos, srv[:, 1], ":", lw=1.0, color="#9ecae1", label="server sizes, W-46 (post hoc)")
a.plot(pos, srv[:, 2], ":", lw=1.0, color="#6baed6", label="server sizes, W-47 (post hoc)")
a.set_yscale("symlog", linthresh=0.05); a.set_ylim(0, 3)
a.axhline(0.25, color="#d62728", lw=0.7, ls="--"); a.text(29.5, 0.27, "PSI 0.25", color="#d62728", fontsize=7, ha="right")
a.set_xlabel("Packet position in the flow"); a.set_ylabel("PSI against W-44")
a.set_xticks([1, 4, 8, 12, 16, 20, 25, 30]); a.legend(fontsize=6.3, frameon=False, loc="upper right")
a.set_title("a", loc="left", fontweight="bold")
b = ax[1]
sel = [x for x in cls if x[1] >= 0.5]
sel.sort(key=lambda x: (x[2][1] - x[2][0]))
names = [x[0] for x in sel]; d = [x[2][1] - x[2][0] for x in sel]
colors = ["#3182bd" if (n.startswith("google") or n == "youtube") else CC for n in names]
b.barh(range(len(names)), d, color=colors)
b.set_yticks(range(len(names))); b.set_yticklabels(names, fontsize=6.3)
b.set_xlabel("Server bytes in packets 1-8:\nW-45 minus W-44 (median, bytes)"); b.axvline(0, color="k", lw=0.6)
b.set_title("b", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(os.path.join(A.out, "fig1_drift.png"), dpi=300); plt.close(fig)
print("fig1 classes", len(names))

# ---- Fig 2: architecture ----
fig, ax = plt.subplots(figsize=(7.6, 3.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")
def box(x, y, w, h, t, fc="#f0f0f0", ec="#636363", fs=7.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
def arr(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#404040"))
box(1, 30, 14, 12, "First 30 packets:\nsize, direction,\ntime gap", "#ffffff")
box(1, 3, 14, 10, "8 flow fields and\n4 packet histograms\n(8 bins each)", "#ffffff")
box(19, 37, 17, 7, "Stable view: gaps,\ndirections, client sizes,\nexact-size tokens", "#deebf7", "#3182bd")
box(19, 26, 17, 7, "Volatile view: server\nsizes, 50-byte tokens,\ngated by switch m", "#fee6ce", "#e6550d")
box(19, 3, 17, 10, "Flow fields; byte counts\nand server histogram\ngated by switch m", "#f0f0f0")
box(40, 37, 14, 7, "Dilated residual\nConv1D, d=1,2,4,8", "#deebf7", "#3182bd")
box(40, 26, 14, 7, "Dilated residual\nConv1D, d=1,2,4,8", "#fee6ce", "#e6550d")
box(40, 4, 14, 8, "Two dense\nlayers", "#f0f0f0")
box(58, 30, 12, 10, "Attention\npooling and\nmax pooling", "#f0f0f0")
box(73, 15, 12, 11, "Dense layers,\n128-d unit\nembedding z", "#f0f0f0")
box(88, 27, 11, 16, "Class\nsignatures\nK_c = 2-23\nper class;\ncos(z, p_ck)", "#e5f5e0", "#31a354")
box(88, 3, 11, 13, "Class scores\nand prediction\n(optional prior\ncorrection)", "#ffffff")
arr(15, 37, 19, 40); arr(15, 35, 19, 30); arr(15, 8, 19, 8)
arr(36, 40.5, 40, 40.5); arr(36, 29.5, 40, 29.5); arr(36, 8, 40, 8)
arr(54, 40, 58, 37); arr(54, 30, 58, 33)
arr(70, 34, 73, 23); arr(54, 8, 73, 18)
arr(85, 22, 88, 32); arr(93.5, 27, 93.5, 16)
ax.text(27.5, 24.2, "Training only: m = 0 for 30% of flows;\nnon-full server sizes in packets 3-8 shifted by up to ±150 B",
        ha="center", va="top", fontsize=6.8, color="#a63603")
fig.tight_layout(); fig.savefig(os.path.join(A.out, "fig2_architecture.png"), dpi=300); plt.close(fig)


# ---- Fig 3: accuracy per week (102 services; values of Table 1) ----
W = ["W-45", "W-46", "W-47"]
lines = [
 ("Multimodal CNN, packets 1-8 kept (published)", [86.27,72.79,72.35], "#bdbdbd", "--", "s", 1.0),
 ("LightGBM, packets 1-8 kept (published)", [87.34,77.89,76.88], "#969696", "--", "^", 1.0),
 ("Multimodal CNN, packets 1-8 zeroed (published)", [87.96,84.81,84.32], "#525252", "-", "s", 1.0),
 ("LightGBM, packets 1-8 zeroed (published)", [87.40,83.81,83.09], "#252525", "-", "^", 1.0),
 ("Cross-attention transformer (retrained)", [83.54,69.02,67.99], "#fdae6b", "--", "D", 1.0),
 ("Transformer + drift-aware scheme", [89.31,86.39,85.94], "#e6550d", "-", "D", 1.2),
 ("ProtoSig (mean of 3 seeds)", [90.00,87.03,86.51], "#08519c", "-", "o", 2.0),
 ("ProtoSig, ensemble of 3", [90.53,87.70,87.19], "#3182bd", ":", "o", 1.6),
]
fig, ax = plt.subplots(figsize=(7.0, 3.0))
for lab, v, c, ls, mk, lw in lines:
    ax.plot(W, v, ls, marker=mk, ms=4, color=c, lw=lw, label=lab)
ax.axvspan(-0.25, 0.25, color="#f0f0f0", zorder=0); ax.text(0, 91.3, "development week", ha="center", fontsize=7, color="#636363")
ax.set_ylabel("Accuracy, 102 services (%)"); ax.set_ylim(66, 92.5); ax.set_xlim(-0.3, 2.3)
ax.legend(fontsize=6.8, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
fig.tight_layout(); fig.savefig(os.path.join(A.out, "fig3_weeks.png"), dpi=300); plt.close(fig)

# ---- Fig. S1: signatures and confusions ----
sig = open(A.signatures).read()
def row(cls, k):
    for l in sig.splitlines():
        c = [x.strip() for x in l.strip("|").split("|")]
        if len(c) > 6 and c[0] == cls and c[3] == str(k):
            return [int(x) for x in c[5].split()], c[4]
    raise KeyError(cls)
ex = [("apple-privaterelay", 0, "Apple Private Relay, K = 2"), ("instagram", 0, "Instagram, K = 5"),
      ("google-www", 3, "Google web, signature 1 of 20"), ("google-www", 11, "Google web, signature 2 of 20")]
fig = plt.figure(figsize=(7.4, 3.8))
gs = fig.add_gridspec(4, 2, width_ratios=[1, 0.85], hspace=0.75, wspace=0.95, left=0.08, right=0.98)
for i, (cls, k, title) in enumerate(ex):
    a = fig.add_subplot(gs[i, 0])
    s, share = row(cls, k)
    x = np.arange(1, len(s) + 1)
    a.bar(x, s, color=["#3182bd" if v > 0 else "#e6550d" for v in s], width=0.75)
    a.axhline(0, color="k", lw=0.5); a.set_xlim(0.4, 12.6); a.set_ylim(-1500, 1500)
    a.set_yticks([-1200, 0, 1200]); a.tick_params(labelsize=6); a.set_xticks(range(1, 13))
    a.set_title(f"{title}; {share} of its flows", fontsize=6.5, loc="left", pad=2)
    if i < 3: a.set_xticklabels([])
    else: a.set_xlabel("Packet position (client +, server \u2212, bytes)", fontsize=7)
    if i == 0: a.text(-0.18, 1.3, "a", transform=a.transAxes, fontweight="bold", fontsize=10)
b = fig.add_subplot(gs[:, 1])
conf = [l.split(",") for l in open(A.confusions).read().splitlines()[1:]]
conf = [c for c in conf if c[0] == "W-2022-46"][:10]
labs = [f"{c[1]} \u2192 {c[2]}" for c in conf]; vals = [100 * float(c[4]) for c in conf]
cols = ["#3182bd" if c[1].startswith("google") or c[1] == "youtube" else "#969696" for c in conf]
yy = np.arange(len(labs))[::-1]
b.barh(yy, vals, color=cols); b.set_yticks(yy); b.set_yticklabels(labs, fontsize=6)
b.set_xlabel("Share of the true class, W-46 (%)", fontsize=7); b.tick_params(axis="x", labelsize=6.5)
fig.text(0.53, 0.955, "b", fontweight="bold", fontsize=10)
fig.savefig(os.path.join(A.out, "figS1_signatures_confusions.png"), dpi=300, bbox_inches="tight"); plt.close(fig)
print("figures written to", A.out)
