#!/usr/bin/env python3
"""
class_stats.py - what separates the classes? (raw CSV files, analysis for model design)
=======================================================================================

raw_stats.py measured how the data CHANGES between weeks.  This script measures what makes the
105 classes DIFFERENT from each other, which is what a model has to learn:

  A. Class profiles        per class: flows, typical length, duration, bytes, round trips, how many
                           distinct first-4-packet patterns it uses (how many "signatures" it needs)
  B. Information per input mutual information between each raw input and the class: signed size,
                           direction and time gap at every packet position, the flow fields and the
                           PHIST histograms (which inputs carry the class identity?)
  C. How many packets      a random forest trained on W-44 using only the first k packets
                           (k = 2, 4, 6, 8, 10, 15, 20, 30): accuracy in W-44 and in W-45/46/47
  D. Which input groups    the same forest with input groups switched on/off (sizes, directions,
                           time gaps, flow fields, PHIST), in W-44 and in the later weeks
  E. Confusable classes    the most confused class pairs in W-44, and groups of classes that the
                           forest cannot tell apart (connected by >= 15 % confusion)
  F. Per-class recall      W-44 vs W-46: which classes the forest loses under drift

The forest is a quick, transparent probe (not the final model): balanced training sample from W-44,
evaluation on held-out W-44 flows and on samples of the later weeks.

Usage
-----
  python class_stats.py --data-root dataset                 # reads the CSVs (2 % sample)
  python class_stats.py --load-sample class_stats/sample.npz           # reuse the saved sample
Needs raw_stats.py in the same folder.  Output: class_stats/class_report.md (+ csv files).
"""
import argparse, os, sys, time
from collections import Counter, defaultdict
from multiprocessing import Pool
import numpy as np
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import raw_stats as rs   # noqa: E402

T = rs.T
log = rs.log


def collect(a):
    wd = rs.week_dirs(a.data_root)
    jobs = []
    for w in rs.WEEKS:
        for f in rs.files_of(wd[w]):
            jobs.append((w, f, a.frac, a.seed * 1000 + len(jobs), a.chunk, a.max_rows_per_file))
    if not jobs:
        raise SystemExit("no csv files found - check --data-root")
    parts = defaultdict(list)
    t0 = time.time()
    with Pool(min(a.workers, len(jobs))) as pool:
        for j, (w, path, n, _, out) in enumerate(pool.imap_unordered(rs.process_file, jobs), 1):
            if out:
                parts[w].append(out)
            log(f"  [{j}/{len(jobs)}] {w} {os.path.basename(path)}: {n:,} flows read ({(time.time() - t0) / 60:.1f} min)")
    S = {}
    for w in rs.WEEKS:
        if parts[w]:
            S[w] = {k: np.concatenate([p[k] for p in parts[w]]) for k in parts[w][0]}
    return S


def features(r, k=T, use=("size", "dir", "gap", "flow", "phist")):
    """Raw inputs as a matrix: per packet signed size / direction / log gap (first k), flow fields, PHIST."""
    n = len(r["app"])
    cols, names = [], []
    d = r["dirs"][:, :k].astype(np.float32); s = r["sizes"][:, :k].astype(np.float32)
    if "size" in use:
        cols.append(np.where(d != 0, s * np.where(d == 0, 1, d), 0)); names += [f"size{t + 1}" for t in range(k)]
    if "dir" in use:
        cols.append(d); names += [f"dir{t + 1}" for t in range(k)]
    if "gap" in use:
        g = np.nan_to_num(np.log1p(np.maximum(r["ipt"][:, :k], 0)), nan=-1.0); g[d == 0] = -1.0
        cols.append(g); names += [f"gap{t + 1}" for t in range(k)]
    if "flow" in use:
        cols.append(np.nan_to_num(np.log1p(np.abs(r["num"])), nan=0.0)); names += list(rs.NUM)
    if "phist" in use:
        h = r["hist"].reshape(n, -1); cols.append(h)
        names += [f"{c.replace('PHIST_', '')}_{b + 1}" for c in rs.HIST for b in range(8)]
    return np.concatenate(cols, 1).astype(np.float32), names


def mutual_info(x, y, C, bins=32):
    """I(X;Y)/H(Y) with X discretised into quantile bins (or its own values when few)."""
    u = np.unique(x)
    if len(u) <= bins:
        xb = np.searchsorted(u, x)
    else:
        e = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1))[1:-1])
        xb = np.searchsorted(e, x, side="right")
    nb = xb.max() + 1
    joint = np.bincount(xb * C + y, minlength=nb * C).reshape(nb, C).astype(float)
    p = joint / joint.sum(); px = p.sum(1, keepdims=True); py = p.sum(0, keepdims=True)
    nz = p > 0
    mi = np.sum(p[nz] * np.log2(p[nz] / (px @ py)[nz]))
    hy = -np.sum(py[py > 0] * np.log2(py[py > 0]))
    return float(mi / hy)


def balanced_idx(y, cap, rng):
    out = []
    for c in np.unique(y):
        i = np.where(y == c)[0]
        out.append(i if len(i) <= cap else rng.choice(i, cap, replace=False))
    return np.sort(np.concatenate(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=os.environ.get("CESNET_QUIC22_ROOT", "dataset"))
    ap.add_argument("--out", default="class_stats")
    ap.add_argument("--frac", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=min(28, max(2, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--chunk", type=int, default=500000)
    ap.add_argument("--max-rows-per-file", type=int, default=0)
    ap.add_argument("--load-sample", default=None, help="reuse a sample.npz saved by an earlier run")
    ap.add_argument("--cap", type=int, default=2000, help="training flows per class for the forest probe")
    ap.add_argument("--eval-rows", type=int, default=150000, help="flows per week used for evaluation")
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score

    if a.load_sample:
        z = np.load(a.load_sample, allow_pickle=True)
        S = {w: {k.split("|", 1)[1]: z[k] for k in z.files if k.startswith(w + "|")} for w in rs.WEEKS}
        S = {w: v for w, v in S.items() if v}
        log(f"loaded sample {a.load_sample}")
    else:
        S = collect(a)
        np.savez(os.path.join(a.out, "sample.npz"), **{f"{w}|{k}": v for w, d in S.items() for k, v in d.items()})
        log(f"saved sample to {os.path.join(a.out, 'sample.npz')} (reuse with --load-sample)")
    weeks = [w for w in rs.WEEKS if w in S]
    ref, later = weeks[0], weeks[1:]
    classes = sorted(set(S[ref]["app"]))
    cid = {c: i for i, c in enumerate(classes)}
    C = len(classes)
    Y = {w: np.array([cid.get(c, -1) for c in S[w]["app"]]) for w in weeks}
    for w in weeks:                                   # drop classes unseen in W-44 (none expected)
        keep = Y[w] >= 0
        S[w] = {k: v[keep] for k, v in S[w].items()}; Y[w] = Y[w][keep]
    r0 = S[ref]
    L = ["# What separates the classes? (raw CSV data, W-44 unless stated)", "",
         f"Sample: {', '.join(f'{w} {len(Y[w]):,}' for w in weeks)} flows ({100 * a.frac:g}% of each file). "
         f"{C} classes.", ""]

    # ================= A. class profiles =================
    log("A class profiles")
    rowsA = []
    for c in range(C):
        i = np.where(Y[ref] == c)[0]
        if len(i) == 0:
            continue
        num = r0["num"][i]
        npk = (r0["dirs"][i] != 0).sum(1)
        sig = (r0["dirs"][i, :4].astype(np.int32) * r0["sizes"][i, :4].astype(np.int32))
        cnt = Counter(map(tuple, sig.tolist()))
        cs = np.cumsum(sorted(cnt.values(), reverse=True)) / len(i)
        n80 = int(np.searchsorted(cs, 0.8) + 1)
        rowsA.append(dict(c=classes[c], n=len(i), share=len(i) / len(Y[ref]), pkts=np.median(npk), full=(npk == 30).mean(),
                          dur=np.nanmedian(num[:, 0]), bf=np.nanmedian(num[:, 1]), br=np.nanmedian(num[:, 2]),
                          rt=np.nanmedian(num[:, 6]), top=cs[0], n80=n80, npat=len(cnt),
                          cl=(r0["dirs"][i] == 1).sum() / max(1, (r0["dirs"][i] != 0).sum())))
    rowsA.sort(key=lambda r: -r["share"])
    L += ["## A. Class profiles (W-44)", "",
          "Patterns = distinct first-4-packet signed-size patterns in the sample; 'for 80%' = how many of the most common "
          "patterns cover 80% of the class's flows (a rough count of the signatures the class needs).", "",
          "| Class | Share | Median packets (of 30) | All 30 | Duration s | Bytes fwd / rev | Round trips | Client pkt share "
          "| Top pattern | Patterns | Patterns for 80% |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rowsA:
        L.append(f"| {r['c']} | {100 * r['share']:.2f}% | {r['pkts']:.0f} | {100 * r['full']:.0f}% | {r['dur']:.2f} | "
                 f"{r['bf']:,.0f} / {r['br']:,.0f} | {r['rt']:.0f} | {100 * r['cl']:.0f}% | {100 * r['top']:.0f}% | {r['npat']} | {r['n80']} |")
    n80s = np.array([r["n80"] for r in rowsA])
    L += ["", f"Patterns needed for 80% of a class: median {np.median(n80s):.0f}, 25-75% range {np.percentile(n80s, 25):.0f}-"
          f"{np.percentile(n80s, 75):.0f}, max {n80s.max()}.", ""]
    with open(os.path.join(a.out, "class_profiles.csv"), "w") as f:
        f.write("class,share,median_packets,all30,duration,bytes_fwd,bytes_rev,roundtrips,client_share,top_pattern,patterns,patterns_80\n")
        for r in rowsA:
            f.write(f"{r['c']},{r['share']:.6f},{r['pkts']},{r['full']:.4f},{r['dur']:.4f},{r['bf']:.0f},{r['br']:.0f},{r['rt']},"
                    f"{r['cl']:.4f},{r['top']:.4f},{r['npat']},{r['n80']}\n")

    # ================= B. mutual information =================
    log("B mutual information")
    bi = balanced_idx(Y[ref], 3000, rng)                # balanced, so frequent classes do not dominate
    X0, names = features({k: v[bi] for k, v in r0.items()})
    y0 = Y[ref][bi]
    mi = np.array([mutual_info(X0[:, j], y0, C) for j in range(X0.shape[1])])
    L += ["## B. How much class information each raw input carries", "",
          "Normalised mutual information I(input; class) / H(class) on a class-balanced W-44 sample "
          "(0 = says nothing about the class, 1 = identifies it alone).", "",
          "| Packet | Signed size | Direction | Time gap |", "|---|---|---|---|"]
    for t in range(T):
        L.append(f"| {t + 1} | {mi[names.index(f'size{t + 1}')]:.3f} | {mi[names.index(f'dir{t + 1}')]:.3f} | "
                 f"{mi[names.index(f'gap{t + 1}')]:.3f} |")
    L += ["", "| Flow field / histogram bin | MI |", "|---|---|"]
    other = [j for j, n in enumerate(names) if not n[:3] in ("siz", "dir", "gap")]
    for j in sorted(other, key=lambda j: -mi[j]):
        L.append(f"| {names[j]} | {mi[j]:.3f} |")
    with open(os.path.join(a.out, "mutual_info.csv"), "w") as f:
        f.write("input,mi\n")
        for n, v in zip(names, mi):
            f.write(f"{n},{v:.5f}\n")
    L.append("")

    # ================= C/D. forest probes =================
    def fit_eval(k=T, use=("size", "dir", "gap", "flow", "phist"), keep_model=False):
        tr = balanced_idx(Y[ref], a.cap, rng)
        hold = np.setdiff1d(np.arange(len(Y[ref])), tr)
        hold = hold if len(hold) <= a.eval_rows else rng.choice(hold, a.eval_rows, replace=False)
        Xtr, _ = features({kk: v[tr] for kk, v in r0.items()}, k, use)
        m = RandomForestClassifier(n_estimators=a.trees, min_samples_leaf=2, max_features="sqrt", n_jobs=-1,
                                   random_state=a.seed).fit(Xtr, Y[ref][tr])
        res, preds = {}, {}
        for w in weeks:
            idx = hold if w == ref else (np.arange(len(Y[w])) if len(Y[w]) <= a.eval_rows
                                          else rng.choice(len(Y[w]), a.eval_rows, replace=False))
            X, _ = features({kk: v[idx] for kk, v in S[w].items()}, k, use)
            p = m.predict(X)
            res[w] = (float((p == Y[w][idx]).mean()), float(f1_score(Y[w][idx], p, average="macro")))
            preds[w] = (Y[w][idx], p)
        return (res, preds, m) if keep_model else res

    log("C accuracy vs number of packets")
    L += ["## C. How many packets are needed? (random forest on all inputs of the first k packets + flow fields + PHIST)", "",
          f"Balanced training on W-44 ({a.cap} flows per class); accuracy / macro-F1 on held-out W-44 flows and on the later weeks.", "",
          "| First k packets | " + " | ".join(weeks) + " |", "|---|" + "---|" * len(weeks)]
    for k in (2, 4, 6, 8, 10, 15, 20, 30):
        r = fit_eval(k)
        L.append(f"| {k} | " + " | ".join(f"{100 * r[w][0]:.1f} / {100 * r[w][1]:.1f}" for w in weeks) + " |")
        log(f"   k={k}: " + ", ".join(f"{w} {100 * r[w][0]:.1f}" for w in weeks))
    L += ["", "Same, packet sequence only (no flow fields, no PHIST):", "",
          "| First k packets | " + " | ".join(weeks) + " |", "|---|" + "---|" * len(weeks)]
    for k in (4, 10, 30):
        r = fit_eval(k, ("size", "dir", "gap"))
        L.append(f"| {k} | " + " | ".join(f"{100 * r[w][0]:.1f} / {100 * r[w][1]:.1f}" for w in weeks) + " |")
    L.append("")

    log("D input groups")
    groups = [("sizes + directions", ("size", "dir")), ("time gaps + directions", ("gap", "dir")),
              ("directions only", ("dir",)), ("flow fields only", ("flow",)), ("PHIST only", ("phist",)),
              ("sequence (sizes, dirs, gaps)", ("size", "dir", "gap")),
              ("sequence + flow fields", ("size", "dir", "gap", "flow")),
              ("everything", ("size", "dir", "gap", "flow", "phist"))]
    L += ["## D. Which input groups matter, in-week and under drift (all 30 packets)", "",
          "| Inputs | " + " | ".join(weeks) + " | Drop W-44 -> " + (later[1] if len(later) > 1 else later[-1]) + " |",
          "|---|" + "---|" * (len(weeks) + 1)]
    full_res = None
    for name, use in groups:
        if use == groups[-1][1]:
            full_res, full_pred, model = fit_eval(T, use, keep_model=True)
            r = full_res
        else:
            r = fit_eval(T, use)
        tgt = later[1] if len(later) > 1 else later[-1]
        L.append(f"| {name} | " + " | ".join(f"{100 * r[w][0]:.1f} / {100 * r[w][1]:.1f}" for w in weeks)
                 + f" | {100 * (r[tgt][0] - r[ref][0]):+.1f} |")
        log(f"   {name}: " + ", ".join(f"{w} {100 * r[w][0]:.1f}" for w in weeks))
    imp = model.feature_importances_
    _, fnames = features({k: v[:2] for k, v in r0.items()})
    L += ["", "Most important inputs of the full forest (impurity importance):", "", "| Input | Importance |", "|---|---|"]
    for j in np.argsort(-imp)[:25]:
        L.append(f"| {fnames[j]} | {imp[j]:.4f} |")
    L.append("")

    # ================= E. confusions =================
    log("E confusable classes")
    yt, yp = full_pred[ref]
    cm = np.zeros((C, C)); np.add.at(cm, (yt, yp), 1)
    rown = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    pairs = [(rown[i, j], i, j) for i in range(C) for j in range(C) if i != j and rown[i, j] > 0]
    pairs.sort(reverse=True)
    L += ["## E. Confusable classes (full forest, held-out W-44)", "",
          "| True class | Predicted as | Share of the true class |", "|---|---|---|"]
    for v, i, j in pairs[:30]:
        L.append(f"| {classes[i]} | {classes[j]} | {100 * v:.1f}% |")
    parent = list(range(C))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for v, i, j in pairs:
        if v >= 0.15:
            parent[find(i)] = find(j)
    grp = defaultdict(list)
    for c in range(C):
        grp[find(c)].append(c)
    big = sorted([g for g in grp.values() if len(g) > 1], key=len, reverse=True)
    L += ["", "Groups of classes linked by >= 15% confusion (candidates for a hierarchical model or for extra signatures):", ""]
    for g in big:
        within = cm[np.ix_(g, g)].sum() - np.trace(cm[np.ix_(g, g)])
        L.append(f"- ({len(g)} classes, {100 * cm[g].sum() / cm.sum():.1f}% of flows, {100 * within / max(1, cm[g].sum()):.1f}% "
                 f"of their flows confused inside the group): " + ", ".join(classes[c] for c in g))
    acc_grp = None
    if big:
        gid = np.arange(C)
        for k_, g in enumerate(big):
            gid[g] = C + k_
        acc_grp = {w: float((gid[full_pred[w][0]] == gid[full_pred[w][1]]).mean()) for w in weeks}
        L += ["", "Accuracy if each group counted as one class: " + ", ".join(f"{w} {100 * acc_grp[w]:.1f}%" for w in weeks)]
    L.append("")

    # ================= F. per-class recall =================
    log("F per-class recall")
    tgt = later[1] if len(later) > 1 else later[-1]
    def recall(w):
        t, p = full_pred[w]
        return np.array([((p == c) & (t == c)).sum() / max(1, (t == c).sum()) for c in range(C)]), np.bincount(t, minlength=C)
    r44, n44 = recall(ref); rt_, nt = recall(tgt)
    rowsF = [(rt_[c] - r44[c], c) for c in range(C) if n44[c] >= 30 and nt[c] >= 30]
    rowsF.sort()
    L += [f"## F. Per-class recall of the full forest: W-44 vs {tgt} (classes with >= 30 evaluated flows)", "",
          "| Class | W-44 share | Recall W-44 | " + f"Recall {tgt} | Change | Most often predicted as in {tgt} |", "|---|---|---|---|---|---|"]
    tt, pp = full_pred[tgt]
    for d, c in rowsF[:25]:
        wrong = pp[(tt == c) & (pp != c)]
        mc = Counter(wrong.tolist()).most_common(1)
        L.append(f"| {classes[c]} | {100 * n44[c] / n44.sum():.2f}% | {100 * r44[c]:.1f}% | {100 * rt_[c]:.1f}% | {100 * d:+.1f} | "
                 f"{classes[mc[0][0]] if mc else '-'} |")
    with open(os.path.join(a.out, "class_recall.csv"), "w") as f:
        f.write("class," + ",".join(f"recall_{w}" for w in weeks) + "\n")
        recs = {w: recall(w)[0] for w in weeks}
        for c in range(C):
            f.write(classes[c] + "," + ",".join(f"{recs[w][c]:.4f}" for w in weeks) + "\n")
    open(os.path.join(a.out, "class_report.md"), "w").write("\n".join(L) + "\n")
    log(f"report: {os.path.join(a.out, 'class_report.md')}")


if __name__ == "__main__":
    main()
