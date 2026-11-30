#!/usr/bin/env python3
"""
raw_stats.py - analysis of the raw CESNET-QUIC22 CSV files, before any model is designed
=========================================================================================

Reads the original CSV files of all four weeks directly (no cache, no scaling, no feature
engineering), counts EVERY flow, and parses a random sample of flows in detail. Exact byte
values are kept, so fixed QUIC sizes (1200, 1250, 1350 ...) are analysed as they are.

What the report answers
-----------------------
 A. Completeness        flows per week and per day (Prague time) - is any day missing?
 B. Classes             counts and shares per week, weekday/weekend variation, rare classes
 C. Flow fields         DURATION, BYTES, BYTES_REV, PACKETS, PACKETS_REV, PPI_LEN, PPI_ROUNDTRIPS,
                        PPI_DURATION, end reasons: quantiles per week and drift (PSI) vs W-44
 D. Packets             for positions 1-30: client/server share, the most common exact sizes per
                        direction, and drift of sizes and time gaps per position and direction
 E. Classes x packets   for every class: how much its client and its server packets changed
                        (Jensen-Shannon), its median server bytes in the handshake, its most
                        common exact first-packet patterns ("prefix signatures") and whether
                        they still appear in later weeks
 F. Signature power     if a flow's first k signed packet sizes are looked up in a W-44 table
                        (pattern -> most frequent class), how often is the pattern known, and how
                        often is the class right - in W-44 and in each later week.  This shows how
                        much of the problem exact handshake patterns solve, and how fast they age.
 G. Packet histograms   PHIST_* per week

PSI: < 0.1 stable, 0.1-0.25 moderate, > 0.25 large.   JS distance: 0 identical ... 1 disjoint.

Usage
-----
  python raw_stats.py                                    # dataset in dataset, 2 % sample
  python raw_stats.py --data-root dataset --frac 0.02 --workers 16
  python raw_stats.py --frac 0.005 --max-rows-per-file 2000000      # quick look

Output: raw_stats/raw_report.md plus csv files.  Takes roughly as long as reading every CSV once.
"""
import argparse, glob, json, os, sys, time
from collections import Counter, defaultdict
from multiprocessing import Pool
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

WEEKS = ["W-2022-44", "W-2022-45", "W-2022-46", "W-2022-47"]
T = 30
NUM = ["DURATION", "BYTES", "BYTES_REV", "PACKETS", "PACKETS_REV", "PPI_LEN", "PPI_ROUNDTRIPS", "PPI_DURATION"]
END = ["FLOW_ENDREASON_IDLE", "FLOW_ENDREASON_ACTIVE", "FLOW_ENDREASON_OTHER"]
HIST = ["PHIST_SRC_SIZES", "PHIST_DST_SIZES", "PHIST_SRC_IPT", "PHIST_DST_IPT"]
WANTED = ["TIME_FIRST", "APP", "PPI"] + NUM + END + HIST


def log(m):
    print(time.strftime("[%H:%M:%S] ") + m, flush=True)


def week_dirs(root):
    return {"W-2022-44": os.path.join(root, "Quic"), "W-2022-45": os.path.join(root, "Quic_test", "W2"),
            "W-2022-46": os.path.join(root, "Quic_test", "W3"), "W-2022-47": os.path.join(root, "Quic_test", "W4")}


def files_of(d):
    fs = sorted(glob.glob(os.path.join(d, "*.csv*"))) or sorted(glob.glob(os.path.join(d, "**", "*.csv*"), recursive=True))
    return [f for f in fs if "servicemap" not in os.path.basename(f).lower()]


def parse_list(s):
    try:
        return json.loads(s)
    except Exception:
        return None


# ----------------------------------------------------------------------------------------------
# worker: one CSV file -> exact counts of every flow + parsed random sample
# ----------------------------------------------------------------------------------------------
def process_file(job):
    week, path, frac, seed, chunk, max_rows = job
    rng = np.random.default_rng(seed)
    header = pd.read_csv(path, nrows=0).columns
    cols = [c for c in WANTED if c in header]
    counts = Counter()                    # (hour_key, app) -> flows
    samp = defaultdict(list)
    read = 0
    for df in pd.read_csv(path, usecols=cols, chunksize=chunk):
        if max_rows:
            df = df.iloc[:max(0, max_rows - read)]
        read += len(df)
        hour = df["TIME_FIRST"].astype(str).str[:13] if "TIME_FIRST" in df else pd.Series(["na"] * len(df), index=df.index)
        counts.update(pd.Series(list(zip(hour, df["APP"].astype(str)))).value_counts().to_dict())
        take = rng.random(len(df)) < frac
        s = df[take]
        if len(s):
            n = len(s)
            sizes = np.zeros((n, T), np.int16); dirs = np.zeros((n, T), np.int8); ipt = np.full((n, T), np.nan, np.float32)
            for i, v in enumerate(s["PPI"].tolist()):
                p = parse_list(v)
                if not p or len(p) != 3:
                    continue
                L = min(len(p[0]), len(p[1]), len(p[2]), T)
                ipt[i, :L] = p[0][:L]; dirs[i, :L] = p[1][:L]; sizes[i, :L] = np.minimum(p[2][:L], 32000)
            samp["sizes"].append(sizes); samp["dirs"].append(dirs); samp["ipt"].append(ipt)
            samp["app"].append(s["APP"].astype(str).to_numpy())
            samp["hour"].append(hour[take].to_numpy())
            samp["num"].append(np.stack([s[c].to_numpy(np.float64) if c in s else np.full(n, np.nan) for c in NUM], 1))
            samp["end"].append(np.stack([s[c].astype(str).str.lower().eq("true").to_numpy() if c in s else np.zeros(n, bool)
                                         for c in END], 1))
            h = np.zeros((n, 4, 8), np.float32)
            for k, c in enumerate(HIST):
                if c in s:
                    for i, v in enumerate(s[c].tolist()):
                        q = parse_list(v)
                        if q is not None and len(q) == 8:
                            h[i, k] = q
            samp["hist"].append(h)
        if max_rows and read >= max_rows:
            break
    out = {k: np.concatenate(v) for k, v in samp.items()}
    return week, path, read, counts, out


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def prague_day(hour_key):
    """'2022-10-30T22' (UTC) -> Prague calendar day (UTC+1 in November 2022)."""
    try:
        ts = pd.Timestamp(hour_key + ":00:00") + pd.Timedelta(hours=1)
        return ts.strftime("%Y-%m-%d %a")
    except Exception:
        return "unknown"


def psi_counts(a, b):
    a = a.astype(float) + 0.5; b = b.astype(float) + 0.5
    a /= a.sum(); b /= b.sum()
    return float(np.sum((b - a) * np.log(b / a)))


def psi_values(ref, x, nbins=20):
    ref = ref[np.isfinite(ref)]; x = x[np.isfinite(x)]
    if len(ref) < 50 or len(x) < 50:
        return np.nan
    e = np.unique(np.quantile(ref, np.linspace(0, 1, nbins + 1)))
    if len(e) < 3:
        vals = np.unique(np.concatenate([ref, x]))
        if len(vals) > 200:
            return np.nan
        return psi_counts(np.array([(ref == v).sum() for v in vals]), np.array([(x == v).sum() for v in vals]))
    e[0], e[-1] = -np.inf, np.inf
    # include ties on the right edge consistently for both
    return psi_counts(np.histogram(ref, e)[0], np.histogram(x, e)[0])


def js(p, q):
    p = p.astype(float); q = q.astype(float)
    if p.sum() == 0 or q.sum() == 0:
        return np.nan
    p /= p.sum(); q /= q.sum(); m = 0.5 * (p + q)
    def kl(x, y):
        k = x > 0
        return np.sum(x[k] * np.log2(x[k] / y[k]))
    return float(np.sqrt(max(0.0, 0.5 * kl(p, m) + 0.5 * kl(q, m))))


SIZE_BIN = 8                                  # integer sizes, 8-byte bins (no rounding problems)
NSB = 1600 // SIZE_BIN + 1


def size_hist(v):
    v = v[(v > 0)]
    return np.bincount(np.minimum(v, 1600) // SIZE_BIN, minlength=NSB)


def fmt_pct(x):
    return f"{100 * x:.1f}%"


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=os.environ.get("CESNET_QUIC22_ROOT", "dataset"))
    ap.add_argument("--out", default="raw_stats")
    ap.add_argument("--frac", type=float, default=0.02, help="share of flows parsed in detail (counts always use every flow)")
    ap.add_argument("--workers", type=int, default=min(28, max(2, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--chunk", type=int, default=500000)
    ap.add_argument("--max-rows-per-file", type=int, default=0, help="read only the first N rows of every file (quick look)")
    ap.add_argument("--prefix", type=int, nargs="+", default=[3, 4, 6], help="prefix lengths for the signature lookup")
    ap.add_argument("--min-class", type=int, default=200, help="min sampled flows of a class in a week for class tables")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    wd = week_dirs(a.data_root)
    jobs = []
    for w in WEEKS:
        fs = files_of(wd[w])
        log(f"{w}: {len(fs)} files in {wd[w]}")
        for i, f in enumerate(fs):
            jobs.append((w, f, a.frac, a.seed * 1000 + len(jobs), a.chunk, a.max_rows_per_file))
    if not jobs:
        raise SystemExit("no csv files found - check --data-root")

    # ---- read everything ----
    counts = {w: Counter() for w in WEEKS}
    rows = {w: 0 for w in WEEKS}
    parts = {w: [] for w in WEEKS}
    nfiles = defaultdict(int)
    t0 = time.time()
    with Pool(min(a.workers, len(jobs))) as pool:
        for j, (w, path, n, cnt, out) in enumerate(pool.imap_unordered(process_file, jobs), 1):
            counts[w].update(cnt); rows[w] += n; nfiles[w] += 1
            if out:
                parts[w].append(out)
            log(f"  [{j}/{len(jobs)}] {w} {os.path.basename(path)}: {n:,} flows  ({(time.time() - t0) / 60:.1f} min)")
    S = {}
    for w in WEEKS:
        if parts[w]:
            S[w] = {k: np.concatenate([p[k] for p in parts[w]]) for k in parts[w][0]}
    weeks = [w for w in WEEKS if w in S]
    ref = weeks[0]
    later = weeks[1:]
    classes = sorted(set().union(*[set(k[1] for k in counts[w]) for w in weeks]))
    sampled = ", ".join(f"{w}: {len(S[w]['app']):,}" for w in weeks)
    L = ["# CESNET-QUIC22 raw data analysis (CSV files, before any modelling)", "",
         f"Data root `{a.data_root}`. Every flow is counted; {100 * a.frac:g}% of flows are parsed in detail "
         f"({sampled} sampled flows)."
         + (f" Only the first {a.max_rows_per_file:,} rows of each file were read." if a.max_rows_per_file else ""), ""]

    # ================= A. completeness =================
    log("A completeness")
    L += ["## A. Flows per week and per day (Prague time)", ""]
    days_all = {}
    for w in weeks:
        dc = Counter()
        for (h, _), n in counts[w].items():
            dc[prague_day(h)] += n
        days_all[w] = dc
    L += ["| Week | Files | Flows | Days with flows | Smallest day | Largest day |", "|---|---|---|---|---|---|"]
    for w in weeks:
        dc = days_all[w]; real = {d: n for d, n in dc.items() if n > 0.002 * rows[w]}
        mn = min(real.items(), key=lambda x: x[1]) if real else ("-", 0)
        mx = max(real.items(), key=lambda x: x[1]) if real else ("-", 0)
        L.append(f"| {w} | {nfiles[w]} | {rows[w]:,} | {len(real)} | {mn[0]} ({mn[1]:,}) | {mx[0]} ({mx[1]:,}) |")
    L += ["", "Flows per day (millions):", ""]
    for w in weeks:
        dd = sorted(days_all[w].items())
        L.append(f"- {w}: " + ", ".join(f"{d[5:]} {n / 1e6:.2f}M" for d, n in dd))
    with open(os.path.join(a.out, "flows_per_day.csv"), "w") as f:
        f.write("week,day,flows\n")
        for w in weeks:
            for d, n in sorted(days_all[w].items()):
                f.write(f"{w},{d},{n}\n")
    L.append("")

    # ================= B. classes =================
    log("B classes")
    cc = {w: Counter() for w in weeks}
    for w in weeks:
        for (h, app), n in counts[w].items():
            cc[w][app] += n
    sh = {w: {c: cc[w][c] / rows[w] for c in classes} for w in weeks}
    L += ["## B. Classes", "",
          "| Week | Classes present | Largest | Top-10 share | Classes < 1,000 flows | Imbalance max/min |", "|---|---|---|---|---|---|"]
    for w in weeks:
        v = np.array([cc[w][c] for c in classes]); pos = v[v > 0]
        top = sorted(classes, key=lambda c: -cc[w][c])
        L.append(f"| {w} | {(v > 0).sum()} | {top[0]} ({fmt_pct(sh[w][top[0]])}) | {fmt_pct(sum(sh[w][c] for c in top[:10]))} | "
                 f"{int(((v > 0) & (v < 1000)).sum())} | {pos.max() / pos.min():,.0f}:1 |")
    tv = {w: 0.5 * sum(abs(sh[w][c] - sh[ref][c]) for c in classes) for w in later}
    L += ["", "Distance of the class mix to W-44 (total variation, 0 = same): " + ", ".join(f"{w} {tv[w]:.3f}" for w in later), ""]
    missing = [(c, w) for c in classes for w in weeks if cc[w][c] == 0]
    if missing:
        L += ["Classes missing in a week: " + "; ".join(f"{c} ({w})" for c, w in missing), ""]
    # weekday / weekend variation of the class mix inside W-44
    dcls = defaultdict(Counter)
    for (h, app), n in counts[ref].items():
        dcls[prague_day(h)][app] += n
    days = [d for d in sorted(dcls) if sum(dcls[d].values()) > 0.002 * rows[ref]]
    if len(days) >= 2:
        shares = np.array([[dcls[d][c] / max(1, sum(dcls[d].values())) for c in classes] for d in days])
        cv = shares.std(0) / (shares.mean(0) + 1e-12)
        L += [f"Day-to-day variation of class shares inside {ref} (coefficient of variation over {len(days)} days; "
              "high = the class depends on the weekday):", "",
              "| Class | Mean daily share | Min day | Max day | CV |", "|---|---|---|---|---|"]
        for i in np.argsort(-cv * (shares.mean(0) > 0.001))[:12]:
            L.append(f"| {classes[i]} | {fmt_pct(shares[:, i].mean())} | {days[int(shares[:, i].argmin())]} | "
                     f"{days[int(shares[:, i].argmax())]} | {cv[i]:.2f} |")
        L.append("")
    with open(os.path.join(a.out, "class_counts.csv"), "w") as f:
        f.write("class," + ",".join(weeks) + "\n")
        for c in classes:
            f.write(c + "," + ",".join(str(cc[w][c]) for w in weeks) + "\n")

    # ================= C. flow fields =================
    log("C flow fields")
    L += ["## C. Flow fields (raw values; quantiles p5 / p50 / p95, and drift vs W-44)", "",
          "| Field | " + " | ".join(weeks) + " | " + " | ".join(f"PSI {w}" for w in later) + " |",
          "|---|" + "---|" * (len(weeks) + len(later))]
    for j, name in enumerate(NUM):
        cols = []
        for w in weeks:
            v = S[w]["num"][:, j]; v = v[np.isfinite(v)]
            cols.append("-" if len(v) == 0 else " / ".join(f"{q:,.3g}" for q in np.quantile(v, [0.05, 0.5, 0.95])))
        ps = [psi_values(np.log1p(np.abs(S[ref]["num"][:, j])), np.log1p(np.abs(S[w]["num"][:, j]))) for w in later]
        L.append(f"| {name} | " + " | ".join(cols) + " | " + " | ".join("-" if np.isnan(p) else f"{p:.3f}" for p in ps) + " |")
    L += ["", "| End reason | " + " | ".join(weeks) + " |", "|---|" + "---|" * len(weeks)]
    for k, name in enumerate(END):
        L.append(f"| {name} | " + " | ".join(fmt_pct(S[w]["end"][:, k].mean()) for w in weeks) + " |")
    L.append("")

    # ================= D. packets =================
    log("D packets")
    L += ["## D. Packets by position", "",
          "### D1. Direction, length and the most common exact sizes (W-44)", "",
          "| Packet | Present | Client->server | Top client sizes (share) | Top server sizes (share) |", "|---|---|---|---|---|"]
    sz, dr = S[ref]["sizes"].astype(np.int32), S[ref]["dirs"]
    for t in range(T):
        pres = dr[:, t] != 0
        cl = sz[dr[:, t] == 1, t]; sv = sz[dr[:, t] == -1, t]
        def top(v):
            if len(v) == 0:
                return "-"
            u, n = np.unique(v, return_counts=True); o = np.argsort(-n)[:4]
            return ", ".join(f"{u[i]} ({100 * n[i] / len(v):.0f}%)" for i in o)
        if t < 12 or t % 5 == 4:
            L.append(f"| {t + 1} | {fmt_pct(pres.mean())} | {fmt_pct((dr[:, t] == 1).sum() / max(1, pres.sum()))} | {top(cl)} | {top(sv)} |")
    L += ["", "### D2. Drift per position and direction (PSI of exact sizes in 8-byte bins, and of time gaps)", "",
          "| Packet | " + " | ".join(f"client size {w}" for w in later) + " | " + " | ".join(f"server size {w}" for w in later)
          + " | " + " | ".join(f"gap {w}" for w in later) + " | " + " | ".join(f"client share {w}" for w in weeks) + " |",
          "|---|" + "---|" * (3 * len(later) + len(weeks))]
    pos_rows = []
    for t in range(T):
        r0 = S[ref]
        c0 = size_hist(r0["sizes"][r0["dirs"][:, t] == 1, t].astype(np.int32))
        s0 = size_hist(r0["sizes"][r0["dirs"][:, t] == -1, t].astype(np.int32))
        g0 = np.log1p(r0["ipt"][r0["dirs"][:, t] != 0, t])
        pc, psv, pg = [], [], []
        for w in later:
            r = S[w]
            pc.append(psi_counts(c0, size_hist(r["sizes"][r["dirs"][:, t] == 1, t].astype(np.int32))))
            psv.append(psi_counts(s0, size_hist(r["sizes"][r["dirs"][:, t] == -1, t].astype(np.int32))))
            pg.append(psi_values(g0, np.log1p(r["ipt"][r["dirs"][:, t] != 0, t])))
        csh = [((S[w]["dirs"][:, t] == 1).sum() / max(1, (S[w]["dirs"][:, t] != 0).sum())) for w in weeks]
        pos_rows.append((t + 1, pc, psv, pg, csh))
        L.append(f"| {t + 1} | " + " | ".join(f"{x:.3f}" for x in pc) + " | " + " | ".join(f"{x:.3f}" for x in psv) + " | "
                 + " | ".join("-" if np.isnan(x) else f"{x:.3f}" for x in pg) + " | " + " | ".join(fmt_pct(x) for x in csh) + " |")
    with open(os.path.join(a.out, "position_drift.csv"), "w") as f:
        f.write("packet," + ",".join(f"client_{w}" for w in later) + "," + ",".join(f"server_{w}" for w in later) + ","
                + ",".join(f"gap_{w}" for w in later) + "\n")
        for t, pc, psv, pg, _ in pos_rows:
            f.write(f"{t}," + ",".join(f"{x:.4f}" for x in pc + psv + pg) + "\n")
    L.append("")

    # ================= E. classes x packets =================
    log("E classes x packets")
    P = 8
    rowsE = []
    for c in classes:
        idx = {w: np.where(S[w]["app"] == c)[0] for w in weeks}
        if any(len(idx[w]) < a.min_class for w in weeks):
            continue
        def hists(w, sign):
            r = S[w]; i = idx[w]
            return [size_hist(r["sizes"][i, t][r["dirs"][i, t] == sign].astype(np.int32)) for t in range(P)]
        c44, s44 = hists(ref, 1), hists(ref, -1)
        jc, jsv = {}, {}
        for w in later:
            cw, sw = hists(w, 1), hists(w, -1)
            jc[w] = np.nanmean([js(c44[t], cw[t]) for t in range(P)])
            jsv[w] = np.nanmean([js(s44[t], sw[t]) for t in range(P)])
        def srv_bytes(w):
            r = S[w]; i = idx[w]
            return float(np.median(np.where(r["dirs"][i, :P] == -1, r["sizes"][i, :P], 0).sum(1)))
        def prefixes(w, k=4):
            r = S[w]; i = idx[w]
            sig = (r["dirs"][i, :k].astype(np.int32) * r["sizes"][i, :k].astype(np.int32))
            return Counter(map(tuple, sig.tolist()))
        p44 = prefixes(ref)
        top44 = [p for p, _ in p44.most_common(20)]
        cover = {w: sum(n for p, n in prefixes(w).items() if p in set(top44)) / len(idx[w]) for w in weeks}
        rowsE.append(dict(cls=c, share=sh[ref][c], n=len(idx[ref]), jc=jc, jsv=jsv,
                          srv={w: srv_bytes(w) for w in weeks}, cover=cover,
                          top=[(p, n / len(idx[ref])) for p, n in p44.most_common(3)]))
    key = later[1] if len(later) > 1 else later[0]
    rowsE.sort(key=lambda r: -(r["jsv"][key] - r["jc"][key]))
    L += [f"## E. Per class: client vs server change in the first {P} packets", "",
          f"JS = Jensen-Shannon distance of exact sizes (8-byte bins), mean over packets 1-{P}, W-44 vs later week. "
          f"Server bytes = median bytes sent by the server in packets 1-{P}. Prefix coverage = share of the class's flows "
          f"whose first 4 signed sizes are among the class's 20 most common W-44 patterns. Sorted by "
          f"(server JS - client JS) in {key}: classes at the top changed on the server side only. "
          f"Classes with fewer than {a.min_class} sampled flows in any week are left out.", "",
          "| Class | W-44 share | " + " | ".join(f"client JS {w[-2:]}" for w in later) + " | "
          + " | ".join(f"server JS {w[-2:]}" for w in later) + " | Server bytes " + " / ".join(w[-2:] for w in weeks)
          + " | Prefix coverage " + " / ".join(w[-2:] for w in weeks) + " |",
          "|---|---|" + "---|" * (2 * len(later)) + "---|---|"]
    for r in rowsE[:30]:
        L.append(f"| {r['cls']} | {fmt_pct(r['share'])} | " + " | ".join(f"{r['jc'][w]:.3f}" for w in later) + " | "
                 + " | ".join(f"{r['jsv'][w]:.3f}" for w in later) + " | "
                 + " / ".join(f"{r['srv'][w]:,.0f}" for w in weeks) + " | " + " / ".join(fmt_pct(r['cover'][w]) for w in weeks) + " |")
    if rowsE:
        L += ["", "Average over these classes: " + "; ".join(
            f"{w}: client JS {np.nanmean([r['jc'][w] for r in rowsE]):.3f}, server JS {np.nanmean([r['jsv'][w] for r in rowsE]):.3f}"
            for w in later), ""]
        L += ["Most common W-44 first-4-packet patterns (signed sizes: + client, - server) for the 15 largest classes:", "",
              "| Class | Pattern 1 (share) | Pattern 2 | Pattern 3 |", "|---|---|---|---|"]
        for r in sorted(rowsE, key=lambda r: -r["share"])[:15]:
            L.append(f"| {r['cls']} | " + " | ".join(f"{list(p)} ({fmt_pct(s)})" for p, s in r["top"]) + " |")
    with open(os.path.join(a.out, "class_packet_drift.csv"), "w") as f:
        f.write("class,w44_share," + ",".join(f"client_js_{w}" for w in later) + "," + ",".join(f"server_js_{w}" for w in later)
                + "," + ",".join(f"server_bytes_{w}" for w in weeks) + "," + ",".join(f"prefix_cover_{w}" for w in weeks) + "\n")
        for r in rowsE:
            f.write(f"{r['cls']},{r['share']:.6f}," + ",".join(f"{r['jc'][w]:.4f}" for w in later) + ","
                    + ",".join(f"{r['jsv'][w]:.4f}" for w in later) + "," + ",".join(f"{r['srv'][w]:.0f}" for w in weeks) + ","
                    + ",".join(f"{r['cover'][w]:.4f}" for w in weeks) + "\n")
    L.append("")

    # ================= F. signature power =================
    log("F signature lookup")
    L += ["## F. How far do exact handshake patterns go? (lookup table built on W-44)", "",
          "Each flow is reduced to a pattern: its first k packets as signed sizes (exact, or 'dir only' = directions without sizes, "
          "or 'client exact + server 100-byte bins'). A table built on half of the W-44 sample maps each pattern to its most "
          "frequent class. Known = share of flows whose pattern is in the table; Accuracy = share of ALL flows classified "
          "correctly (unknown patterns count as wrong); Acc. on known = accuracy among known flows.", "",
          "| Pattern | k | Week | Known | Accuracy | Acc. on known |", "|---|---|---|---|---|---|"]
    rng = np.random.default_rng(a.seed)
    half = rng.random(len(S[ref]["app"])) < 0.5
    def pattern(r, k, mode):
        d = r["dirs"][:, :k].astype(np.int32); s = r["sizes"][:, :k].astype(np.int32)
        if mode == "exact":
            v = d * s
        elif mode == "dir only":
            v = d
        else:
            v = np.where(d == -1, -((s // 100) * 100 + 50), d * s)
        return [hash(tuple(x)) for x in v.tolist()]
    for mode in ("exact", "server 100B bins", "dir only"):
        for k in a.prefix:
            pk = np.array(pattern(S[ref], k, mode))
            table = defaultdict(Counter)
            for p, y in zip(pk[half], S[ref]["app"][half]):
                table[p][y] += 1
            best = {p: c.most_common(1)[0][0] for p, c in table.items()}
            for w in weeks:
                pw = pk[~half] if w == ref else np.array(pattern(S[w], k, mode))
                yw = S[w]["app"][~half] if w == ref else S[w]["app"]
                pred = np.array([best.get(p, None) for p in pw], dtype=object)
                known = np.array([p is not None for p in pred])
                acc = float(np.mean(pred == yw)); acck = float(np.mean(pred[known] == yw[known])) if known.any() else np.nan
                L.append(f"| {mode} | {k} | {w}{' (other half)' if w == ref else ''} | {fmt_pct(known.mean())} | {fmt_pct(acc)} | "
                         f"{'-' if np.isnan(acck) else fmt_pct(acck)} |")
    L.append("")

    # ================= G. packet histograms =================
    log("G histograms")
    L += ["## G. Packet histograms (PHIST_*): mean share per bin, and PSI of each bin share vs W-44", "",
          "| Histogram | Week | bin 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | PSI |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, name in enumerate(HIST):
        m0 = None
        for w in weeks:
            h = S[w]["hist"][:, k]; tot = h.sum(1, keepdims=True)
            sharev = (h / np.maximum(tot, 1)).mean(0)
            agg = h.sum(0)
            if m0 is None:
                m0 = agg
            ps = "-" if w == ref else f"{psi_counts(m0, agg):.3f}"
            L.append(f"| {name} | {w} | " + " | ".join(f"{x:.2f}" for x in sharev) + f" | {ps} |")
    open(os.path.join(a.out, "raw_report.md"), "w").write("\n".join(L) + "\n")
    log(f"report: {os.path.join(a.out, 'raw_report.md')}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
