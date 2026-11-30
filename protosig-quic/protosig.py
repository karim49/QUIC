#!/usr/bin/env python3
"""
ProtoSig v2 - signature network built on the raw-data analysis of CESNET-QUIC22
================================================================================

What the analysis showed (raw_stats.py, class_stats.py) and what v2 does about it
-------------------------------------------------------------------------------
 1. Stable inputs: directions, time gaps, client packet sizes, packet/flow counts, duration,
    client-size and timing histograms.  Volatile inputs: server packet sizes (packets 4-7 change
    from W-45 on), server byte count, server-size histogram.
      -> TWO VIEWS of every flow.  The volatile view is multiplied by a per-flow switch m.
         --view-dropout p sets m = 0 for a share p of training flows, so the stable view alone
         becomes a usable classifier; at test m = 1 (and the report also shows m = 0).
 2. PHIST bins and the raw flow fields carry much of the class information.
      -> fed directly (40 values: 8 flow fields + 4 x 8 histogram bins, log scale), --aux raw.
 3. The drift is a shift of roughly +100 bytes in non-full server packets 4-7.
      -> --aug shift: random offset of +-150 bytes on non-full server packets 3-8 in training.
 4. Classes need very different numbers of signatures (1 for apple-privaterelay, ~2000 handshake
    patterns for google-www).
      -> --k-mode adaptive: K_c = clip(round(k_scale * log2(1 + n80_c)), k_min, k_max), where n80_c
         is the number of first-4-packet patterns covering 80 % of class c in the training data.
 5. Errors stay inside providers.
      -> the report adds provider-level accuracy (google-*, facebook-*, ...).

Stages
------
  prepare : read the CSV files once (parallel), write a compact cache (cache_v2/)
  train   : train on W-44 (80 % of all 7 days, class-balanced), validate on the held-out 20 %,
            test once on every flow (or every N-th part) of W-45/46/47

Usage
-----
  python protosig.py --stage prepare --data-root dataset           # once, a few hours
  python protosig.py --stage train --out v2_full                               # all five changes
  python protosig.py --stage train --view-dropout 0 --aug off --k-mode fixed --aux none --out v2_none
"""
import argparse, glob, json, os, sys, time
from collections import Counter, defaultdict
from multiprocessing import Pool
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")

WEEKS = ["W-2022-44", "W-2022-45", "W-2022-46", "W-2022-47"]
TRAIN_WEEK, TEST_WEEKS = WEEKS[0], WEEKS[1:]
T = 30
NUM = ["DURATION", "BYTES", "BYTES_REV", "PACKETS", "PACKETS_REV", "PPI_LEN", "PPI_ROUNDTRIPS", "PPI_DURATION"]
HIST = ["PHIST_SRC_SIZES", "PHIST_DST_SIZES", "PHIST_SRC_IPT", "PHIST_DST_IPT"]
USECOLS = ["TIME_FIRST", "APP", "PPI"] + NUM + HIST
# aux vector = 8 flow fields + 32 histogram bins; which ones belong to the volatile (server-size) view
AUX_NAMES = NUM + [f"{h}_{b + 1}" for h in HIST for b in range(8)]
VOLATILE_AUX = [1, 2] + list(range(8 + 8, 8 + 16))          # BYTES, BYTES_REV, PHIST_DST_SIZES
# QUIC "client" = the side that sent the first packet (direction +1)
PROVIDER = {"youtube": "google", "gmail": "google", "blogger": "google", "fitbit": "google",
            "firebase-crashlytics": "google", "chrome-remotedesktop": "google",
            "instagram": "facebook", "whatsapp": "facebook", "microsoft-outlook": "microsoft",
            "overleaf-compile": "overleaf", "overleaf-cdn": "overleaf"}


def log(m):
    print(time.strftime("[%H:%M:%S] ") + m, flush=True)


def provider(name):
    return PROVIDER.get(name, name.split("-")[0])


# ==============================================================================================
# stage 1: prepare
# ==============================================================================================
def week_dirs(root):
    return {"W-2022-44": os.path.join(root, "Quic"), "W-2022-45": os.path.join(root, "Quic_test", "W2"),
            "W-2022-46": os.path.join(root, "Quic_test", "W3"), "W-2022-47": os.path.join(root, "Quic_test", "W4")}


def files_of(d):
    fs = sorted(glob.glob(os.path.join(d, "*.csv*"))) or sorted(glob.glob(os.path.join(d, "**", "*.csv*"), recursive=True))
    return [f for f in fs if "servicemap" not in os.path.basename(f).lower()]


def _parse(s):
    try:
        return json.loads(s)
    except Exception:
        return None


def prepare_file(job):
    week, path, fidx, out_dir, chunk, max_rows = job
    header = pd.read_csv(path, nrows=0).columns
    miss = [c for c in USECOLS if c not in header and c != "TIME_FIRST"]
    if miss:
        raise SystemExit(f"{path}: missing columns {miss}")
    cols = [c for c in USECOLS if c in header]
    parts, read = [], 0
    for ci, df in enumerate(pd.read_csv(path, usecols=cols, chunksize=chunk)):
        if max_rows:
            df = df.iloc[:max(0, max_rows - read)]
        n = len(df); read += n
        if n == 0:
            break
        sizes = np.zeros((n, T), np.int16); dirs = np.zeros((n, T), np.int8); gaps = np.zeros((n, T), np.float16)
        ok = np.ones(n, bool)
        for i, v in enumerate(df["PPI"].tolist()):
            p = _parse(v)
            if not p or len(p) != 3:
                ok[i] = False; continue
            L = min(len(p[0]), len(p[1]), len(p[2]), T)
            if L == 0:
                ok[i] = False; continue
            gaps[i, :L] = np.log1p(np.maximum(np.asarray(p[0][:L], np.float32), 0))
            dirs[i, :L] = p[1][:L]
            sizes[i, :L] = np.minimum(np.asarray(p[2][:L]), 1500)
        hist = np.zeros((n, 32), np.float32)
        for k, c in enumerate(HIST):
            for i, v in enumerate(df[c].tolist()):
                q = _parse(v)
                if q is not None and len(q) == 8:
                    hist[i, 8 * k:8 * k + 8] = q
        flow = np.stack([df[c].to_numpy(np.float64) for c in NUM], 1)
        aux = np.concatenate([np.log1p(np.abs(np.nan_to_num(flow))), np.log1p(np.maximum(hist, 0))], 1).astype(np.float16)
        ok &= np.isfinite(aux.astype(np.float32)).all(1)
        if "TIME_FIRST" in df:
            day = (pd.to_datetime(df["TIME_FIRST"].astype(str).str[:19], errors="coerce") + pd.Timedelta(hours=1)).dt.dayofweek
            day = day.fillna(-1).to_numpy(np.int8)
        else:
            day = np.full(n, -1, np.int8)
        names, code = np.unique(df["APP"].astype(str).to_numpy()[ok], return_inverse=True)
        fn = os.path.join(out_dir, week, f"part_{fidx:02d}_{ci:03d}.npz")
        np.savez(fn, sizes=sizes[ok], dirs=dirs[ok], gaps=gaps[ok], aux=aux[ok], day=day[ok],
                 app_code=code.astype(np.int16), app_names=names.astype("U64"))
        parts.append((fn, int(ok.sum())))
        if max_rows and read >= max_rows:
            break
    return week, path, read, parts


def prepare(a):
    wd = week_dirs(a.data_root)
    weeks = a.weeks or WEEKS
    bad = [w for w in weeks if w not in WEEKS]
    if bad:
        raise SystemExit(f"unknown weeks {bad}; use {WEEKS}")
    old_meta = None
    if a.weeks:
        mp = os.path.join(a.cache, "meta.json")
        if not os.path.exists(mp):
            raise SystemExit("--weeks rebuilds weeks of an existing cache; run a full prepare first")
        old_meta = json.load(open(mp))
    for w in weeks:
        d = os.path.join(a.cache, w)
        os.makedirs(d, exist_ok=True)
        for f in glob.glob(os.path.join(d, "part_*.npz")):      # remove the old parts of a week being rebuilt
            os.remove(f)
    jobs = []
    for w in weeks:
        fs = files_of(wd[w])
        log(f"{w}: {len(fs)} files in {wd[w]}")
        if not fs:
            raise SystemExit(f"no csv files for {w}")
        jobs += [(w, f, i, a.cache, a.chunk, a.max_rows_per_file) for i, f in enumerate(fs)]
    t0 = time.time()
    parts = defaultdict(list)
    with Pool(min(a.workers, len(jobs))) as pool:
        for j, (w, path, n, ps) in enumerate(pool.imap_unordered(prepare_file, jobs), 1):
            parts[w] += ps
            log(f"  [{j}/{len(jobs)}] {w} {os.path.basename(path)}: {n:,} flows, {len(ps)} parts ({(time.time() - t0) / 60:.1f} min)")
    if old_meta is not None and TRAIN_WEEK not in weeks:     # only test weeks rebuilt: keep classes and W-44
        old_meta["parts"].update({w: sorted(parts[w]) for w in weeks})
        json.dump(old_meta, open(os.path.join(a.cache, "meta.json"), "w"), indent=1)
        log(f"rebuilt {', '.join(weeks)} in {a.cache}: " + ", ".join(f"{w} {sum(n for _, n in parts[w]):,} flows" for w in weeks)
            + f" ({(time.time() - t0) / 60:.1f} min); classes and other weeks unchanged")
        return
    if old_meta is not None:
        for w in WEEKS:
            if w not in weeks:
                parts[w] = [tuple(p) for p in old_meta["parts"][w]]
    counts = Counter()
    for fn, _ in parts[TRAIN_WEEK]:
        z = np.load(fn)
        n = np.bincount(z["app_code"], minlength=len(z["app_names"]))
        counts.update({str(k): int(v) for k, v in zip(z["app_names"], n)})
    classes = sorted(c for c, n in counts.items() if n >= a.min_class_flows)
    meta = dict(classes=classes, parts={w: sorted(parts[w]) for w in WEEKS}, train_counts={c: counts[c] for c in classes},
                aux_names=AUX_NAMES, volatile_aux=VOLATILE_AUX, T=T, data_root=a.data_root)
    json.dump(meta, open(os.path.join(a.cache, "meta.json"), "w"), indent=1)
    log(f"cache ready in {a.cache}: {len(classes)} classes; flows " +
        ", ".join(f"{w} {sum(n for _, n in parts[w]):,}" for w in WEEKS) + f" ({(time.time() - t0) / 60:.1f} min)")


# ==============================================================================================
# data for training
# ==============================================================================================
ZERO_FIRST = 0          # --zero-first k: packets 1..k zeroed (size, direction, gap), as the "no handshake" setting
                        # of Luxemburk et al. (TMA 2023); flow fields and histograms are kept, as in theirs


def set_zero_first(k):
    global ZERO_FIRST
    ZERO_FIRST = int(k or 0)


def load_part(fn, cid):
    z = np.load(fn)
    lut = np.array([cid.get(str(c), -1) for c in z["app_names"]], np.int32)
    y = lut[z["app_code"]]
    keep = y >= 0
    d = dict(sizes=z["sizes"][keep], dirs=z["dirs"][keep], gaps=z["gaps"][keep], aux=z["aux"][keep],
             day=z["day"][keep], y=y[keep])
    if ZERO_FIRST > 0:
        for k in ("sizes", "dirs", "gaps"):
            d[k][:, :ZERO_FIRST] = 0
    return d


def to_inputs(d, idx=None):
    g = (lambda x: x) if idx is None else (lambda x: x[idx])
    seq = np.stack([g(d["gaps"]).astype(np.float32), g(d["dirs"]).astype(np.float32),
                    g(d["sizes"]).astype(np.float32) / 1500.0], -1)
    return seq, g(d["aux"]).astype(np.float32)


def augment_shift(seq, rng, shift=150.0, first=3, last=8, full=1200.0):
    s = seq.copy()
    pos = np.zeros(s.shape[1], bool); pos[first - 1:last] = True
    b = s[..., 2] * 1500.0
    tgt = (s[..., 1] < 0) & pos[None] & (b < full - 0.5) & (b > 0)
    off = rng.uniform(-shift, shift, (len(s), 1)).astype(np.float32)
    s[..., 2] = np.where(tgt, np.clip(b + off, 1.0, full - 1.0) / 1500.0, s[..., 2])
    return s


def pattern_n80(d, C, per_class=20000, rng=None):
    """Number of first-4-packet signed-size patterns covering 80 % of each class (training data)."""
    n80 = np.ones(C, int)
    o = ZERO_FIRST          # first 4 VISIBLE packets
    sig = d["dirs"][:, o:o + 4].astype(np.int64) * d["sizes"][:, o:o + 4].astype(np.int64)
    for c in range(C):
        i = np.where(d["y"] == c)[0]
        if len(i) == 0:
            continue
        if len(i) > per_class:
            i = rng.choice(i, per_class, replace=False)
        cnt = np.array(sorted(Counter(map(tuple, sig[i].tolist())).values(), reverse=True))
        n80[c] = int(np.searchsorted(np.cumsum(cnt) / cnt.sum(), 0.8) + 1)
    return n80


# ==============================================================================================
# model
# ==============================================================================================
def import_tf(gpu_mem=0):
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        try:
            if gpu_mem:
                tf.config.set_logical_device_configuration(g, [tf.config.LogicalDeviceConfiguration(memory_limit=gpu_mem)])
            else:
                tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass
    from tensorflow import keras
    return tf, keras, keras.layers


SRV_BUCKET = 50          # server sizes are tokenised only coarsely (they drift), client sizes exactly
CLI_BUCKET = 25


FULL_MIN = 1200          # server packets >= 1200 B are full-size (MTU-padded): stable provider fingerprints


def size_token_lut(sizes, dirs, top=256):
    """Client-size vocabulary from training flows: the `top` most frequent exact client sizes get their own
    token, every other client size falls into a 25-byte bucket. Returns an int32 lookup table (0..1500)."""
    cs = sizes[dirs > 0].astype(np.int64)
    cs = cs[(cs > 0) & (cs <= 1500)]
    cnt = np.bincount(cs, minlength=1501)
    exact = np.argsort(-cnt)[:top]
    exact = exact[cnt[exact] > 0]
    base = 3                                            # 0 pad, 1 server packet (client view), 2 hidden server
    lut = base + top + (np.arange(1501) // CLI_BUCKET)  # bucket tokens
    lut[exact] = base + np.arange(len(exact))
    return lut.astype(np.int32)


def build(C, Kc, a, aux_mean, aux_std, n_prov=0, clear=True, size_lut=None):
    tf, keras, layers = import_tf()
    if clear:
        keras.backend.clear_session()
    Kmax = int(Kc.max())
    valid = np.zeros((C, Kmax), np.float32)
    for c in range(C):
        valid[c, :Kc[c]] = 1.0

    @keras.utils.register_keras_serializable(package="protosig2")
    class ProtoHead(layers.Layer):
        def __init__(self, C, Kmax, valid, gamma=10.0, **kw):
            super().__init__(dtype="float32", **kw)
            self.C, self.Kmax, self.gamma = C, Kmax, gamma
            self.valid = np.asarray(valid, np.float32)
        def build(self, shp):
            self.P = self.add_weight(name="prototypes", shape=(self.C * self.Kmax, int(shp[-1])),
                                     initializer="glorot_normal", trainable=True)
        def call(self, z):
            P = tf.math.l2_normalize(self.P, axis=1)
            cos = tf.reshape(tf.matmul(tf.cast(z, tf.float32), P, transpose_b=True), (-1, self.C, self.Kmax))
            cos = cos + (tf.constant(self.valid)[None] - 1.0) * 1e4          # unused signature slots
            return tf.reduce_logsumexp(self.gamma * cos, axis=2) / self.gamma
        def get_config(self):
            return {**super().get_config(), "C": self.C, "Kmax": self.Kmax, "valid": self.valid.tolist(), "gamma": self.gamma}

    seq_in = keras.Input((T, 3), name="seq")          # log gap, direction, size/1500
    aux_in = keras.Input((len(AUX_NAMES),), name="aux")
    m_in = keras.Input((1,), name="view")              # 1 = volatile view on, 0 = off
    mask = layers.Lambda(lambda s: tf.cast(tf.not_equal(s[..., 1:2], 0.0), s.dtype), name="mask")(seq_in)

    def per_packet(t):
        s, m = t
        d, size = s[..., 1:2], s[..., 2:3]
        cl = tf.cast(d > 0, s.dtype) * size
        sv = tf.cast(d < 0, s.dtype) * size * m[:, None, :]
        mm = tf.ones_like(d) * m[:, None, :]
        return tf.concat([s[..., 0:1], d, cl, sv, mm], -1)
    feats = layers.Lambda(per_packet, name="two_views")([seq_in, m_in])     # gap, dir, client size, server size, m

    # ---- optional packet-size tokens: exact client sizes (stable), coarse server sizes (drift-safe) ----
    tok_c_emb = tok_s_emb = None
    use_tok = getattr(a, "size_tokens", "off") == "on" and size_lut is not None
    if use_tok:
        lut = tf.constant(np.asarray(size_lut, np.int32))
        n_cli = int(np.max(size_lut)) + 1
        exact_full = getattr(a, "server_tokens", "coarse") == "full-exact"
        n_srv = 3 + 1500 // SRV_BUCKET + 1 + (1501 - FULL_MIN if exact_full else 0)
        full_base = 3 + 1500 // SRV_BUCKET + 1

        def tokens(t):
            s, m = t
            d = s[..., 1]
            b = tf.cast(tf.clip_by_value(tf.round(tf.cast(s[..., 2], tf.float32) * 1500.0), 0, 1500), tf.int32)
            on = tf.cast(m, tf.float32) > 0.5                                       # (B,1)
            tc = tf.where(d > 0, tf.gather(lut, b), tf.where(d < 0, tf.ones_like(b), tf.zeros_like(b)))
            srv = 3 + b // SRV_BUCKET
            if exact_full:   # full-size server packets keep their exact size (do not drift); others stay coarse
                srv = tf.where(b >= FULL_MIN, full_base + (b - FULL_MIN), srv)
            ts = tf.where(d < 0, tf.where(on, srv, 2 * tf.ones_like(b)), tf.zeros_like(b))
            return [tc, ts]
        tc, ts = layers.Lambda(tokens, name="size_tokens")([seq_in, m_in])
        tok_c_emb = layers.Embedding(n_cli, a.tok_dim, name="client_size_embedding")(tc)
        tok_s_emb = layers.Embedding(n_srv, a.tok_dim, name="server_size_embedding")(ts)

    def conv_stack(x, width, tag):
        x = layers.Conv1D(width, 3, padding="same", name=f"{tag}_in")(x)
        for dil in (1, 2, 4, 8):
            h = layers.LayerNormalization(epsilon=1e-6)(x)
            h = layers.Conv1D(width, 3, padding="same", dilation_rate=dil, activation="gelu")(h)
            h = layers.Conv1D(width, 1)(h)
            x = layers.Add()([x, layers.Multiply()([h, mask])])
        return layers.Multiply()([layers.LayerNormalization(epsilon=1e-6)(x), mask])

    if getattr(a, "encoder", "shared") == "two-branch":
        # stable branch: time gap, direction, client size (+ client tokens); volatile branch: server size, view flag
        st = layers.Lambda(lambda f: f[..., 0:3], name="stable_inputs")(feats)
        vo = layers.Lambda(lambda f: f[..., 3:5], name="volatile_inputs")(feats)
        if use_tok:
            st = layers.Concatenate()([st, tok_c_emb]); vo = layers.Concatenate()([vo, tok_s_emb])
        xs = conv_stack(st, a.width, "stable")
        xv = conv_stack(vo, max(32, a.width // 2), "volatile")
        x = layers.Concatenate(name="branches")([xs, xv])
    else:
        x = feats if not use_tok else layers.Concatenate()([feats, tok_c_emb, tok_s_emb])
        x = conv_stack(x, a.width, "shared")
    w = layers.Dense(1)(x)
    w = layers.Lambda(lambda t: t[0] + (t[1] - 1.0) * 1e4)([w, mask])
    w = layers.Softmax(axis=1, dtype="float32", name="packet_weights")(w)
    att = layers.Lambda(lambda t: tf.reduce_sum(t[0] * tf.cast(t[1], t[0].dtype), axis=1))([x, w])
    parts = [att, layers.GlobalMaxPooling1D()(x)]
    if a.aux == "raw":
        vol = np.zeros(len(AUX_NAMES), np.float32); vol[VOLATILE_AUX] = 1.0
        mu, sd = aux_mean.astype(np.float32), np.maximum(aux_std, 1e-3).astype(np.float32)

        def aux_view(t):
            g, m = t
            g = (g - mu) / sd
            gate = (1.0 - vol) + vol * m
            return tf.concat([g * gate, m], -1)
        ga = layers.Lambda(aux_view, name="aux_two_views")([aux_in, m_in])
        ga = layers.Dense(a.width, activation="gelu")(ga)
        parts.append(layers.Dense(a.width, activation="gelu")(ga))
    h = layers.Concatenate()(parts)
    h = layers.Dropout(0.2)(layers.Dense(256, activation="gelu")(h))
    z = layers.Dense(a.dim, dtype="float32")(h)
    z = layers.Lambda(lambda t: tf.math.l2_normalize(t, axis=1), dtype="float32", name="embedding")(z)
    sim = ProtoHead(C, Kmax, valid, name="signatures")(z)
    use_prov = getattr(a, "provider_weight", 0) > 0 and n_prov > 1
    if use_prov:   # auxiliary provider head (multi-task): sharpens boundaries inside a provider
        pv = layers.Dense(n_prov, dtype="float32", name="provider")(z)
        model = keras.Model([seq_in, aux_in, m_in], [sim, pv], name="protosig2")
    else:
        model = keras.Model([seq_in, aux_in, m_in], sim, name="protosig2")
    embed = keras.Model([seq_in, aux_in, m_in], [z, w], name="protosig2_embed")
    s, mg = a.scale, a.margin

    def loss(y, sim):
        y = tf.cast(tf.reshape(y, [-1]), tf.int32)
        oh = tf.one_hot(y, C, dtype=tf.float32)
        return tf.reduce_mean(keras.losses.categorical_crossentropy(oh, s * (sim - mg * oh), from_logits=True))
    if use_prov:
        model.compile(optimizer=keras.optimizers.Adam(a.lr),
                      loss={"signatures": loss,
                            "provider": keras.losses.SparseCategoricalCrossentropy(from_logits=True)},
                      loss_weights={"signatures": 1.0, "provider": a.provider_weight},
                      metrics={"signatures": [keras.metrics.SparseCategoricalAccuracy(name="accuracy")]})
    else:
        model.compile(optimizer=keras.optimizers.Adam(a.lr), loss=loss,
                      metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")])
    return model, embed, valid


def first(o):
    return o[0] if isinstance(o, (list, tuple)) else o


def epoch_counts(nat, a):
    """Flows drawn per class per epoch.  cap mode: min(n_c, cap).  soft balance (--balance-power q):
    n_c^q share of --epoch-flows (q = 0 uniform, q = 1 natural mix), never more than n_c."""
    if a.balance_power >= 0:
        w = np.where(nat > 0, nat, 0) ** a.balance_power
        w[nat == 0] = 0
        m = np.round(a.epoch_flows * w / w.sum())
        return np.minimum(np.maximum(m, np.minimum(nat, 50)), nat)
    cap = a.cap if a.cap > 0 else 10 ** 12
    return np.minimum(nat, cap)


# ==============================================================================================
# evaluation helpers
# ==============================================================================================
def softmax(x):
    x = x - x.max(1, keepdims=True); e = np.exp(x); return e / e.sum(1, keepdims=True)


def em_prior(p, prior, iters=50):
    pi = prior.copy()
    ok = prior > 0                                   # classes excluded in closed world have prior 0
    for _ in range(iters):
        q = p * np.where(ok, pi / np.where(ok, prior, 1.0), 0.0)[None]; q /= np.maximum(q.sum(1, keepdims=True), 1e-300)
        new = q.mean(0)
        if np.abs(new - pi).max() < 1e-6:
            break
        pi = new
    return pi


def class_sim(Z, P, valid, gamma=10.0):
    C, Kmax = valid.shape
    Pn = P / np.linalg.norm(P, axis=1, keepdims=True)
    cos = (Z @ Pn.T).reshape(len(Z), C, Kmax) + (valid[None] - 1.0) * 1e4
    m = cos.max(2, keepdims=True)
    return m[..., 0] + np.log(np.exp(gamma * (cos - m)).sum(2)) / gamma


def per_class(y, p, classes, top_conf=40):
    """Per-class precision / recall / F1 / support and the most frequent confusions (for tables and charts)."""
    C = len(classes)
    y = np.asarray(y, np.int64); p = np.asarray(p, np.int64)
    cm = np.bincount(y * C + p, minlength=C * C).reshape(C, C).astype(np.float64)
    tp = np.diag(cm); sup = cm.sum(1); pred = cm.sum(0)
    prec = np.divide(tp, pred, out=np.zeros(C), where=pred > 0)
    rec = np.divide(tp, sup, out=np.zeros(C), where=sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(C), where=(prec + rec) > 0)
    off = cm.copy(); np.fill_diagonal(off, 0)
    flat = np.argsort(-off, axis=None)[:top_conf]
    conf = [dict(true=classes[i // C], pred=classes[i % C], flows=int(off.flat[i]),
                 share_of_true=float(off.flat[i] / max(1, sup[i // C]))) for i in flat if off.flat[i] > 0]
    return dict(classes=list(classes), precision=prec.round(5).tolist(), recall=rec.round(5).tolist(),
                f1=f1.round(5).tolist(), support=sup.astype(int).tolist(), top_confusions=conf)


def scores(y, p, classes, prov):
    """Accuracy, macro / weighted F1, macro precision / recall and provider accuracy from one confusion
    matrix (np.bincount) - same definitions as scikit-learn (zero_division=0), much faster on 40M flows."""
    C = len(classes)
    y = np.asarray(y, np.int64); p = np.asarray(p, np.int64)
    cm = np.bincount(y * C + p, minlength=C * C).reshape(C, C).astype(np.float64)
    tp = np.diag(cm); sup = cm.sum(1); pred = cm.sum(0)
    prec = np.divide(tp, pred, out=np.zeros(C), where=pred > 0)
    rec = np.divide(tp, sup, out=np.zeros(C), where=sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(C), where=(prec + rec) > 0)
    n = cm.sum()
    act = (sup + pred) > 0          # classes in y or p (scikit-learn default labels); all of them in the full test weeks
    return dict(n=int(n), accuracy=float(tp.sum() / n), macro_f1=float(f1[act].mean()),
                weighted_f1=float((f1 * sup).sum() / n), macro_precision=float(prec[act].mean()),
                macro_recall=float(rec[act].mean()), provider_accuracy=float((prov[y] == prov[p]).mean()))


def predict(embed, seq, aux, view, batch=8192):
    Z, W = embed.predict([seq, aux, np.full((len(seq), 1), view, np.float32)], batch_size=batch, verbose=0)
    return Z, W[..., 0]


def make_scorer(model, P, Pp, valid, scale, prov_of_class, gamma=10.0):
    """Compiled GPU function: flow inputs -> class log-probabilities with the learned and with the real-flow
    signatures, and (when the model has a provider head) provider log-probabilities per class."""
    import tensorflow as tf
    from tensorflow import keras
    has_prov = isinstance(model.output, list)
    outs = [model.get_layer("embedding").output] + ([model.get_layer("provider").output] if has_prov else [])
    net = keras.Model(model.inputs, outs)
    C, Kmax = valid.shape
    Pn = tf.constant(P / np.linalg.norm(P, axis=1, keepdims=True), tf.float32)
    Ppn = tf.constant(Pp / np.linalg.norm(Pp, axis=1, keepdims=True), tf.float32)
    vm = tf.constant((valid - 1.0) * 1e4, tf.float32)
    pmap = tf.constant(np.asarray(prov_of_class, np.int32))

    @tf.function(reduce_retracing=True)
    def f(seq, aux, m):
        o = net([seq, aux, m], training=False)
        o = list(o) if isinstance(o, (list, tuple)) else [o]
        z = tf.cast(o[0], tf.float32)

        def sims(Pm):
            cos = tf.reshape(tf.matmul(z, Pm, transpose_b=True), (-1, C, Kmax)) + vm[None]
            return tf.reduce_logsumexp(gamma * cos, axis=2) / gamma
        out = {"logp": tf.nn.log_softmax(scale * sims(Pn)), "logp_proj": tf.nn.log_softmax(scale * sims(Ppn))}
        if has_prov:
            out["logprov"] = tf.gather(tf.nn.log_softmax(tf.cast(o[1], tf.float32)), pmap, axis=1)   # (B, C)
        return out
    return f, has_prov


def score_arrays(members, seq, aux, view=1.0, batch=65536):
    """Run every member scorer on the inputs (in slices) and average the probabilities over members.
    Returns dict of numpy arrays: p (class probs), pp (real-flow signatures), lprov (log provider prob per class)."""
    import tensorflow as tf
    acc = {}
    n = len(seq)
    outs = {"p": [], "pp": [], "lprov": []}
    for s0 in range(0, n, batch):
        sq = tf.constant(seq[s0:s0 + batch]); ax = tf.constant(aux[s0:s0 + batch])
        mm = tf.fill((len(seq[s0:s0 + batch]), 1), float(view))
        p = pp = lp = 0.0
        for f, has_prov in members:
            o = f(sq, ax, mm)
            p = p + tf.exp(o["logp"]); pp = pp + tf.exp(o["logp_proj"])
            if has_prov:
                lp = lp + o["logprov"]
        k = len(members)
        outs["p"].append((p / k).numpy().astype(np.float32))
        outs["pp"].append((pp / k).numpy().astype(np.float32))
        if any(h for _, h in members):
            outs["lprov"].append((lp / sum(1 for _, h in members if h)).numpy().astype(np.float32))
    return {k: np.concatenate(v) for k, v in outs.items() if v}


def provider_consistent(p, lprov, beta):
    """class score * provider score^beta, renormalised."""
    q = np.log(np.maximum(p, 1e-30)) + beta * lprov
    q = np.exp(q - q.max(1, keepdims=True))
    return q / q.sum(1, keepdims=True)


def choose_beta(p, lprov, y, grid=(0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)):
    """Pick beta on W-44 validation flows only (accuracy)."""
    accs = {b: float((provider_consistent(p, lprov, b).argmax(1) == y).mean()) for b in grid}
    best = max(accs, key=lambda b: (accs[b], -b))
    return best, accs


def topk(p, k=8):
    k = min(k, p.shape[1])
    idx = np.argpartition(-p, k - 1, axis=1)[:, :k]
    return np.take_along_axis(p, idx, 1).astype(np.float32), idx.astype(np.int16)


def evaluate_weeks(members, meta, cid, classes, prov, a, train_prior, beta, rng, stable=False, out_json=None, res=None, weeks=None,
                   closed=None):
    """One pass over every test part (GPU scoring); prior correction from stored top-8 probabilities, so the
    test parts are read only once. Modes: raw, prior, projected, stable_view, provider, prior_provider."""
    use_prov = any(h for _, h in members) and beta is not None and beta > 0

    def cw(p):
        """closed world: no probability for the excluded (background) classes, renormalised over the rest"""
        if closed is None:
            return p
        p = p.copy(); p[:, closed] = 0.0
        return p / np.maximum(p.sum(1, keepdims=True), 1e-30)
    if closed is not None:
        train_prior = cw(np.asarray(train_prior, np.float64)[None])[0]
    for wk in (weeks or TEST_WEEKS):
        files = [fn for fn, _ in meta["parts"][wk]][::a.test_stride]
        Y, PR, store, samp = [], defaultdict(list), defaultdict(list), defaultdict(list)
        t0 = time.time()
        for j, fn in enumerate(files, 1):
            d = load_part(fn, cid)
            if closed is not None:
                keep = ~closed[d["y"]]
                d = {k: v[keep] for k, v in d.items()}
                if len(d["y"]) == 0:
                    continue
            seq, aux = to_inputs(d)
            o = score_arrays(members, seq, aux, 1.0)
            o["p"] = cw(o["p"]); o["pp"] = cw(o["pp"])
            Y.append(d["y"])
            PR["raw"].append(o["p"].argmax(1)); PR["projected"].append(o["pp"].argmax(1))
            k = min(len(o["p"]), int(np.ceil(a.em_rows / len(files))))
            ii = rng.choice(len(o["p"]), k, replace=False)
            store["raw"].append(topk(o["p"])); samp["raw"].append(o["p"][ii])
            if use_prov:
                q = provider_consistent(o["p"], o["lprov"], beta)
                PR["provider"].append(q.argmax(1)); store["provider"].append(topk(q)); samp["provider"].append(q[ii])
            if stable:
                PR["stable_view"].append(cw(score_arrays(members, seq, aux, 0.0)["p"]).argmax(1))
            if j % max(1, len(files) // 5) == 0 or j == len(files):
                log(f"   test {wk}: part {j}/{len(files)} ({(time.time() - t0) / 60:.1f} min)")
        y = np.concatenate(Y)
        r = dict(n_flows=int(len(y)))
        for m, v in PR.items():
            pv = np.concatenate(v)
            r[m] = scores(y, pv, classes, prov)
            if m in ("raw", "provider"):
                r[m]["per_class"] = per_class(y, pv, classes)
        for base, name in (("raw", "prior"), ("provider", "prior_provider")):
            if base not in store:
                continue
            tp = np.asarray(train_prior, np.float64)
            w = np.where(tp > 0, em_prior(np.concatenate(samp[base]).astype(np.float64), tp) / np.where(tp > 0, tp, 1.0), 0.0)
            vals = np.concatenate([s[0] for s in store[base]]); idx = np.concatenate([s[1] for s in store[base]]).astype(np.int64)
            pred = idx[np.arange(len(idx)), (vals * w[idx]).argmax(1)]
            r[name] = scores(y, pred, classes, prov)
            r[name]["per_class"] = per_class(y, pred, classes)
        if res is not None:
            res["test"][wk] = r
            if out_json:
                json.dump(res, open(out_json, "w"), indent=1)
        log(f"   {wk} ({len(y):,} flows): " + "  ".join(
            f"{m} acc {100 * r[m]['accuracy']:.2f} F1 {100 * r[m]['macro_f1']:.2f} prov {100 * r[m]['provider_accuracy']:.2f}"
            for m in MODES if m in r))
    return res


MODES = ("raw", "provider", "prior", "prior_provider", "stable_view", "projected")


def measure_latency(model, seq, aux, reps=200):
    """Inference time of the trained model (no data loading), on GPU and on CPU.
    batch 1 = latency of classifying a single flow; larger batches = throughput."""
    import tensorflow as tf
    f = tf.function(lambda s, x, m: model([s, x, m], training=False), reduce_retracing=True)
    out = {}
    devs = [("GPU", "/GPU:0")] if tf.config.list_physical_devices("GPU") else []
    devs.append(("CPU", "/CPU:0"))
    for dname, dev in devs:
        for b in (1, 32, 1024, 8192):
            if b > len(seq):
                continue
            if dname == "CPU" and b > 1024:
                continue
            with tf.device(dev):
                s_ = tf.constant(seq[:b]); x_ = tf.constant(aux[:b]); m_ = tf.ones((b, 1), tf.float32)
                for _ in range(5):
                    first(f(s_, x_, m_)).numpy()
                n = reps if b <= 32 else max(10, reps // 10)
                times = []
                for _ in range(n):
                    t = time.perf_counter(); first(f(s_, x_, m_)).numpy(); times.append(time.perf_counter() - t)
            times = np.array(times)
            out[f"{dname}_b{b}"] = dict(batch=b, median_ms=float(np.median(times) * 1000), p95_ms=float(np.percentile(times, 95) * 1000),
                                        us_per_flow=float(np.median(times) / b * 1e6), flows_per_s=int(b / np.median(times)))
    # feature preparation from the stored packet arrays (CPU, numpy)
    d = dict(gaps=seq[:8192, :, 0], dirs=seq[:8192, :, 1], sizes=seq[:8192, :, 2] * 1500, aux=aux[:8192])
    t = time.perf_counter()
    for _ in range(5):
        to_inputs(d)
    out["prep_us_per_flow"] = float((time.perf_counter() - t) / 5 / len(d["gaps"]) * 1e6)
    return out


def measure_compute(model, seq, aux, batches=(1, 8, 32, 128, 1024, 8192), xla=(False, True)):
    """Pure model computation time: inputs already on the device, outputs stay on the device.
    The model runs n times inside ONE compiled loop (tf.while_loop), so Python / TensorFlow dispatch
    and host<->GPU copies are paid once per loop, not per call; the fixed part is removed by timing
    two loop lengths: time per call = (t(n2) - t(n1)) / (n2 - n1).  Each iteration perturbs the input
    slightly so the computation cannot be hoisted out of the loop."""
    import tensorflow as tf
    out = {}
    devs = [("GPU", "/GPU:0")] if tf.config.list_physical_devices("GPU") else []
    devs.append(("CPU", "/CPU:0"))
    for dname, dev in devs:
        for use_xla in xla:
            if use_xla and dname == "CPU":
                continue
            for b in batches:
                if b > len(seq) or (dname == "CPU" and b > 1024):
                    continue
                try:
                    with tf.device(dev):
                        s_ = tf.constant(seq[:b]); x_ = tf.constant(aux[:b]); m_ = tf.ones((b, 1), tf.float32)

                        @tf.function(jit_compile=use_xla, reduce_retracing=True)
                        def loop(s, x, m, n):
                            def body(i, acc):
                                eps = tf.cast(i, s.dtype) * 1e-7
                                o = first(model([s + eps, x, m], training=False))
                                return i + 1, acc + tf.cast(o[0, 0], tf.float32)
                            _, acc = tf.while_loop(lambda i, a: i < n, body, [tf.constant(0), tf.constant(0.0)])
                            return acc
                        n1 = 5
                        n2 = 400 if b <= 128 else (100 if b <= 1024 else 30)
                        if dname == "CPU":
                            n2 = max(n1 + 5, n2 // 10)
                        loop(s_, x_, m_, tf.constant(n1)).numpy()          # compile + warm-up
                        def timed(n, k=3):
                            best = 1e9
                            for _ in range(k):
                                t = time.perf_counter(); loop(s_, x_, m_, tf.constant(n)).numpy()
                                best = min(best, time.perf_counter() - t)
                            return best
                        dt = max(1e-9, (timed(n2) - timed(n1)) / (n2 - n1))
                    out[f"{dname}{'_xla' if use_xla else ''}_b{b}"] = dict(
                        device=dname, xla=use_xla, batch=b, ms_per_call=dt * 1000, us_per_flow=dt / b * 1e6,
                        flows_per_s=int(b / dt))
                except Exception as e:
                    log(f"   compute timing {dname} xla={use_xla} b={b} skipped: {str(e).splitlines()[0][:120]}")
    return out


def compute_table(lat):
    L = ["Model computation only (input already on the device, output left on the device; no data loading, "
         "no Python/TensorFlow dispatch, no copy back):", "",
         "| Device | XLA | Batch | Time per call (ms) | Per flow (us) | Flows/s |", "|---|---|---|---|---|---|"]
    for k, v in lat.items():
        L.append(f"| {v['device']} | {'yes' if v['xla'] else 'no'} | {v['batch']} | {v['ms_per_call']:.4f} | "
                 f"{v['us_per_flow']:.3f} | {v['flows_per_s']:,} |")
    return L


def latency_stage(a):
    """Re-measure the computation time of trained runs, e.g. on an idle GPU."""
    import types
    meta = json.load(open(os.path.join(a.cache, "meta.json")))
    classes = meta["classes"]; C = len(classes); cid = {c: i for i, c in enumerate(classes)}
    n_prov = len(set(provider(c) for c in classes))
    tf, keras, layers = import_tf(a.gpu_mem)
    keras.mixed_precision.set_global_policy("mixed_float16")
    d = load_part(meta["parts"][TEST_WEEKS[0]][0][0], cid)
    seq, aux = to_inputs(d)
    seq, aux = seq[:8192], aux[:8192]
    for r in a.runs:
        res = json.load(open(os.path.join(r, "results.json")))
        cfg = types.SimpleNamespace(**res["config"])
        mm = os.path.join(r, "model_meta.npz")
        lut = None
        if os.path.exists(mm):
            z = np.load(mm); Kc, mu, sd = z["Kc"], z["aux_mean"], z["aux_std"]
            lut = z["size_lut"] if "size_lut" in z.files and len(z["size_lut"]) else None
        else:                                   # older runs: K from the results, aux statistics from this part
            Kc = np.array([res["signatures_per_class"][c] for c in classes])
            mu, sd = aux.mean(0), aux.std(0)
        model, _, _ = build(C, Kc, cfg, mu, sd, n_prov=n_prov, size_lut=lut)
        model.load_weights(os.path.join(r, "proto2.weights.h5"))
        log(f"{r}: measuring model computation time ...")
        lat = measure_compute(model, seq, aux)
        res["compute_latency"] = lat
        json.dump(res, open(os.path.join(r, "results.json"), "w"), indent=1)
        L = [f"# Computation time of {r}", "", f"Parameters {model.count_params():,}.", ""] + compute_table(lat)
        open(os.path.join(r, "latency.md"), "w").write("\n".join(L) + "\n")
        for k, v in lat.items():
            log(f"   {k:12s}: {v['ms_per_call']:.4f} ms per call, {v['us_per_flow']:.3f} us per flow, {v['flows_per_s']:,} flows/s")
        log(f"   written {os.path.join(r, 'latency.md')}")


# ==============================================================================================
# stage 2: train + evaluate
# ==============================================================================================
def train(a):
    meta = json.load(open(os.path.join(a.cache, "meta.json")))
    classes = meta["classes"]; C = len(classes); cid = {c: i for i, c in enumerate(classes)}
    prov_names = sorted(set(provider(c) for c in classes))
    prov = np.array([prov_names.index(provider(c)) for c in classes])
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    tf, keras, layers = import_tf(a.gpu_mem)
    tf.random.set_seed(a.seed)
    keras.mixed_precision.set_global_policy("mixed_float16")

    # ---- W-44: load every part, fixed 80:20 split (seed 2022), independent of the model seed ----
    log("loading W-44 ...")
    split_rng = np.random.default_rng(2022)
    D = defaultdict(list)
    for fn, _ in meta["parts"][TRAIN_WEEK]:
        d = load_part(fn, cid)
        tr = split_rng.random(len(d["y"])) < 0.8
        for k, v in d.items():
            D[k].append(v)
        D["is_train"].append(tr)
    D = {k: np.concatenate(v) for k, v in D.items()}
    tr_idx = np.where(D["is_train"])[0]; va_pool = np.where(~D["is_train"])[0]
    va = va_pool if len(va_pool) <= a.val_size else np.sort(rng.choice(va_pool, a.val_size, replace=False))
    by_class = [tr_idx[D["y"][tr_idx] == c] for c in range(C)]
    nat = np.array([len(p) for p in by_class], np.float64)
    cap = a.cap if a.cap > 0 else 10 ** 12
    log(f"W-44: {len(D['y']):,} flows | training {len(tr_idx):,} (80 %) | validation {len(va):,} of {len(va_pool):,} "
        f"held-out | {C} classes")

    # ---- signatures per class ----
    if a.k_mode == "adaptive":
        n80 = pattern_n80({k: D[k][tr_idx] for k in ("dirs", "sizes", "y")}, C, rng=rng)
        Kc = np.clip(np.round(a.k_scale * np.log2(1 + n80)), a.k_min, a.k_max).astype(int)
    else:
        n80 = np.zeros(C, int); Kc = np.full(C, a.k, int)
    aux_s = D["aux"][rng.choice(tr_idx, min(len(tr_idx), 500000), replace=False)].astype(np.float32)
    aux_mean, aux_std = aux_s.mean(0), aux_s.std(0)
    size_lut = (size_token_lut(D["sizes"][tr_idx[:2000000]], D["dirs"][tr_idx[:2000000]], top=a.tok_top)
                if a.size_tokens == "on" else None)
    model, embed, valid = build(C, Kc, a, aux_mean, aux_std, n_prov=len(prov_names), size_lut=size_lut)
    per_epoch = epoch_counts(nat, a)
    train_prior = (per_epoch + 1) / (per_epoch + 1).sum()
    np.savez(os.path.join(a.out, "model_meta.npz"), Kc=Kc, aux_mean=aux_mean, aux_std=aux_std,
             train_prior=train_prior, classes=np.array(classes),
             size_lut=size_lut if size_lut is not None else np.zeros(0, np.int32))
    variant = (f"views={'two, view dropout ' + format(a.view_dropout, 'g') if a.view_dropout > 0 else 'single (no dropout)'}; "
               f"aux={a.aux}; aug={a.aug}{f' (+-{a.shift_bytes:g} B, packets {a.shift_first}-{a.shift_last})' if a.aug == 'shift' else ''}; "
               f"signatures={'adaptive ' + str(int(Kc.min())) + '-' + str(int(Kc.max())) + ' (mean ' + format(Kc.mean(), '.1f') + ')' if a.k_mode == 'adaptive' else 'fixed K=' + str(a.k)}; "
               f"{'soft balance q=' + format(a.balance_power, 'g') + ' (' + format(a.epoch_flows, ',') + ' flows/epoch)' if a.balance_power >= 0 else 'cap=' + ('none' if a.cap <= 0 else str(a.cap))}"
               f"{'; provider head weight ' + format(a.provider_weight, 'g') if a.provider_weight > 0 else ''}"
               f"{'; encoder two-branch' if a.encoder == 'two-branch' else ''}"
               f"{'; size tokens (top ' + str(a.tok_top) + ' exact client, dim ' + str(a.tok_dim) + ', server ' + ('exact full-size + ' if a.server_tokens == 'full-exact' else '') + str(SRV_BUCKET) + ' B bins)' if a.size_tokens == 'on' else ''}")
    if a.zero_first:
        variant += f"; packets 1-{a.zero_first} zeroed (no handshake)"
    log(f"ProtoSig v2: {variant}; parameters {model.count_params():,}")

    seq_va, aux_va = to_inputs(D, va); y_va = D["y"][va]
    one_va = np.ones((len(va), 1), np.float32)
    wpath = os.path.join(a.out, "proto2.weights.h5")
    best_ep, history = None, []
    if a.eval_only:
        model.load_weights(wpath); log(f"loaded {wpath}")
        old = os.path.join(a.out, "results.json")
        if os.path.exists(old):
            oj = json.load(open(old)); best_ep = oj.get("best_epoch"); history = oj.get("history", [])
    else:
        best, wait, t0 = -1.0, 0, time.time()
        for ep in range(1, a.epochs + 1):
            idx = np.concatenate([p if len(p) <= m_c else rng.choice(p, int(m_c), replace=False)
                                  for p, m_c in zip(by_class, per_epoch) if len(p) and m_c > 0])
            if a.epoch_size and len(idx) > a.epoch_size:
                idx = rng.choice(idx, a.epoch_size, replace=False)
            rng.shuffle(idx)
            ls, ac, ns = [], [], []
            for s0 in range(0, len(idx), a.slice):
                part = idx[s0:s0 + a.slice]
                seq, aux = to_inputs(D, part)
                if a.aug == "shift":
                    seq = augment_shift(seq, rng, a.shift_bytes, a.shift_first, a.shift_last)
                m = (rng.random((len(part), 1)) >= a.view_dropout).astype(np.float32)
                yp = D["y"][part]
                tgt = [yp, prov[yp]] if isinstance(model.output, list) else yp
                h = model.fit([seq, aux, m], tgt, batch_size=a.batch, epochs=1, verbose=0)
                acc_key = next(k for k in h.history if k.endswith("accuracy") and "provider" not in k)
                ls.append(h.history["loss"][0]); ac.append(h.history[acc_key][0]); ns.append(len(part))
            sim = first(model.predict([seq_va, aux_va, one_va], batch_size=8192, verbose=0))
            acc = float((sim.argmax(1) == y_va).mean())
            if acc > best:
                best, best_ep, wait = acc, ep, 0
                model.save_weights(wpath)
            else:
                wait += 1
                if wait % 3 == 0:
                    lr = float(keras.backend.get_value(model.optimizer.learning_rate))
                    model.optimizer.learning_rate.assign(lr * 0.5)
            history.append(dict(epoch=ep, loss=float(np.average(ls, weights=ns)), train_acc=float(np.average(ac, weights=ns)),
                                val_acc=acc, lr=float(keras.backend.get_value(model.optimizer.learning_rate)),
                                minutes=(time.time() - t0) / 60))
            log(f"epoch {ep:3d}  loss {np.average(ls, weights=ns):.4f}  train acc {100 * np.average(ac, weights=ns):.2f}  "
                f"val acc {100 * acc:.2f}  (best {100 * best:.2f} @ {best_ep})  {(time.time() - t0) / 60:.1f} min")
            if wait >= a.patience:
                log("early stopping"); break
        model.load_weights(wpath)
    P = model.get_layer("signatures").get_weights()[0]
    Kmax = valid.shape[1]

    # ---- validation, real-flow signatures ----
    Zva, Wva = predict(embed, seq_va, aux_va, 1.0)
    res = dict(variant=variant, config=vars(a), params=int(model.count_params()), best_epoch=best_ep, history=history,
               train_flows=int(len(tr_idx)), val_flows=int(len(va)), classes=classes,
               train_per_epoch=[int(x) for x in per_epoch],
               signatures_per_class={classes[c]: int(Kc[c]) for c in range(C)},
               val=scores(y_va, class_sim(Zva, P, valid).argmax(1), classes, prov), test={})
    if a.view_dropout > 0:
        Zs, _ = predict(embed, seq_va, aux_va, 0.0)
        res["val_stable_view"] = scores(y_va, class_sim(Zs, P, valid).argmax(1), classes, prov)
    pj = np.concatenate([p if len(p) <= 20000 else rng.choice(p, 20000, replace=False) for p in by_class if len(p)])
    seq_pj, aux_pj = to_inputs(D, pj)
    Zpj, _ = predict(embed, seq_pj, aux_pj, 1.0)
    Pn = P / np.linalg.norm(P, axis=1, keepdims=True)
    Pp, src = Pn.copy(), np.full(C * Kmax, -1)
    for c in range(C):
        i = np.where(D["y"][pj] == c)[0]
        if len(i) == 0:
            continue
        cos = Zpj[i] @ Pn[c * Kmax:(c + 1) * Kmax].T
        for k in range(Kc[c]):
            j = i[cos[:, k].argmax()]
            Pp[c * Kmax + k], src[c * Kmax + k] = Zpj[j], j
    res["val_projected"] = scores(y_va, class_sim(Zva, Pp, valid).argmax(1), classes, prov)
    np.save(os.path.join(a.out, "signatures_projected.npy"), Pp)
    log("measuring inference latency ...")
    res["latency"] = measure_latency(model, seq_va, aux_va)
    res["flows_per_s"] = max(v["flows_per_s"] for k, v in res["latency"].items() if isinstance(v, dict))
    for k, v in res["latency"].items():
        if isinstance(v, dict):
            log(f"   {k:10s}: median {v['median_ms']:.3f} ms per call, {v['us_per_flow']:.2f} us per flow, {v['flows_per_s']:,} flows/s")
    log(f"   feature preparation: {res['latency']['prep_us_per_flow']:.2f} us per flow")
    log("measuring model computation time (input on device, no dispatch, no copy back) ...")
    res["compute_latency"] = measure_compute(model, seq_va, aux_va)
    for k, v in res["compute_latency"].items():
        log(f"   {k:12s}: {v['ms_per_call']:.4f} ms per call, {v['us_per_flow']:.3f} us per flow, {v['flows_per_s']:,} flows/s")
    v = res["val"]
    log(f"validation ({len(va):,} flows): acc {100 * v['accuracy']:.2f}  macro-F1 {100 * v['macro_f1']:.2f}  provider acc "
        f"{100 * v['provider_accuracy']:.2f} | real-flow signatures acc {100 * res['val_projected']['accuracy']:.2f}"
        + (f" | stable view only acc {100 * res['val_stable_view']['accuracy']:.2f}" if a.view_dropout > 0 else ""))
    write_signatures(a, classes, Kc, Kmax, Pp, src, Zva, Wva, y_va, D, pj, n80)

    # ---- provider-consistent decision: beta chosen on W-44 validation only ----
    scorer = make_scorer(model, P, Pp, valid, a.scale, prov)
    members = [scorer]
    beta = None
    if scorer[1]:
        ov = score_arrays(members, seq_va, aux_va, 1.0)
        beta, accs = choose_beta(ov["p"], ov["lprov"], y_va)
        res["beta"] = beta; res["beta_val_accuracy"] = accs
        res["val_provider"] = scores(y_va, provider_consistent(ov["p"], ov["lprov"], beta).argmax(1), classes, prov)
        log(f"provider-consistent decision: beta {beta} chosen on validation (" +
            ", ".join(f"{b}: {100 * v:.2f}" for b, v in accs.items()) + ")")
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)

    # ---- test weeks (GPU scoring, one pass per part) ----
    del D
    evaluate_weeks(members, meta, cid, classes, prov, a, train_prior, beta, rng, stable=a.view_dropout > 0,
                   out_json=os.path.join(a.out, "results.json"), res=res)
    write_report(a, res)


def write_signatures(a, classes, Kc, Kmax, Pp, src, Zva, Wva, y_va, D, pj, n80):
    Pn = Pp / np.linalg.norm(Pp, axis=1, keepdims=True)
    L = ["# Class signatures learned by ProtoSig v2", "",
         "Each signature is a real W-44 training flow. Share = part of the class's validation flows matching it; "
         "packets = signed sizes in bytes (+ client, - server); gaps in ms; key packets = highest attention weight.", "",
         "| Class | K | Patterns for 80% | Sig | Share | First packets (bytes) | Gaps (ms) | Key packets |",
         "|---|---|---|---|---|---|---|---|"]
    out = []
    for c, name in enumerate(classes):
        i = np.where(y_va == c)[0]
        if len(i) == 0:
            continue
        cos = Zva[i] @ Pn[c * Kmax:c * Kmax + Kc[c]].T
        asg = cos.argmax(1)
        for k in range(Kc[c]):
            j = i[asg == k]; s = src[c * Kmax + k]
            if len(j) == 0 or s < 0:
                continue
            row = pj[s]
            nreal = int((D["dirs"][row] != 0).sum())
            sizes = [int(D["dirs"][row, t]) * int(D["sizes"][row, t]) for t in range(min(12, nreal))]
            gaps = [round(float(np.expm1(D["gaps"][row, t])), 1) for t in range(min(12, nreal))]
            key = (np.argsort(-Wva[j].mean(0))[:3] + 1).tolist()
            share = len(j) / len(i)
            out.append(dict(cls=name, k=k, K=int(Kc[c]), share=share, sizes=sizes, gaps_ms=gaps, key_packets=sorted(key)))
            if share >= 0.02:
                L.append(f"| {name} | {Kc[c]} | {n80[c] if n80[c] else '-'} | {k} | {100 * share:.0f}% | "
                         f"{' '.join(f'{v:+d}' for v in sizes)} | {' '.join(map(str, gaps))} | {', '.join(map(str, sorted(key)))} |")
    json.dump(out, open(os.path.join(a.out, "signatures.json"), "w"), indent=1)
    open(os.path.join(a.out, "signatures.md"), "w").write("\n".join(L) + "\n")


def write_report(a, res):
    modes = [m for m in MODES if m in next(iter(res["test"].values()))]
    v = res["val"]
    L = ["# ProtoSig v2 results", "", f"Variant: {res['variant']}.", "",
         f"Parameters {res['params']:,}; best epoch {res['best_epoch']}; seed {a.seed}; test stride {a.test_stride}; "
         f"best throughput {res['flows_per_s']:,} flows/s.", "",
         "End-to-end inference call (Keras call incl. dispatch and copies; batch 1 = one flow):", "",
         "| Device | Batch | Median per call (ms) | p95 (ms) | Per flow (us) | Flows/s |", "|---|---|---|---|---|---|"]
    for k, lv in res["latency"].items():
        if isinstance(lv, dict):
            L.append(f"| {k.split('_')[0]} | {lv['batch']} | {lv['median_ms']:.3f} | {lv['p95_ms']:.3f} | {lv['us_per_flow']:.2f} | {lv['flows_per_s']:,} |")
    L += [""] + (compute_table(res["compute_latency"]) + [""] if res.get("compute_latency") else [])
    L += ["The table above (end-to-end call) includes the Python/TensorFlow call and the copies to and from the GPU.", "",
          f"Feature preparation from the packet arrays: {res['latency']['prep_us_per_flow']:.2f} us per flow (CPU).", "",
         f"Validation (held-out 20 % of W-44, {v['n']:,} flows): accuracy {100 * v['accuracy']:.2f}, macro-F1 "
         f"{100 * v['macro_f1']:.2f}, provider accuracy {100 * v['provider_accuracy']:.2f}; real-flow signatures "
         f"{100 * res['val_projected']['accuracy']:.2f}" + (f"; stable view only {100 * res['val_stable_view']['accuracy']:.2f}"
                                                            if "val_stable_view" in res else "")
         + (f"; provider-consistent (beta {res['beta']}) {100 * res['val_provider']['accuracy']:.2f}" if "val_provider" in res else "")
         + ".", "",
         "| Week | Flows | Mode | Accuracy | Macro-F1 | Weighted-F1 | Macro-P | Macro-R | Provider acc |",
         "|---|---|---|---|---|---|---|---|---|"]
    for wk, r in res["test"].items():
        for m in modes:
            s = r[m]
            L.append(f"| {wk} | {r['n_flows']:,} | {m} | {100 * s['accuracy']:.2f} | {100 * s['macro_f1']:.2f} | "
                     f"{100 * s['weighted_f1']:.2f} | {100 * s['macro_precision']:.2f} | {100 * s['macro_recall']:.2f} | "
                     f"{100 * s['provider_accuracy']:.2f} |")
    for m in modes:
        L.append(f"| mean | | {m} | " + " | ".join(f"{100 * np.mean([r[m][k] for r in res['test'].values()]):.2f}"
                                                for k in ("accuracy", "macro_f1", "weighted_f1", "macro_precision",
                                                          "macro_recall", "provider_accuracy")) + " |")
    L += ["", "raw = model as trained (both views); provider = class score x provider-head score^beta (beta chosen on W-44 "
          "validation); prior / prior_provider = the same + EM estimate of the week's class mix from its unlabeled flows "
          "(no labels); stable_view = the same model with the volatile view switched off; "
          "prior = + EM estimate of the week's class mix from its unlabeled flows (no labels); projected = signatures "
          "replaced by real training flows. Provider acc counts a prediction as right when the provider matches "
          "(google-*, facebook-*, ...)."]
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n")
    log(f"report: {os.path.join(a.out, 'report.md')}, signatures: {os.path.join(a.out, 'signatures.md')}")


def ensemble(a):
    """Average the class (and provider) probabilities of several trained runs, e.g. the 3 final seeds,
    and evaluate on the test weeks with every mode. beta = mean of the members' validation betas."""
    import types
    if not a.runs or len(a.runs) < 2:
        raise SystemExit("--runs needs at least two finished run folders")
    meta = json.load(open(os.path.join(a.cache, "meta.json")))
    classes = meta["classes"]; C = len(classes); cid = {c: i for i, c in enumerate(classes)}
    prov_names = sorted(set(provider(c) for c in classes))
    prov = np.array([prov_names.index(provider(c)) for c in classes])
    tf, keras, layers = import_tf(a.gpu_mem)
    keras.mixed_precision.set_global_policy("mixed_float16")
    keras.backend.clear_session()
    members, priors, betas, stable = [], [], [], True
    for r in a.runs:
        mm = os.path.join(r, "model_meta.npz")
        if not os.path.exists(mm):
            raise SystemExit(f"{mm} missing - only runs trained with this version of protosig.py can be ensembled")
        z = np.load(mm)
        rr = json.load(open(os.path.join(r, "results.json")))
        cfg = types.SimpleNamespace(**rr["config"])
        zf = int(getattr(cfg, "zero_first", 0) or 0)
        if members and zf != ZERO_FIRST:
            raise SystemExit("runs with different --zero-first cannot be ensembled")
        set_zero_first(zf)
        lut = z["size_lut"] if "size_lut" in z.files and len(z["size_lut"]) else None
        model, embed, valid = build(C, z["Kc"], cfg, z["aux_mean"], z["aux_std"], n_prov=len(prov_names), clear=False, size_lut=lut)
        model.load_weights(os.path.join(r, "proto2.weights.h5"))
        P = model.get_layer("signatures").get_weights()[0]
        Pp = np.load(os.path.join(r, "signatures_projected.npy")) if os.path.exists(os.path.join(r, "signatures_projected.npy")) else P
        members.append(make_scorer(model, P, Pp, valid, cfg.scale, prov))
        priors.append(z["train_prior"])
        if rr.get("beta") is not None:
            betas.append(rr["beta"])
        stable &= getattr(cfg, "view_dropout", 0) > 0
        log(f"loaded {r}" + (f" (beta {rr['beta']})" if rr.get("beta") is not None else ""))
    train_prior = np.mean(priors, 0)
    beta = float(np.mean(betas)) if betas else None
    os.makedirs(a.out, exist_ok=True)
    res = dict(runs=a.runs, beta=beta, test={})
    evaluate_weeks(members, meta, cid, classes, prov, a, train_prior, beta, np.random.default_rng(a.seed),
                   stable=stable, out_json=os.path.join(a.out, "results.json"), res=res)
    modes = [m for m in MODES if m in next(iter(res["test"].values()))]
    L = [f"# Ensemble of {len(a.runs)} runs: {', '.join(a.runs)}", "",
         f"Provider-consistent beta = {beta} (mean of the members' validation choices). Test stride {a.test_stride}.", "",
         "| Week | Flows | Mode | Accuracy | Macro-F1 | Weighted-F1 | Macro-P | Macro-R | Provider acc |",
         "|---|---|---|---|---|---|---|---|---|"]
    for wk, r in res["test"].items():
        for m in modes:
            s_ = r[m]
            L.append(f"| {wk} | {r['n_flows']:,} | {m} | {100 * s_['accuracy']:.2f} | {100 * s_['macro_f1']:.2f} | "
                     f"{100 * s_['weighted_f1']:.2f} | {100 * s_['macro_precision']:.2f} | {100 * s_['macro_recall']:.2f} | "
                     f"{100 * s_['provider_accuracy']:.2f} |")
    for m in modes:
        L.append(f"| mean | | {m} | " + " | ".join(f"{100 * np.mean([r[m][k] for r in res['test'].values()]):.2f}"
                                                for k in ("accuracy", "macro_f1", "weighted_f1", "macro_precision",
                                                          "macro_recall", "provider_accuracy")) + " |")
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n")
    log(f"report: {os.path.join(a.out, 'report.md')}")


# ==============================================================================================
# Unsupervised signature adaptation (no test labels)
# ==============================================================================================
def load_members(a, prov_names, prov, C):
    """Load trained runs: model, learned signatures P, real-flow signatures Pp, valid mask, config."""
    import types
    tf, keras, layers = import_tf(a.gpu_mem)
    keras.mixed_precision.set_global_policy("mixed_float16")
    keras.backend.clear_session()
    out = []
    for r in a.runs:
        mm = os.path.join(r, "model_meta.npz")
        if not os.path.exists(mm):
            raise SystemExit(f"{mm} missing - only runs trained with this version of protosig.py can be adapted")
        z = np.load(mm)
        rr = json.load(open(os.path.join(r, "results.json")))
        cfg = types.SimpleNamespace(**rr["config"])
        zf = int(getattr(cfg, "zero_first", 0) or 0)
        if out and zf != ZERO_FIRST:
            raise SystemExit("runs with different --zero-first cannot be combined")
        set_zero_first(zf)
        lut = z["size_lut"] if "size_lut" in z.files and len(z["size_lut"]) else None
        model, embed, valid = build(C, z["Kc"], cfg, z["aux_mean"], z["aux_std"], n_prov=len(prov_names), clear=False, size_lut=lut)
        model.load_weights(os.path.join(r, "proto2.weights.h5"))
        P = model.get_layer("signatures").get_weights()[0].astype(np.float32)
        P = P / np.linalg.norm(P, axis=1, keepdims=True)
        fp = os.path.join(r, "signatures_projected.npy")
        Pp = np.load(fp) if os.path.exists(fp) else P
        net = keras.Model(model.inputs, model.get_layer("embedding").output)

        @tf.function(reduce_retracing=True)
        def emb(seq, aux, m, net=net):
            return tf.math.l2_normalize(tf.cast(net([seq, aux, m], training=False), tf.float32), axis=1)
        out.append(dict(run=r, model=model, P=P, Pp=Pp, valid=np.asarray(valid, np.float32), cfg=cfg, emb=emb,
                        prior=z["train_prior"], beta=rr.get("beta"), res=rr))
        log(f"loaded {r}: {int(np.asarray(valid).sum())} signatures")
    return out


def embed_sample(mem, meta, cid, wk, n_target, batch=65536):
    """Embeddings (float16) of an evenly spread sample of a week's parts, for every member; labels kept
    only for scoring the selection week, never used by the adaptation itself."""
    import tensorflow as tf
    parts = meta["parts"][wk]
    total = sum(n for _, n in parts)
    step = max(1, int(round(total / max(1, n_target))))
    files = [fn for fn, _ in parts][::step]
    Z = [[] for _ in mem]; Y = []
    t0 = time.time()
    for fn in files:
        d = load_part(fn, cid); seq, aux = to_inputs(d)
        Y.append(d["y"])
        for s0 in range(0, len(seq), batch):
            sq = tf.constant(seq[s0:s0 + batch]); ax = tf.constant(aux[s0:s0 + batch])
            mm = tf.ones((len(seq[s0:s0 + batch]), 1), tf.float32)
            for i, m in enumerate(mem):
                Z[i].append(m["emb"](sq, ax, mm).numpy().astype(np.float16))
    Z = [np.concatenate(z) for z in Z]; Y = np.concatenate(Y)
    log(f"   {wk}: embedded {len(Y):,} flows from {len(files)}/{len(parts)} parts ({(time.time() - t0) / 60:.1f} min)")
    return Z, Y


def _class_probs(tf, z, Pm, vm, C, Kmax, scale, gamma=10.0):
    cos = tf.reshape(tf.matmul(z, Pm, transpose_b=True), (-1, C, Kmax)) + vm[None]
    return tf.nn.softmax(scale * tf.reduce_logsumexp(gamma * cos, axis=2) / gamma), cos


def adapt_signatures(mem, Z, alpha, tau, iters=2, nmin=20, batch=262144, return_pred=False):
    """Self-labelled signature refinement on unlabeled flows of one week.
    Each flow whose ensemble confidence > tau is assigned to its predicted class and to that class's closest
    signature; every signature with >= nmin assigned flows moves towards their mean direction:
        P_new = normalise((1 - alpha) * P_train + alpha * normalise(mean z)).
    Always anchored to the trained signatures, so it cannot run away over iterations."""
    import tensorflow as tf
    C = len(mem[0]["prior"]); Kmax = mem[0]["valid"].shape[1]
    P0 = [m["P"] for m in mem]; Pcur = [p.copy() for p in P0]
    vms = [tf.constant((m["valid"] - 1.0) * 1e4, tf.float32) for m in mem]
    n = len(Z[0]); stats = {}
    for it in range(iters + (1 if return_pred else 0)):
        last = it == iters
        Pt = [tf.constant(p) for p in Pcur]
        S = [tf.zeros((C * Kmax, Pcur[0].shape[1]), tf.float32) for _ in mem]
        N = tf.zeros((C * Kmax,), tf.float32)
        pred = []
        for s0 in range(0, n, batch):
            zs = [tf.constant(Z[i][s0:s0 + batch].astype(np.float32)) for i in range(len(mem))]
            ps, coss = zip(*[_class_probs(tf, zs[i], Pt[i], vms[i], C, Kmax, m["cfg"].scale) for i, m in enumerate(mem)])
            p = tf.add_n(list(ps)) / len(mem)
            cls = tf.argmax(p, axis=1, output_type=tf.int32)
            if last:
                pred.append(cls.numpy()); continue
            keep = tf.reduce_max(p, axis=1) > tau
            ck = tf.boolean_mask(cls, keep)
            Nadd = None
            for i in range(len(mem)):
                ci = tf.gather(tf.boolean_mask(coss[i], keep), ck, axis=1, batch_dims=1)   # (n_keep, Kmax)
                slot = ck * Kmax + tf.argmax(ci, axis=1, output_type=tf.int32)
                S[i] = S[i] + tf.math.unsorted_segment_sum(tf.boolean_mask(zs[i], keep), slot, C * Kmax)
                if Nadd is None:
                    Nadd = tf.math.unsorted_segment_sum(tf.ones_like(slot, tf.float32), slot, C * Kmax)
            if Nadd is not None:
                N = N + Nadd
        if last:
            break
        Nn = N.numpy()
        upd = Nn >= nmin
        for i in range(len(mem)):
            mu = S[i].numpy(); mu = mu / np.maximum(np.linalg.norm(mu, axis=1, keepdims=True), 1e-9)
            new = (1 - alpha) * P0[i] + alpha * mu
            new = new / np.maximum(np.linalg.norm(new, axis=1, keepdims=True), 1e-9)
            Pcur[i] = np.where(upd[:, None], new, P0[i]).astype(np.float32)
        stats = dict(confident_share=float(Nn.sum() / n), signatures_moved=int(upd.sum()),
                     signatures_total=int(mem[0]["valid"].sum()))
    return (Pcur, stats, np.concatenate(pred)) if return_pred else (Pcur, stats)


def adapt_stage(a):
    """Adapt the class signatures to each test week from its unlabeled flows, then score every flow.
    alpha and tau are chosen on W-45 (the development week) only.
      adapt_same : signatures adapted on the same week's unlabeled traffic (transductive, like the prior EM)
      adapt_prev : signatures adapted on the PREVIOUS week's unlabeled traffic (causal deployment:
                   W-46 is classified with signatures refreshed on W-45, W-47 with W-46)"""
    if not a.runs:
        raise SystemExit("--runs: trained run folder(s); several = ensemble")
    meta = json.load(open(os.path.join(a.cache, "meta.json")))
    classes = meta["classes"]; C = len(classes); cid = {c: i for i, c in enumerate(classes)}
    prov_names = sorted(set(provider(c) for c in classes))
    prov = np.array([prov_names.index(provider(c)) for c in classes])
    out = a.out if a.out != "v2_results" else ("_".join(a.runs) + "_adapt")
    os.makedirs(out, exist_ok=True)
    mem = load_members(a, prov_names, prov, C)
    train_prior = np.mean([m["prior"] for m in mem], 0)
    betas = [m["beta"] for m in mem if m["beta"] is not None]
    beta = float(np.mean(betas)) if betas else None

    # ---- choose alpha, tau on the development week only ----
    dev = TEST_WEEKS[0]
    log(f"embedding a sample of every test week ({a.adapt_flows:,} flows each) ...")
    samples = {wk: embed_sample(mem, meta, cid, wk, a.adapt_flows) for wk in TEST_WEEKS}
    Zd, Yd = samples[dev]
    _, _, p0 = adapt_signatures(mem, Zd, 0.0, 1.1, iters=0, return_pred=True)
    base = float((p0 == Yd).mean())
    grid = {}
    log(f"choosing alpha / tau on {dev} (sample accuracy without adaptation {100 * base:.2f}) ...")
    for al in a.adapt_alpha:
        for ta in a.adapt_tau:
            _, st, pr = adapt_signatures(mem, Zd, al, ta, iters=a.adapt_iters, nmin=a.adapt_nmin, return_pred=True)
            acc = float((pr == Yd).mean())
            grid[f"{al}_{ta}"] = dict(alpha=al, tau=ta, accuracy=acc, **st)
            log(f"   alpha {al:.2f} tau {ta:.2f}: acc {100 * acc:.2f} ({100 * (acc - base):+.2f}); "
                f"{100 * st['confident_share']:.1f}% flows used, {st['signatures_moved']}/{st['signatures_total']} signatures moved")
    best = max(grid.values(), key=lambda g: (g["accuracy"], -g["alpha"]))
    al, ta = best["alpha"], best["tau"]
    log(f"chosen on {dev}: alpha {al}, tau {ta} ({100 * (best['accuracy'] - base):+.2f} on the {dev} sample)")
    del Zd

    # ---- adapted signatures for every week (labels never used) ----
    Pw = {}
    for wk in TEST_WEEKS:
        Pw[wk], st = adapt_signatures(mem, samples[wk][0], al, ta, iters=a.adapt_iters, nmin=a.adapt_nmin)
        log(f"   {wk}: {100 * st['confident_share']:.1f}% flows used, {st['signatures_moved']} signatures moved")
    del samples

    res = dict(runs=a.runs, variant=f"{' + '.join(a.runs)} + unsupervised signature adaptation (same week; alpha {al}, tau {ta})",
               beta=beta, adapt=dict(alpha=al, tau=ta, iters=a.adapt_iters, nmin=a.adapt_nmin,
                                     sample_flows=a.adapt_flows, dev_week=dev, dev_sample_base=base, grid=grid),
               test={}, test_prev={})
    rng = np.random.default_rng(a.seed)
    js = os.path.join(out, "results.json")

    def scorers(Ps):
        return [make_scorer(m["model"], P, m["Pp"], m["valid"], m["cfg"].scale, prov) for m, P in zip(mem, Ps)]
    for i, wk in enumerate(TEST_WEEKS):
        log(f"scoring {wk} with signatures adapted on {wk} (same week) ...")
        evaluate_weeks(scorers(Pw[wk]), meta, cid, classes, prov, a, train_prior, beta, rng,
                       out_json=js, res=res, weeks=[wk])
        if i > 0:
            log(f"scoring {wk} with signatures adapted on {TEST_WEEKS[i - 1]} (previous week, causal) ...")
            tmp = dict(test={})
            evaluate_weeks(scorers(Pw[TEST_WEEKS[i - 1]]), meta, cid, classes, prov, a, train_prior, beta, rng,
                           res=tmp, weeks=[wk])
            res["test_prev"][wk] = tmp["test"][wk]
            json.dump(res, open(js, "w"), indent=1)
    for wk in TEST_WEEKS:
        np.save(os.path.join(out, f"signatures_adapted_{wk}.npy"), np.stack(Pw[wk]))

    # ---- report ----
    basel = None
    if a.baseline and os.path.exists(os.path.join(a.baseline, "results.json")):
        basel = json.load(open(os.path.join(a.baseline, "results.json")))
    elif len(mem) == 1:
        basel = mem[0]["res"]
    L = [f"# Unsupervised signature adaptation: {' + '.join(a.runs)}", "",
         f"alpha = {al}, tau = {ta}, {a.adapt_iters} iterations, min {a.adapt_nmin} flows per signature, "
         f"{a.adapt_flows:,} unlabeled flows per week; chosen on {dev} only. No test labels are used by the adaptation.", "",
         "| Week | Flows | Mode | Accuracy | Macro-F1 | Provider acc |", "|---|---|---|---|---|---|"]
    rows = []
    for wk in TEST_WEEKS:
        if basel and wk in basel.get("test", {}):
            rows.append((wk, "no adaptation", basel["test"][wk]["raw"], basel["test"][wk]["n_flows"]))
            if "prior" in basel["test"][wk]:
                rows.append((wk, "no adaptation + prior", basel["test"][wk]["prior"], basel["test"][wk]["n_flows"]))
        rows.append((wk, "adapt same week", res["test"][wk]["raw"], res["test"][wk]["n_flows"]))
        rows.append((wk, "adapt same week + prior", res["test"][wk]["prior"], res["test"][wk]["n_flows"]))
        if wk in res["test_prev"]:
            rows.append((wk, "adapt previous week (causal)", res["test_prev"][wk]["raw"], res["test_prev"][wk]["n_flows"]))
            rows.append((wk, "adapt previous week + prior", res["test_prev"][wk]["prior"], res["test_prev"][wk]["n_flows"]))
    for wk, m, s_, nf in rows:
        L.append(f"| {wk} | {nf:,} | {m} | {100 * s_['accuracy']:.2f} | {100 * s_['macro_f1']:.2f} | {100 * s_['provider_accuracy']:.2f} |")
    L += ["", "Selection grid on the " + dev + " sample (accuracy %):", "", "| alpha | tau | acc | flows used | signatures moved |",
          "|---|---|---|---|---|"]
    for g in grid.values():
        L.append(f"| {g['alpha']} | {g['tau']} | {100 * g['accuracy']:.2f} | {100 * g['confident_share']:.1f}% | {g['signatures_moved']} |")
    open(os.path.join(out, "report.md"), "w").write("\n".join(L) + "\n")
    log(f"report: {os.path.join(out, 'report.md')}")


# ==============================================================================================
# Closed-world evaluation: the 102 service classes only (setting of Luxemburk et al., TMA 2023)
# ==============================================================================================
PUBLISHED = {   # Luxemburk, Hynek, Cejka, "Encrypted traffic classification: the QUIC case", TMA 2023, Table II
                # (102 service labels, 5 runs, 20M-flow test subset); accuracy / macro-F1 in %
    "mm-CNN": {"W-2022-45": (86.27, 86.12), "W-2022-46": (72.79, 80.38), "W-2022-47": (72.35, 80.69)},
    "LightGBM": {"W-2022-45": (87.34, 83.17), "W-2022-46": (77.89, 79.29), "W-2022-47": (76.88, 78.86)},
    "mm-CNN, no handshake": {"W-2022-45": (87.96, 82.55), "W-2022-46": (84.81, 80.95), "W-2022-47": (84.32, 80.41)},
    "LightGBM, no handshake": {"W-2022-45": (87.40, 79.37), "W-2022-46": (83.81, 77.54), "W-2022-47": (83.09, 77.16)},
}


def background_mask(classes):
    return np.array(["background" in c.lower() for c in classes])


def closed_stage(a):
    """Score the trained run(s) on the service flows only, choosing among the service classes only:
    background flows are removed from the test weeks and the background classes get no probability.
    One run = single model; several runs = their ensemble (probability average)."""
    if not a.runs:
        raise SystemExit("--runs: trained run folder(s); several = ensemble")
    meta = json.load(open(os.path.join(a.cache, "meta.json")))
    classes = meta["classes"]; C = len(classes); cid = {c: i for i, c in enumerate(classes)}
    prov_names = sorted(set(provider(c) for c in classes))
    prov = np.array([prov_names.index(provider(c)) for c in classes])
    bg = background_mask(classes)
    if not bg.any():
        raise SystemExit("no background classes found")
    out = a.out if a.out != "v2_results" else ("_".join(a.runs) + "_closed")
    os.makedirs(out, exist_ok=True)
    mem = load_members(a, prov_names, prov, C)
    train_prior = np.mean([m["prior"] for m in mem], 0)
    betas = [m["beta"] for m in mem if m["beta"] is not None]
    beta = float(np.mean(betas)) if betas else None
    members = [make_scorer(m["model"], m["P"], m["Pp"], m["valid"], m["cfg"].scale, prov) for m in mem]
    stable = all(getattr(m["cfg"], "view_dropout", 0) > 0 for m in mem)
    res = dict(runs=a.runs, closed_world=True, prior_fixed=True, excluded_classes=[c for c, b in zip(classes, bg) if b],
               n_classes=int((~bg).sum()), beta=beta, test={},
               variant=f"{' + '.join(a.runs)}, closed world ({int((~bg).sum())} service classes, background flows removed)")
    log(f"closed world: {int((~bg).sum())} classes; excluded {res['excluded_classes']}")
    evaluate_weeks(members, meta, cid, classes, prov, a, train_prior, beta, np.random.default_rng(a.seed),
                   stable=stable, out_json=os.path.join(out, "results.json"), res=res, closed=bg)
    L = [f"# Closed-world evaluation ({res['n_classes']} service classes): {' + '.join(a.runs)}", "",
         "Background flows removed from every test week; the background classes cannot be predicted. "
         "Same setting as Luxemburk et al. (TMA 2023).", "",
         "| Week | Flows | Mode | Accuracy | Macro-F1 | Provider acc |", "|---|---|---|---|---|---|"]
    for wk, r in res["test"].items():
        for m in MODES:
            if m in r:
                L.append(f"| {wk} | {r['n_flows']:,} | {m} | {100 * r[m]['accuracy']:.2f} | {100 * r[m]['macro_f1']:.2f} | "
                         f"{100 * r[m]['provider_accuracy']:.2f} |")
    open(os.path.join(out, "report.md"), "w").write("\n".join(L) + "\n")
    log(f"report: {os.path.join(out, 'report.md')}")

METRICS = ("accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall", "provider_accuracy")
METRIC_NAMES = {"accuracy": "Accuracy", "macro_f1": "Macro-F1", "weighted_f1": "Weighted-F1",
                "macro_precision": "Macro-P", "macro_recall": "Macro-R", "provider_accuracy": "Provider acc"}


def paper(a):
    """Collect everything the paper needs into one folder: paper_results/ (markdown + json + csv + charts)."""
    import csv
    out = a.out if a.out != "v2_results" else "paper_results"
    os.makedirs(out, exist_ok=True)
    meta = json.load(open(os.path.join(a.cache, "meta.json")))
    load = lambda r: json.load(open(os.path.join(r, "results.json")))
    finals = [(r, load(r)) for r in (a.final or []) if os.path.exists(os.path.join(r, "results.json"))]
    finals = [(r, x) for r, x in finals if len(x.get("test", {})) == len(TEST_WEEKS)]
    if not finals:
        raise SystemExit("--final: no finished final runs found")
    ens = load(a.ensemble_dir) if a.ensemble_dir and os.path.exists(os.path.join(a.ensemble_dir, "results.json")) else None
    abl = []
    for item in (a.ablation or []):
        name, r = item.split("=", 1) if "=" in item else (item, item)
        if os.path.exists(os.path.join(r, "results.json")):
            x = load(r)
            if len(x.get("test", {})) == len(TEST_WEEKS):
                abl.append((name, r, x))
    ref = finals[0][1]
    classes = ref["classes"]
    modes = [m for m in MODES if all(m in x["test"][w] for _, x in finals for w in TEST_WEEKS)]
    J = dict(final_runs=[r for r, _ in finals], ensemble=a.ensemble_dir if ens else None, modes=modes)
    L = ["# ProtoSig v2 - results for the paper", "",
         f"Final model: {ref['variant']}.", "",
         f"Seeds: {', '.join(r for r, _ in finals)} (mean +- sample standard deviation over seeds). Every test flow is used "
         f"(test stride {ref['config'].get('test_stride')}). Settings were chosen on W-44 validation and W-45 only.", ""]

    # ---- dataset ----
    wk_flows = {w: sum(n for _, n in meta["parts"][w]) for w in WEEKS}
    L += ["## 1. Data", "", "| Week | Role | Flows (after parsing) |", "|---|---|---|"]
    roles = {WEEKS[0]: "training 80 % / validation 20 %", WEEKS[1]: "test (used to choose settings)",
             WEEKS[2]: "test (drift: server certificate change)", WEEKS[3]: "test"}
    for w in WEEKS:
        L.append(f"| {w} | {roles[w]} | {wk_flows[w]:,} |")
    L += ["", f"Classes: {len(classes)}. Training flows (80 % of W-44): {ref.get('train_flows', 0):,}; validation flows used: "
          f"{ref.get('val_flows', 0):,}. Flows drawn per training epoch: {sum(ref.get('train_per_epoch', [])):,} "
          f"(soft class balance).", ""]
    J["data"] = dict(flows=wk_flows, classes=classes, train_counts=meta.get("train_counts"))
    with open(os.path.join(out, "data_classes.csv"), "w", newline="") as f:
        w_ = csv.writer(f); w_.writerow(["class", "train_flows_W44", "signatures_K"])
        for c in classes:
            w_.writerow([c, meta["train_counts"].get(c, 0), ref["signatures_per_class"].get(c, "")])

    # ---- main results ----
    def ms(vals):
        v = np.array(vals, float)
        return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)
    main = {}
    L += ["## 2. Main results (single models, mean +- std over seeds)", "",
          "| Week | Mode | " + " | ".join(METRIC_NAMES[k] for k in METRICS) + " |", "|---|---|" + "---|" * len(METRICS)]
    for w in TEST_WEEKS + ["mean"]:
        for m in modes:
            row = []
            for k in METRICS:
                if w == "mean":
                    vals = [np.mean([x["test"][ww][m][k] for ww in TEST_WEEKS]) for _, x in finals]
                else:
                    vals = [x["test"][w][m][k] for _, x in finals]
                mu, sd = ms(vals)
                main[(w, m, k)] = (mu, sd)
                row.append(f"{100 * mu:.2f} +- {100 * sd:.2f}")
            L.append(f"| {w} | {m} | " + " | ".join(row) + " |")
    with open(os.path.join(out, "main_results.csv"), "w", newline="") as f:
        w_ = csv.writer(f); w_.writerow(["week", "mode", "metric", "mean", "std"] + [r for r, _ in finals])
        for (w, m, k), (mu, sd) in main.items():
            per = ([x["test"][w][m][k] for _, x in finals] if w != "mean"
                   else [np.mean([x["test"][ww][m][k] for ww in TEST_WEEKS]) for _, x in finals])
            w_.writerow([w, m, k, round(mu, 6), round(sd, 6)] + [round(v, 6) for v in per])
    J["main"] = {f"{w}|{m}|{k}": v for (w, m, k), v in main.items()}
    L += ["", "Validation (W-44 held-out): " + ", ".join(
        f"{r} acc {100 * x['val']['accuracy']:.2f} / macro-F1 {100 * x['val']['macro_f1']:.2f}" for r, x in finals), "",
        "Provider-consistent beta chosen on validation: " + ", ".join(f"{r} {x.get('beta')}" for r, x in finals), "",
        "Real-flow signatures on validation: " + ", ".join(f"{r} {100 * x['val_projected']['accuracy']:.2f}" for r, x in finals), ""]
    drop = [x["test"][TEST_WEEKS[1]]["raw"]["accuracy"] - x["test"][TEST_WEEKS[0]]["raw"]["accuracy"] for _, x in finals]
    L += [f"Drift W-45 -> W-46 (raw accuracy): {100 * np.mean(drop):+.2f} +- {100 * (np.std(drop, ddof=1) if len(drop) > 1 else 0):.2f} points.", ""]

    # ---- ensemble ----
    if ens:
        em = [m for m in MODES if all(m in ens["test"][w] for w in TEST_WEEKS)]
        L += [f"## 3. Ensemble of {len(ens['runs'])} seeds (beta {ens.get('beta')})", "",
              "| Week | Mode | " + " | ".join(METRIC_NAMES[k] for k in METRICS) + " |", "|---|---|" + "---|" * len(METRICS)]
        for w in TEST_WEEKS + ["mean"]:
            for m in em:
                vals = [ens["test"][w][m][k] if w != "mean" else np.mean([ens["test"][ww][m][k] for ww in TEST_WEEKS]) for k in METRICS]
                L.append(f"| {w} | {m} | " + " | ".join(f"{100 * v:.2f}" for v in vals) + " |")
        L.append("")
        J["ensemble"] = ens["test"]


    # ---- closed world (102 service classes) and comparison with published results ----
    cfin = [(r, load(r)) for r in (a.closed_final or []) if os.path.exists(os.path.join(r, "results.json"))]
    cfin = [(r, x) for r, x in cfin if len(x.get("test", {})) == len(TEST_WEEKS)]
    cens = (load(a.closed_ensemble) if a.closed_ensemble and os.path.exists(os.path.join(a.closed_ensemble, "results.json"))
            else None)
    if cens and len(cens.get("test", {})) < len(TEST_WEEKS):
        cens = None
    bgm = background_mask(classes)
    nsrv = int((~bgm).sum())
    if cfin or cens:
        # closed-world prior rows are shown only if they were produced by the fixed prior correction
        cm_ = ["raw"] + (["prior"] if cfin and all(x.get("prior_fixed") for _, x in cfin) else [])
        L += [f"## 3b. Closed world: {nsrv} service classes (background flows removed, background not predictable)", "",
              "| Week | Mode | " + " | ".join(METRIC_NAMES[k] for k in METRICS) + " |", "|---|---|" + "---|" * len(METRICS)]
        cw_rows = {}
        for w in TEST_WEEKS + ["mean"]:
            for m in cm_:
                if cfin:
                    cells = []
                    for k in METRICS:
                        vals = [x["test"][w][m][k] if w != "mean" else np.mean([x["test"][ww][m][k] for ww in TEST_WEEKS]) for _, x in cfin]
                        mu, sd = ms(vals); cw_rows[(w, m, k, "single")] = (mu, sd)
                        cells.append(f"{100 * mu:.2f} +- {100 * sd:.2f}")
                    L.append(f"| {w} | {m} (single, {len(cfin)} seeds) | " + " | ".join(cells) + " |")
                if cens and m in cens["test"][TEST_WEEKS[0]]:
                    vals = [cens["test"][w][m][k] if w != "mean" else np.mean([cens["test"][ww][m][k] for ww in TEST_WEEKS]) for k in METRICS]
                    for k, v in zip(METRICS, vals):
                        cw_rows[(w, m, k, "ensemble")] = (v, 0.0)
                    L.append(f"| {w} | {m} (ensemble) | " + " | ".join(f"{100 * v:.2f}" for v in vals) + " |")
        L.append("")
        with open(os.path.join(out, "closed_world.csv"), "w", newline="") as f:
            w_ = csv.writer(f); w_.writerow(["week", "mode", "metric", "model", "mean", "std"])
            for (w, m, k, kind), (mu, sd) in cw_rows.items():
                w_.writerow([w, m, k, kind, round(mu, 6), round(sd, 6)])
        J["closed_world"] = {f"{w}|{m}|{k}|{kind}": v for (w, m, k, kind), v in cw_rows.items()}

    # comparison table: published (102 services) vs ours (102 closed world and 105 with background)
    L += ["## 3c. Comparison with published results on CESNET-QUIC22 (train W-44, test W-45/46/47)", "",
          "Published: Luxemburk et al., TMA 2023, Table II (102 service labels, mean of 5 runs, 20M-flow test subset). "
          "Ours: every test flow. Accuracy / macro-F1 in %.", "",
          "| Method | Classes | " + " | ".join(f"{w} acc / F1" for w in TEST_WEEKS) + " | Mean acc | Mean F1 |",
          "|---|---|" + "---|" * len(TEST_WEEKS) + "---|---|"]
    comp = []
    for name, v in PUBLISHED.items():
        comp.append((name + " (Luxemburk 2023)", "102", [v[w] for w in TEST_WEEKS]))

    def ours(src, m="raw", mean_sd=False):
        if not src:
            return None
        return [(100 * np.mean([x["test"][w][m]["accuracy"] for _, x in src]),
                 100 * np.mean([x["test"][w][m]["macro_f1"] for _, x in src])) for w in TEST_WEEKS]
    if cfin:
        comp.append((f"ProtoSig v2, single model ({len(cfin)} seeds mean)", str(nsrv), ours(cfin)))
    if cens:
        comp.append(("ProtoSig v2, ensemble", str(nsrv), ours([("e", cens)])))
    comp.append((f"ProtoSig v2, single model ({len(finals)} seeds mean)", f"{len(classes)} (with background)", ours(finals)))
    if ens:
        comp.append(("ProtoSig v2, ensemble", f"{len(classes)} (with background)", ours([("e", ens)])))
    with open(os.path.join(out, "comparison.csv"), "w", newline="") as f:
        w_ = csv.writer(f); w_.writerow(["method", "classes"] + [f"{w}_{k}" for w in TEST_WEEKS for k in ("acc", "macro_f1")] + ["mean_acc", "mean_macro_f1"])
        for name, ncl, vals in comp:
            ma, mf = np.mean([v[0] for v in vals]), np.mean([v[1] for v in vals])
            L.append(f"| {name} | {ncl} | " + " | ".join(f"{v[0]:.2f} / {v[1]:.2f}" for v in vals) + f" | {ma:.2f} | {mf:.2f} |")
            w_.writerow([name, ncl] + [round(x, 2) for v in vals for x in v] + [round(ma, 2), round(mf, 2)])
    L.append("")
    J["comparison"] = [dict(method=n, classes=c, weeks=dict(zip(TEST_WEEKS, v))) for n, c, v in comp]

    # ---- ablation ----
    if abl:
        rows = [("full model (seed 1)", finals[0][0], finals[0][1])] + abl
        L += ["## 4. Ablation (one seed each; every test flow)", "",
              "| Variant | Run | Params | Val acc | W-45 acc | W-46 acc | W-47 acc | Mean acc | Mean macro-F1 | Mean +provider | "
              "Mean +prior | Drop W45->W46 | Real-flow sig. (val) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        with open(os.path.join(out, "ablation.csv"), "w", newline="") as f:
            w_ = csv.writer(f)
            w_.writerow(["variant", "run", "params", "val_acc"] + [f"{w}_acc" for w in TEST_WEEKS] + [f"{w}_macro_f1" for w in TEST_WEEKS]
                        + ["mean_acc", "mean_macro_f1", "mean_provider_mode", "mean_prior", "drop_w45_w46", "val_projected", "description"])
            for name, r, x in rows:
                t = x["test"]
                acc = [t[w]["raw"]["accuracy"] for w in TEST_WEEKS]; f1 = [t[w]["raw"]["macro_f1"] for w in TEST_WEEKS]
                pm = np.mean([t[w]["provider"]["accuracy"] for w in TEST_WEEKS]) if all("provider" in t[w] for w in TEST_WEEKS) else np.nan
                pr = np.mean([t[w]["prior"]["accuracy"] for w in TEST_WEEKS])
                par = x.get("params"); va = x.get("val", {}).get("accuracy"); vp = x.get("val_projected", {}).get("accuracy")
                fmt = lambda v: "-" if v is None else f"{100 * v:.2f}"
                L.append(f"| {name} | {r} | {'-' if par is None else format(par, ',')} | {fmt(va)} | " + " | ".join(f"{100 * v:.2f}" for v in acc)
                         + f" | {100 * np.mean(acc):.2f} | {100 * np.mean(f1):.2f} | {'-' if np.isnan(pm) else format(100 * pm, '.2f')} | "
                         f"{100 * pr:.2f} | {100 * (acc[1] - acc[0]):+.2f} | {fmt(vp)} |")
                w_.writerow([name, r, par, va] + acc + f1 + [np.mean(acc), np.mean(f1), pm, pr, acc[1] - acc[0],
                            vp, x.get("variant", "")])
        L.append("")
        J["ablation"] = {name: dict(run=r, variant=x.get("variant", ""), test=x["test"], val=x.get("val")) for name, r, x in abl}

    # ---- latency ----
    lat_src = next((x for _, x in finals if x.get("compute_latency")), None)
    if lat_src:
        L += ["## 5. Inference cost (final model)", "", f"Parameters: {lat_src['params']:,}.", ""] + compute_table(lat_src["compute_latency"])
        L += ["", f"Feature preparation from packet arrays: {lat_src['latency']['prep_us_per_flow']:.2f} us per flow (CPU).", "",
              "End-to-end Keras call (includes Python/TensorFlow dispatch and host<->GPU copies):", "",
              "| Device | Batch | Median per call (ms) | Per flow (us) | Flows/s |", "|---|---|---|---|---|"]
        for k, v in lat_src["latency"].items():
            if isinstance(v, dict):
                L.append(f"| {k.split('_')[0]} | {v['batch']} | {v['median_ms']:.3f} | {v['us_per_flow']:.2f} | {v['flows_per_s']:,} |")
        L.append("")
        with open(os.path.join(out, "latency.csv"), "w", newline="") as f:
            w_ = csv.writer(f); w_.writerow(["kind", "device", "xla", "batch", "ms_per_call", "us_per_flow", "flows_per_s"])
            for k, v in lat_src["compute_latency"].items():
                w_.writerow(["compute_only", v["device"], v["xla"], v["batch"], v["ms_per_call"], v["us_per_flow"], v["flows_per_s"]])
            for k, v in lat_src["latency"].items():
                if isinstance(v, dict):
                    w_.writerow(["end_to_end", k.split("_")[0], False, v["batch"], v["median_ms"], v["us_per_flow"], v["flows_per_s"]])
        J["latency"] = dict(compute=lat_src["compute_latency"], end_to_end=lat_src["latency"])

    # ---- per class ----
    pcm = "raw"
    rows = []
    for ci, c in enumerate(classes):
        row = dict(cls=c, train=meta["train_counts"].get(c, 0), K=ref["signatures_per_class"].get(c))
        for w in TEST_WEEKS:
            pcs = [x["test"][w][pcm]["per_class"] for _, x in finals if "per_class" in x["test"][w][pcm]]
            if pcs:
                row[f"recall_{w}"] = float(np.mean([p["recall"][ci] for p in pcs]))
                row[f"precision_{w}"] = float(np.mean([p["precision"][ci] for p in pcs]))
                row[f"f1_{w}"] = float(np.mean([p["f1"][ci] for p in pcs]))
                row[f"support_{w}"] = int(pcs[0]["support"][ci])
        rows.append(row)
    if rows and f"f1_{TEST_WEEKS[0]}" in rows[0]:
        with open(os.path.join(out, "per_class.csv"), "w", newline="") as f:
            w_ = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w_.writeheader(); w_.writerows(rows)
        srt = sorted(rows, key=lambda r: -r["train"])
        L += ["## 6. Per-class results (raw mode, mean over seeds; all classes in per_class.csv)", "",
              "| Class | Train flows | K | " + " | ".join(f"F1 {w[-2:]}" for w in TEST_WEEKS) + " | " + " | ".join(f"Recall {w[-2:]}" for w in TEST_WEEKS) + " |",
              "|---|---|---|" + "---|" * (2 * len(TEST_WEEKS))]
        for r in srt[:25]:
            L.append(f"| {r['cls']} | {r['train']:,} | {r['K']} | " + " | ".join(f"{100 * r['f1_' + w]:.1f}" for w in TEST_WEEKS)
                     + " | " + " | ".join(f"{100 * r['recall_' + w]:.1f}" for w in TEST_WEEKS) + " |")
        chg = sorted(rows, key=lambda r: r[f"recall_{TEST_WEEKS[1]}"] - r[f"recall_{TEST_WEEKS[0]}"])
        L += ["", f"Largest recall changes {TEST_WEEKS[0]} -> {TEST_WEEKS[1]}:", "", "| Class | Recall W-45 | Recall W-46 | Change |", "|---|---|---|---|"]
        for r in chg[:10] + chg[-5:]:
            L.append(f"| {r['cls']} | {100 * r['recall_' + TEST_WEEKS[0]]:.1f} | {100 * r['recall_' + TEST_WEEKS[1]]:.1f} | "
                     f"{100 * (r['recall_' + TEST_WEEKS[1]] - r['recall_' + TEST_WEEKS[0]]):+.1f} |")
        L.append("")
        J["per_class"] = rows
    conf = finals[0][1]["test"][TEST_WEEKS[1]]["raw"].get("per_class", {}).get("top_confusions", [])
    if conf:
        L += [f"## 7. Most frequent confusions ({finals[0][0]}, {TEST_WEEKS[1]}, raw)", "",
              "| True | Predicted | Flows | Share of true class |", "|---|---|---|---|"]
        for c in conf[:20]:
            L.append(f"| {c['true']} | {c['pred']} | {c['flows']:,} | {100 * c['share_of_true']:.1f}% |")
        L.append("")
        with open(os.path.join(out, "confusions.csv"), "w", newline="") as f:
            w_ = csv.writer(f); w_.writerow(["week", "true", "pred", "flows", "share_of_true"])
            for w in TEST_WEEKS:
                for c in finals[0][1]["test"][w]["raw"].get("per_class", {}).get("top_confusions", []):
                    w_.writerow([w, c["true"], c["pred"], c["flows"], c["share_of_true"]])

    # ---- training curves ----
    with open(os.path.join(out, "training_history.csv"), "w", newline="") as f:
        w_ = csv.writer(f); w_.writerow(["run", "epoch", "loss", "train_acc", "val_acc", "lr", "minutes"])
        for r, x in finals:
            for h in x.get("history", []):
                w_.writerow([r, h["epoch"], h["loss"], h["train_acc"], h["val_acc"], h["lr"], h["minutes"]])
    L += ["## 8. Training", "", "| Run | Best epoch | Epochs run | Training time (min) | Best val acc |", "|---|---|---|---|---|"]
    for r, x in finals:
        h = x.get("history", [])
        L.append(f"| {r} | {x.get('best_epoch')} | {len(h)} | {h[-1]['minutes']:.0f} | {100 * max(e['val_acc'] for e in h):.2f} |"
                 if h else f"| {r} | {x.get('best_epoch')} | - | - | - |")
    L.append("")

    # ---- signatures ----
    sp = os.path.join(finals[0][0], "signatures.md")
    if os.path.exists(sp):
        import shutil
        shutil.copy(sp, os.path.join(out, "signatures.md"))
        shutil.copy(os.path.join(finals[0][0], "signatures.json"), os.path.join(out, "signatures.json"))
        L += [f"## 9. Signatures", "", f"Full table: signatures.md (from {finals[0][0]}); K per class in data_classes.csv.", ""]

    # ---- charts ----
    charts = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        x = np.arange(len(TEST_WEEKS)); wdt = 0.8 / len(modes)
        for i, m in enumerate(modes):
            mu = [100 * main[(w, m, "accuracy")][0] for w in TEST_WEEKS]; sd = [100 * main[(w, m, "accuracy")][1] for w in TEST_WEEKS]
            ax.bar(x + i * wdt, mu, wdt, yerr=sd, label=m, capsize=2)
        ax.set_xticks(x + wdt * (len(modes) - 1) / 2); ax.set_xticklabels(TEST_WEEKS); ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(50, 100); ax.legend(fontsize=7, ncol=3); fig.tight_layout(); fig.savefig(os.path.join(out, "fig_accuracy_by_week.png"), dpi=200)
        plt.close(fig); charts.append("fig_accuracy_by_week.png")
        fig, ax = plt.subplots(figsize=(7, 4))
        for r, xx in finals:
            h = xx.get("history", [])
            if h:
                ax.plot([e["epoch"] for e in h], [100 * e["val_acc"] for e in h], label=f"{r} val")
                ax.plot([e["epoch"] for e in h], [100 * e["train_acc"] for e in h], "--", label=f"{r} train")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy (%)"); ax.legend(fontsize=7); fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_training_curves.png"), dpi=200); plt.close(fig); charts.append("fig_training_curves.png")
        if abl:
            names = ["full"] + [n for n, _, _ in abl]
            xs = [finals[0][1]] + [xx for _, _, xx in abl]
            fig, ax = plt.subplots(figsize=(8, 4))
            for i, w in enumerate(TEST_WEEKS):
                ax.bar(np.arange(len(names)) + i * 0.27, [100 * xx["test"][w]["raw"]["accuracy"] for xx in xs], 0.27, label=w)
            ax.set_xticks(np.arange(len(names)) + 0.27); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
            ax.set_ylabel("Accuracy (%)"); ax.set_ylim(60, 95); ax.legend(fontsize=7); fig.tight_layout()
            fig.savefig(os.path.join(out, "fig_ablation.png"), dpi=200); plt.close(fig); charts.append("fig_ablation.png")
        if lat_src:
            fig, ax = plt.subplots(figsize=(6, 4))
            groups = defaultdict(list)
            for k, v in lat_src["compute_latency"].items():
                groups[(v["device"], v["xla"])].append((v["batch"], v["us_per_flow"]))
            for (dv, xl), pts in groups.items():
                pts.sort(); ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=f"{dv}{' + XLA' if xl else ''}")
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Batch size (flows)"); ax.set_ylabel("Time per flow (us)")
            ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(out, "fig_latency.png"), dpi=200); plt.close(fig); charts.append("fig_latency.png")
        if rows and f"recall_{TEST_WEEKS[1]}" in rows[0]:
            fig, ax = plt.subplots(figsize=(6, 6))
            r0 = [100 * r[f"recall_{TEST_WEEKS[0]}"] for r in rows]; r1 = [100 * r[f"recall_{TEST_WEEKS[1]}"] for r in rows]
            sz = [max(5, 400 * r["train"] / max(1, max(rr["train"] for rr in rows))) for r in rows]
            ax.scatter(r0, r1, s=sz, alpha=0.6); ax.plot([0, 100], [0, 100], "k--", lw=0.8)
            for r, u, v in zip(rows, r0, r1):
                if abs(v - u) > 8:
                    ax.annotate(r["cls"], (u, v), fontsize=6)
            ax.set_xlabel(f"Recall {TEST_WEEKS[0]} (%)"); ax.set_ylabel(f"Recall {TEST_WEEKS[1]} (%)"); fig.tight_layout()
            fig.savefig(os.path.join(out, "fig_per_class_drift.png"), dpi=200); plt.close(fig); charts.append("fig_per_class_drift.png")
    except Exception as e:
        log(f"charts skipped ({str(e).splitlines()[0][:100]}); the csv files contain all data for them")
    if charts:
        L += ["## 10. Figures", ""] + [f"- {c}" for c in charts] + [""]
    J["charts"] = charts
    json.dump(J, open(os.path.join(out, "paper_results.json"), "w"), indent=1, default=float)
    open(os.path.join(out, "paper_results.md"), "w").write("\n".join(L) + "\n")
    import shutil
    zp = shutil.make_archive(out.rstrip("/"), "zip", out)
    log(f"written {out}/paper_results.md (+ json, csv, {len(charts)} figures) and {zp}")


def summary(a):
    runs = a.runs or sorted(os.path.dirname(p) for p in glob.glob("*/results.json"))
    rows = []
    for r in runs:
        p = os.path.join(r, "results.json")
        if not os.path.exists(p):
            continue
        res = json.load(open(p))
        if len(res.get("test", {})) < len(TEST_WEEKS):
            continue
        rows.append((r, res))
    if not rows:
        raise SystemExit("no finished runs found")
    L = ["# ProtoSig v2 - all runs", "", "Accuracy / macro-F1 in %. Choose settings on W-45 only; W-46/47 are reported for the chosen one.", "",
         "| Run | Variant | Params | Val | " + " | ".join(f"{w} raw" for w in TEST_WEEKS) + " | Mean raw | Mean +provider | Mean +prior | "
         "Mean stable view | Mean provider | Drop W45->W46 | us/flow (batch 1024) | ms (batch 1) |",
         "|---|---|---|---|" + "---|" * len(TEST_WEEKS) + "---|---|---|---|---|---|---|---|"]
    for r, res in rows:
        t = res["test"]
        mean = lambda m, k="accuracy": np.mean([t[w][m][k] for w in TEST_WEEKS]) if all(m in t[w] for w in TEST_WEEKS) else np.nan
        lat = res.get("compute_latency") or res.get("latency", {})
        g1024 = lat.get("GPU_xla_b1024", lat.get("GPU_b1024", lat.get("CPU_b1024", {})))
        g1 = lat.get("GPU_xla_b1", lat.get("GPU_b1", lat.get("CPU_b1", {})))
        val_acc = f"{100 * res['val']['accuracy']:.2f}" if "val" in res else "-"
        head = (f"| {r} | {res.get('variant', 'ensemble of ' + ', '.join(res.get('runs', [])))} | "
                f"{format(res['params'], ',') if 'params' in res else '-'} | {val_acc} | ")
        L.append(head
                 + " | ".join(f"{100 * t[w]['raw']['accuracy']:.2f} / {100 * t[w]['raw']['macro_f1']:.2f}" for w in TEST_WEEKS)
                 + f" | {100 * mean('raw'):.2f} | " + ("-" if np.isnan(mean("provider")) else f"{100 * mean('provider'):.2f}")
                 + f" | {100 * mean('prior'):.2f} | "
                 + ("-" if np.isnan(mean("stable_view")) else f"{100 * mean('stable_view'):.2f}")
                 + f" | {100 * mean('raw', 'provider_accuracy'):.2f} | "
                 f"{100 * (t[TEST_WEEKS[1]]['raw']['accuracy'] - t[TEST_WEEKS[0]]['raw']['accuracy']):+.2f} | "
                 f"{g1024.get('us_per_flow', float('nan')):.2f} | {g1.get('ms_per_call', g1.get('median_ms', float('nan'))):.4f} |")
    open("summary_v2.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    log("written summary_v2.md")


# ==============================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["prepare", "train", "summary", "ensemble", "latency", "paper", "adapt", "closed"], required=True)
    ap.add_argument("--adapt-alpha", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0], help="adapt: grid, chosen on W-45")
    ap.add_argument("--adapt-tau", type=float, nargs="+", default=[0.5, 0.7, 0.9], help="adapt: confidence grid, chosen on W-45")
    ap.add_argument("--adapt-iters", type=int, default=2)
    ap.add_argument("--adapt-nmin", type=int, default=20)
    ap.add_argument("--adapt-flows", type=int, default=4000000, help="adapt: unlabeled flows sampled per week")
    ap.add_argument("--baseline", default=None, help="adapt: results folder without adaptation, for the report (e.g. fin_ens)")
    ap.add_argument("--final", nargs="+", default=None, help="paper: the final runs (seeds)")
    ap.add_argument("--ensemble-dir", default=None, help="paper: the ensemble folder")
    ap.add_argument("--ablation", nargs="+", default=None, help="paper: ablation runs as name=folder")
    ap.add_argument("--closed-final", nargs="+", default=None, help="paper: closed-world results of the final seeds")
    ap.add_argument("--closed-ensemble", default=None, help="paper: closed-world results of the ensemble")
    ap.add_argument("--runs", nargs="+", default=None, help="summary: result folders (default: every */results.json)")
    ap.add_argument("--cache", default="cache_v2")
    ap.add_argument("--out", default="v2_results")
    # prepare
    ap.add_argument("--data-root", default=os.environ.get("CESNET_QUIC22_ROOT", "dataset"))
    ap.add_argument("--workers", type=int, default=min(28, max(2, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--chunk", type=int, default=1000000)
    ap.add_argument("--max-rows-per-file", type=int, default=0, help="test mode: first N rows of each file")
    ap.add_argument("--min-class-flows", type=int, default=5)
    ap.add_argument("--weeks", nargs="+", default=None,
                    help="prepare: rebuild only these weeks of an existing cache, e.g. --weeks W-2022-46")
    # the five changes (defaults = all on)
    ap.add_argument("--view-dropout", type=float, default=0.3, help="share of training flows without the volatile view (0 = off)")
    ap.add_argument("--aux", choices=["raw", "none"], default="raw", help="raw = 8 flow fields + 32 PHIST bins")
    ap.add_argument("--aug", choices=["shift", "off"], default="shift")
    ap.add_argument("--shift-bytes", type=float, default=150.0)
    ap.add_argument("--shift-first", type=int, default=3)
    ap.add_argument("--shift-last", type=int, default=8)
    ap.add_argument("--k-mode", choices=["adaptive", "fixed"], default="adaptive")
    ap.add_argument("--k", type=int, default=8, help="signatures per class with --k-mode fixed")
    ap.add_argument("--k-scale", type=float, default=2.0)
    ap.add_argument("--k-min", type=int, default=1)
    ap.add_argument("--k-max", type=int, default=32)
    # model / training
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--encoder", choices=["shared", "two-branch"], default="shared",
                    help="two-branch: separate convolution stacks for the stable and the volatile view")
    ap.add_argument("--size-tokens", choices=["off", "on"], default="off",
                    help="on: learned embeddings of exact client packet sizes and coarse server sizes")
    ap.add_argument("--tok-dim", type=int, default=16)
    ap.add_argument("--tok-top", type=int, default=256, help="exact client sizes with their own token")
    ap.add_argument("--server-tokens", choices=["coarse", "full-exact"], default="coarse",
                    help="full-exact: full-size server packets (>= 1200 B) get exact tokens, the rest stays in 50 B bins")
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--scale", type=float, default=16.0)
    ap.add_argument("--cap", type=int, default=10000, help="max training flows per class per epoch (0 = all)")
    ap.add_argument("--balance-power", type=float, default=-1.0,
                    help="soft balance instead of --cap: class c gets a share n_c^q of --epoch-flows "
                         "(q = 0 uniform, 0.5 square-root, 1 natural mix); -1 = use --cap")
    ap.add_argument("--epoch-flows", type=int, default=2000000, help="flows per epoch with --balance-power")
    ap.add_argument("--provider-weight", type=float, default=0.0,
                    help="weight of an auxiliary provider-classification head (0 = off, e.g. 0.3)")
    ap.add_argument("--epoch-size", type=int, default=0)
    ap.add_argument("--slice", type=int, default=2000000)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--val-size", type=int, default=300000)
    ap.add_argument("--test-stride", type=int, default=1, help="use every N-th test part (1 = every flow)")
    ap.add_argument("--em-rows", type=int, default=2000000)
    ap.add_argument("--gpu-mem", type=int, default=0, help="GPU memory limit in MB (0 = grow as needed)")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--zero-first", type=int, default=0,
                    help="zero packets 1..k (size, direction, gap) in training and test: the 'no handshake' setting (8)")
    a = ap.parse_args()
    set_zero_first(a.zero_first)
    if a.stage == "prepare":
        prepare(a)
    elif a.stage == "summary":
        summary(a)
    elif a.stage == "ensemble":
        ensemble(a)
    elif a.stage == "paper":
        paper(a)
    elif a.stage == "adapt":
        adapt_stage(a)
    elif a.stage == "closed":
        closed_stage(a)
    elif a.stage == "latency":
        if not a.runs:
            raise SystemExit("--runs: the trained run folders to time")
        latency_stage(a)
    else:
        if not os.path.exists(os.path.join(a.cache, "meta.json")):
            raise SystemExit(f"{a.cache}/meta.json not found - run --stage prepare first")
        train(a)


if __name__ == "__main__":
    main()
