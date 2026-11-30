#!/usr/bin/env python3
"""
Cross-attention transformer baseline inside the ProtoSig pipeline (same cache, same W-44 split, same test flows)
===================================================================================================
The bidirectional cross-attention transformer of our earlier work, trained and tested exactly like
ProtoSig so that the two can be compared directly:
  * same cache (cache_v2), same 80:20 split of W-44 (seed 2022), same 300,000 validation flows
  * same soft class balance per epoch (q = 0.5, 4 M flows), same early stopping / LR halving
  * every flow of W-45, W-46, W-47 is scored; 105-class results AND closed-world 102-class results
    (background flows removed, background classes not predictable) are written in one pass
  * inputs: 30 packets (log gap, direction, size/1500) + the same 40 flow values (8 fields + 32 PHIST bins),
    standardised with training statistics.  The 40 values are split into 5 groups -> 5 tokens.

Plain transformer (default): no augmentation, no views, softmax classifier with cross-entropy (--loss focal = original loss).

Drift-aware recipe (--recipe on), the same ingredients as ProtoSig, on the transformer encoder:
  * two views: per packet [gap, direction, client size | server size * m, m]; flow-level byte counters and the
    server-size histogram gated by m; m = 0 for --view-dropout (0.3) of training flows, m = 1 at test
  * shift augmentation: non-full server sizes in packets 3-8 shifted by U(-150, +150) bytes during training
  * size tokens: exact client tokens (top 256 sizes, 25 B buckets for the rest), coarse 50 B server tokens
  * --head signatures: cosine signatures with adaptive K per class and margin loss (ProtoSig head);
    --head softmax keeps the plain classifier

  python transformer_baseline.py --out tr_s1                                   # plain transformer, seed 1
  python transformer_baseline.py --out tr_nohs --zero-first 8                  # plain transformer, packets 1-8 zeroed
  python transformer_baseline.py --out tr_rec --recipe on                      # transformer + drift-aware recipe, softmax head
  python transformer_baseline.py --out tr_rec_sig --recipe on --head signatures
  python transformer_baseline.py --out tr_s1 --eval-only                       # re-score with saved weights
Results: <out>/results.json (protosig format, so `protosig.py --stage summary` lists it) and <out>/report.md
"""
import argparse, json, os, sys, time
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protosig as P

GROUPS = [(0, 8), (8, 16), (16, 24), (24, 32), (32, 40)]   # flow fields | PHIST src sizes | dst sizes | src IPT | dst IPT


def build(C, a, size_lut=None, Kc=None):
    tf, keras, layers = P.import_tf(a.gpu_mem)
    T, F, d, h, ff = P.T, len(P.AUX_NAMES), a.d, a.heads, a.ff
    kd, dr = d // h, 0.1
    rec = a.recipe == "on"
    reg = lambda cls: keras.utils.register_keras_serializable(package="bica2")(cls)

    @reg
    class GroupTokens(layers.Layer):
        def __init__(self, groups, dim, **kw):
            super().__init__(**kw); self.groups, self.dim = [tuple(g) for g in groups], dim
            self.denses = [layers.Dense(dim, activation="gelu") for _ in self.groups]
            self.norm = layers.LayerNormalization(epsilon=1e-6)
            self.emb = layers.Embedding(len(self.groups), dim)
        def call(self, g):
            toks = tf.stack([f(g[:, s:e]) for f, (s, e) in zip(self.denses, self.groups)], axis=1)
            return self.norm(toks) + tf.cast(self.emb(tf.range(len(self.groups))), toks.dtype)

    @reg
    class PosEmb(layers.Layer):
        def __init__(self, length, dim, **kw):
            super().__init__(**kw); self.length = length; self.emb = layers.Embedding(length, dim)
        def call(self, x):
            return x + tf.cast(self.emb(tf.range(self.length)), x.dtype)

    @reg
    class PadMask(layers.Layer):
        def call(self, s):
            return tf.not_equal(s[..., 1], 0.0)

    @reg
    class KeyMask(layers.Layer):
        def __init__(self, tq=1, **kw):
            super().__init__(**kw); self.tq = tq
        def call(self, m):
            return tf.tile(m[:, None, :], [1, self.tq, 1])

    @reg
    class MaskedMean(layers.Layer):
        def __init__(self, **kw):
            super().__init__(dtype="float32", **kw)
        def call(self, inputs):
            x, m = inputs
            x = tf.cast(x, tf.float32); m = tf.cast(m, tf.float32)[..., None]
            return tf.reduce_sum(x * m, 1) / (tf.reduce_sum(m, 1) + 1e-6)

    @reg
    class TwoViews(layers.Layer):          # gap, dir, client size, server size * m, m
        def call(self, inputs):
            s, m = inputs
            dd, size = s[..., 1:2], s[..., 2:3]
            mm = tf.ones_like(dd) * m[:, None, :]
            cl = tf.cast(dd > 0, s.dtype) * size
            sv = tf.cast(dd < 0, s.dtype) * size * mm
            return tf.concat([s[..., 0:1], dd, cl, sv, mm], -1)

    @reg
    class SizeTokens(layers.Layer):        # exact client tokens, coarse server tokens (hidden when m = 0)
        def __init__(self, lut, **kw):
            super().__init__(**kw); self.lut = np.asarray(lut, np.int32)
        def call(self, inputs):
            s, m = inputs
            dd = s[..., 1]
            b = tf.cast(tf.clip_by_value(tf.round(tf.cast(s[..., 2], tf.float32) * 1500.0), 0, 1500), tf.int32)
            on = tf.cast(m, tf.float32) > 0.5
            tc = tf.where(dd > 0, tf.gather(tf.constant(self.lut), b), tf.where(dd < 0, tf.ones_like(b), tf.zeros_like(b)))
            ts = tf.where(dd < 0, tf.where(on, 3 + b // P.SRV_BUCKET, 2 * tf.ones_like(b)), tf.zeros_like(b))
            return tc, ts

    @reg
    class AuxGate(layers.Layer):           # byte counters and server-size histogram gated by m
        def __init__(self, **kw):
            super().__init__(dtype="float32", **kw)
            v = np.zeros(F, np.float32); v[P.VOLATILE_AUX] = 1.0; self.vol = v
        def call(self, inputs):
            g, m = inputs
            g = tf.cast(g, tf.float32); m = tf.cast(m, tf.float32)
            return tf.concat([g * ((1.0 - self.vol) + self.vol * m), m], -1)

    @reg
    class UnitNorm(layers.Layer):
        def __init__(self, **kw):
            super().__init__(dtype="float32", **kw)
        def call(self, z):
            return tf.math.l2_normalize(tf.cast(z, tf.float32), axis=1)

    @reg
    class SigHead(layers.Layer):           # smooth max of cosine similarity to K_c signatures per class
        def __init__(self, C, Kmax, valid, gamma=10.0, **kw):
            super().__init__(dtype="float32", **kw)
            self.C, self.Kmax, self.gamma = C, Kmax, gamma; self.valid = np.asarray(valid, np.float32)
        def build(self, shp):
            self.Pw = self.add_weight(name="signatures", shape=(self.C * self.Kmax, int(shp[-1])),
                                      initializer="glorot_normal", trainable=True)
        def call(self, z):
            Pn = tf.math.l2_normalize(self.Pw, axis=1)
            cos = tf.reshape(tf.matmul(z, Pn, transpose_b=True), (-1, self.C, self.Kmax))
            cos = cos + (tf.constant(self.valid)[None] - 1.0) * 1e4
            return tf.reduce_logsumexp(self.gamma * cos, axis=2) / self.gamma

    seq_in = keras.Input((T, 3), name="seq")
    g_in = keras.Input((F,), name="aux")
    m_in = keras.Input((1,), name="view")
    mask = PadMask(name="pad_mask")(seq_in)
    m_tt, m_1t = KeyMask(tq=T, name="mask_tt")(mask), KeyMask(tq=1, name="mask_1t")(mask)

    if rec:
        x_in = TwoViews(name="two_views")([seq_in, m_in])
        if size_lut is not None:
            tc, ts = SizeTokens(size_lut, name="size_tokens")([seq_in, m_in])
            ec = layers.Embedding(int(np.max(size_lut)) + 1, a.tok_dim, name="client_size_embedding")(tc)
            es = layers.Embedding(3 + 1500 // P.SRV_BUCKET + 1, a.tok_dim, name="server_size_embedding")(ts)
            x_in = layers.Concatenate()([x_in, ec, es])
        g = AuxGate(name="aux_two_views")([g_in, m_in])
    else:
        x_in, g = seq_in, g_in

    x = layers.Dense(d, activation="gelu", name="seq_proj")(x_in)
    x = PosEmb(T, d, name="pos")(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    a_ = layers.MultiHeadAttention(h, kd, dropout=dr, name="seq_self_attn")(x, x, attention_mask=m_tt)
    x = layers.LayerNormalization(epsilon=1e-6)(layers.Add()([x, a_]))
    f_ = layers.Dense(d)(layers.Dense(ff, activation="gelu")(x))
    Hs = layers.LayerNormalization(epsilon=1e-6, name="Hs")(layers.Add()([x, f_]))

    e_g = layers.LayerNormalization(epsilon=1e-6)(layers.Dense(d, activation="gelu", name="glob_proj")(g))
    e_g1 = layers.Reshape((1, d))(e_g)
    tok_groups = GROUPS + ([(40, 41)] if rec else [])          # the view flag m becomes a sixth token
    tokens = GroupTokens(tok_groups, d, name="group_tokens")(g)

    A_g = layers.MultiHeadAttention(h, kd, dropout=dr, name="g2s_attn")(query=e_g1, key=Hs, value=Hs, attention_mask=m_1t)
    A_g = layers.Flatten()(layers.LayerNormalization(epsilon=1e-6)(layers.Add()([e_g1, A_g])))
    A_s = layers.MultiHeadAttention(h, kd, dropout=dr, name="s2g_attn")(query=Hs, key=tokens, value=tokens)
    A_s = layers.LayerNormalization(epsilon=1e-6)(layers.Add()([Hs, A_s]))
    pool_s = MaskedMean(name="pool")([A_s, mask])
    Z = layers.Concatenate(name="Z")([layers.Activation("linear", dtype="float32")(A_g), pool_s])
    z = layers.Dropout(0.3)(layers.Dense(512, activation="gelu", kernel_regularizer=keras.regularizers.l2(1e-4))(Z))
    z = layers.Dropout(0.2)(layers.Dense(256, activation="gelu")(z))

    if a.head == "signatures":
        Kmax = int(Kc.max()); valid = np.zeros((C, Kmax), np.float32)
        for c in range(C):
            valid[c, :Kc[c]] = 1.0
        zz = UnitNorm(name="embedding")(layers.Dense(128, dtype="float32")(z))
        out = SigHead(C, Kmax, valid, name="signatures")(zz)
        s, mg = a.scale, a.margin

        def loss(y, sim):
            y = tf.cast(tf.reshape(y, [-1]), tf.int32)
            oh = tf.one_hot(y, C, dtype=tf.float32)
            return tf.reduce_mean(keras.losses.categorical_crossentropy(oh, s * (sim - mg * oh), from_logits=True))
        out_scale = s
    else:
        z = layers.Dropout(0.1)(layers.Dense(128, activation="gelu")(z))
        out = layers.Dense(C, dtype="float32", name="logits")(z)
        out_scale = 1.0
        if a.loss == "focal":
            gamma = a.focal_gamma

            def loss(y, lg):
                y = tf.cast(tf.reshape(y, [-1]), tf.int32)
                lp = tf.nn.log_softmax(lg)
                lpy = tf.gather(lp, y, batch_dims=1)
                return tf.reduce_mean(-tf.pow(1.0 - tf.exp(lpy), gamma) * lpy)
        else:
            loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    model = keras.Model([seq_in, g_in, m_in], out, name="bica2")
    opt = keras.optimizers.Adam(a.lr, global_clipnorm=a.clipnorm) if a.clipnorm > 0 else keras.optimizers.Adam(a.lr)
    model.compile(optimizer=opt, loss=loss,
                  metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")])
    return model, out_scale


def run(a):
    P.set_zero_first(a.zero_first)
    rec = a.recipe == "on"
    meta = json.load(open(os.path.join(a.cache, "meta.json")))
    classes = meta["classes"]; C = len(classes); cid = {c: i for i, c in enumerate(classes)}
    prov_names = sorted(set(P.provider(c) for c in classes))
    prov = np.array([prov_names.index(P.provider(c)) for c in classes])
    bg = P.background_mask(classes)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    tf, keras, layers = P.import_tf(a.gpu_mem)
    tf.random.set_seed(a.seed)
    keras.mixed_precision.set_global_policy("mixed_float16")

    P.log("loading W-44 ...")
    split_rng = np.random.default_rng(2022)
    D = defaultdict(list)
    for fn, _ in meta["parts"][P.TRAIN_WEEK]:
        d = P.load_part(fn, cid)
        tr = split_rng.random(len(d["y"])) < 0.8
        for k, v in d.items():
            D[k].append(v)
        D["is_train"].append(tr)
    D = {k: np.concatenate(v) for k, v in D.items()}
    tr_idx = np.where(D["is_train"])[0]; va_pool = np.where(~D["is_train"])[0]
    va = va_pool if len(va_pool) <= a.val_size else np.sort(rng.choice(va_pool, a.val_size, replace=False))
    by_class = [tr_idx[D["y"][tr_idx] == c] for c in range(C)]
    nat = np.array([len(p) for p in by_class], np.float64)
    P.log(f"W-44: {len(D['y']):,} flows | training {len(tr_idx):,} | validation {len(va):,} | {C} classes")

    mpath = os.path.join(a.out, "bica2_meta.npz")
    if a.eval_only and os.path.exists(mpath):
        z = np.load(mpath); mu, sd = z["mu"], z["sd"]
        size_lut = z["size_lut"] if len(z["size_lut"]) else None
        Kc = z["Kc"] if len(z["Kc"]) else None
    else:
        aux_s = D["aux"][rng.choice(tr_idx, min(len(tr_idx), 500000), replace=False)].astype(np.float32)
        mu, sd = aux_s.mean(0), np.maximum(aux_s.std(0), 1e-3)
        size_lut = (P.size_token_lut(D["sizes"][tr_idx[:2000000]], D["dirs"][tr_idx[:2000000]], top=a.tok_top)
                    if rec and a.size_tokens == "on" else None)
        Kc = None
        if a.head == "signatures":
            n80 = P.pattern_n80({k: D[k][tr_idx] for k in ("dirs", "sizes", "y")}, C, rng=rng)
            Kc = np.clip(np.round(2.0 * np.log2(1 + n80)), 1, 32).astype(int)
        np.savez(mpath, mu=mu, sd=sd, size_lut=size_lut if size_lut is not None else np.zeros(0, np.int32),
                 Kc=Kc if Kc is not None else np.zeros(0, int))
    std = lambda x: ((x - mu) / sd).astype(np.float32)

    model, out_scale = build(C, a, size_lut, Kc)
    variant = (f"Cross-attention transformer (bidirectional cross-attention, d={a.d}, {a.heads} heads, 5 flow-feature tokens); "
               + (f"drift-aware recipe (two views, view dropout {a.view_dropout:g}, shift +-{a.shift_bytes:g} B on packets 3-8"
                  + (", size tokens" if size_lut is not None else "") + "); " if rec else "")
               + (f"signature head (K {int(Kc.min())}-{int(Kc.max())}, margin {a.margin:g})" if a.head == "signatures"
                  else f"softmax head, loss={a.loss}")
               + f"; soft balance q={a.balance_power:g} ({a.epoch_flows:,} flows/epoch)"
               + ("" if rec else "; no augmentation")
               + (f"; packets 1-{a.zero_first} zeroed (no handshake)" if a.zero_first else ""))
    P.log(f"{variant}; parameters {model.count_params():,}")
    seq_va, aux_va = P.to_inputs(D, va); aux_va = std(aux_va); y_va = D["y"][va]
    one_va = np.ones((len(va), 1), np.float32)
    wpath = os.path.join(a.out, "bica2.weights.h5")
    per_epoch = P.epoch_counts(nat, a)
    history, best_ep = [], None
    if a.eval_only:
        model.load_weights(wpath); P.log(f"loaded {wpath}")
    else:
        best, wait, t0, nan_resets = -1.0, 0, time.time(), 0
        for ep in range(1, a.epochs + 1):
            idx = np.concatenate([p if len(p) <= m_c else rng.choice(p, int(m_c), replace=False)
                                  for p, m_c in zip(by_class, per_epoch) if len(p) and m_c > 0])
            rng.shuffle(idx)
            ls, ac, ns = [], [], []
            for s0 in range(0, len(idx), a.slice):
                part = idx[s0:s0 + a.slice]
                seq, aux = P.to_inputs(D, part)
                if rec:
                    seq = P.augment_shift(seq, rng, a.shift_bytes, 3, 8)
                    m = (rng.random((len(part), 1)) >= a.view_dropout).astype(np.float32)
                else:
                    m = np.ones((len(part), 1), np.float32)
                h = model.fit([seq, std(aux), m], D["y"][part], batch_size=a.batch, epochs=1, verbose=0)
                if not np.isfinite(h.history["loss"][0]):            # NaN guard: back to the last good weights
                    nan_resets += 1
                    if not os.path.exists(wpath) or nan_resets > 5:
                        raise SystemExit("loss became NaN and could not be recovered")
                    model.load_weights(wpath)
                    lr_now = float(keras.backend.get_value(model.optimizer.learning_rate)) * 0.5
                    model.optimizer.learning_rate.assign(lr_now)
                    P.log(f"   loss NaN -> reloaded best weights, learning rate halved to {lr_now:.2e} (reset {nan_resets})")
                    continue
                ls.append(h.history["loss"][0]); ac.append(h.history["accuracy"][0]); ns.append(len(part))
            if not ls:
                P.log(f"epoch {ep:3d}  skipped (NaN reset)"); continue
            acc = float((model.predict([seq_va, aux_va, one_va], batch_size=8192, verbose=0).argmax(1) == y_va).mean())
            if acc > best:
                best, best_ep, wait = acc, ep, 0
                model.save_weights(wpath)
            else:
                wait += 1
                if wait % 3 == 0:
                    model.optimizer.learning_rate.assign(float(keras.backend.get_value(model.optimizer.learning_rate)) * 0.5)
            history.append(dict(epoch=ep, loss=float(np.average(ls, weights=ns)), train_acc=float(np.average(ac, weights=ns)),
                                val_acc=acc, minutes=(time.time() - t0) / 60))
            P.log(f"epoch {ep:3d}  loss {history[-1]['loss']:.4f}  train acc {100 * history[-1]['train_acc']:.2f}  "
                  f"val acc {100 * acc:.2f}  (best {100 * best:.2f} @ {best_ep})  {(time.time() - t0) / 60:.1f} min")
            if wait >= a.patience:
                P.log("early stopping"); break
        model.load_weights(wpath)

    pv = model.predict([seq_va, aux_va, one_va], batch_size=8192, verbose=0)
    res = dict(variant=variant, config=vars(a), params=int(model.count_params()), best_epoch=best_ep, history=history,
               classes=classes, val=P.scores(y_va, pv.argmax(1), classes, prov), test={}, test_closed={})
    if rec:
        pv0 = model.predict([seq_va, aux_va, np.zeros_like(one_va)], batch_size=8192, verbose=0)
        res["val_stable_view"] = P.scores(y_va, pv0.argmax(1), classes, prov)
    P.log(f"validation: acc {100 * res['val']['accuracy']:.2f}  macro-F1 {100 * res['val']['macro_f1']:.2f}")
    del D

    @tf.function(reduce_retracing=True)
    def probs(s, x, m):
        return tf.nn.softmax(out_scale * tf.cast(model([s, x, m], training=False), tf.float32))
    js = os.path.join(a.out, "results.json")
    for wk in P.TEST_WEEKS:
        files = [fn for fn, _ in meta["parts"][wk]][::a.test_stride]
        Y, PR, YC, PC = [], [], [], []
        t0 = time.time()
        for j, fn in enumerate(files, 1):
            d = P.load_part(fn, cid); seq, aux = P.to_inputs(d); aux = std(aux)
            pr = np.concatenate([probs(tf.constant(seq[s:s + 65536]), tf.constant(aux[s:s + 65536]),
                                       tf.ones((len(seq[s:s + 65536]), 1), tf.float32)).numpy()
                                 for s in range(0, len(seq), 65536)])
            Y.append(d["y"]); PR.append(pr.argmax(1))
            keep = ~bg[d["y"]]
            pc = pr[keep].copy(); pc[:, bg] = 0.0
            YC.append(d["y"][keep]); PC.append(pc.argmax(1))
            if j % max(1, len(files) // 5) == 0 or j == len(files):
                P.log(f"   test {wk}: part {j}/{len(files)} ({(time.time() - t0) / 60:.1f} min)")
        y, p = np.concatenate(Y), np.concatenate(PR)
        r = dict(n_flows=int(len(y)), raw=P.scores(y, p, classes, prov)); r["raw"]["per_class"] = P.per_class(y, p, classes)
        yc, pc = np.concatenate(YC), np.concatenate(PC)
        rc = dict(n_flows=int(len(yc)), raw=P.scores(yc, pc, classes, prov))
        res["test"][wk] = r; res["test_closed"][wk] = rc
        json.dump(res, open(js, "w"), indent=1)
        P.log(f"   {wk}: 105 classes acc {100 * r['raw']['accuracy']:.2f} F1 {100 * r['raw']['macro_f1']:.2f} | "
              f"102 services acc {100 * rc['raw']['accuracy']:.2f} F1 {100 * rc['raw']['macro_f1']:.2f}")
    L = [f"# {a.out}: {variant}", "", f"Parameters {res['params']:,}; best epoch {best_ep}; validation acc "
         f"{100 * res['val']['accuracy']:.2f}" + (f"; stable view only {100 * res['val_stable_view']['accuracy']:.2f}" if rec else ""), "",
         "| Week | Setting | Flows | Accuracy | Macro-F1 | Provider acc |", "|---|---|---|---|---|---|"]
    for wk in P.TEST_WEEKS:
        for name, src in (("105 classes", res["test"]), ("102 services (closed world)", res["test_closed"])):
            s_ = src[wk]["raw"]
            L.append(f"| {wk} | {name} | {src[wk]['n_flows']:,} | {100 * s_['accuracy']:.2f} | {100 * s_['macro_f1']:.2f} | "
                     f"{100 * s_['provider_accuracy']:.2f} |")
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n")
    P.log(f"report: {os.path.join(a.out, 'report.md')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="cache_v2"); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--d", type=int, default=256); ap.add_argument("--heads", type=int, default=4); ap.add_argument("--ff", type=int, default=512)
    ap.add_argument("--recipe", choices=["off", "on"], default="off", help="drift-aware recipe: views, shift augmentation, size tokens")
    ap.add_argument("--head", choices=["softmax", "signatures"], default="softmax")
    ap.add_argument("--view-dropout", type=float, default=0.3); ap.add_argument("--shift-bytes", type=float, default=150.0)
    ap.add_argument("--size-tokens", choices=["off", "on"], default="on", help="with --recipe on")
    ap.add_argument("--tok-dim", type=int, default=16); ap.add_argument("--tok-top", type=int, default=256)
    ap.add_argument("--scale", type=float, default=16.0); ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--loss", choices=["ce", "focal"], default="ce"); ap.add_argument("--focal-gamma", type=float, default=2.0)
    ap.add_argument("--balance-power", type=float, default=0.5); ap.add_argument("--epoch-flows", type=int, default=4000000)
    ap.add_argument("--cap", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=120); ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--clipnorm", type=float, default=0.0, help="global gradient-norm clipping (0 = off)")
    ap.add_argument("--slice", type=int, default=2000000); ap.add_argument("--val-size", type=int, default=300000)
    ap.add_argument("--test-stride", type=int, default=1); ap.add_argument("--zero-first", type=int, default=0)
    ap.add_argument("--gpu-mem", type=int, default=0); ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()
    run(a)


if __name__ == "__main__":
    main()
