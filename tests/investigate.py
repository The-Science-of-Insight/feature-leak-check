"""Active synthesis: our own investigation of one candidate, bounded at four rounds.

Data Science Methods, issue 13 (2026-12-11), theme "Scores must use only what was knowable at prediction
time". Our own simulations, not peer reviewed, not evidence for the theme's grade.

Opening question: can a model-free future-replacement check, run on a team's own feature pipeline, tell
which features use data from after the prediction time, and what does it miss? We set no expected answer.
Each round's question was chosen after reading the previous round's result, and every round is reported.

Run everything:   python investigate.py
Run one round:    python investigate.py R2
Faster, rougher:  python investigate.py --scale 0.25      (numpy only; also runs in the browser)

future_replacement_check() is the method the tool pit_leak_check.py packages; the tests check that the
tool reproduces it exactly.
"""
import json, sys, time
import numpy as np

SEED, SCALE, T = 20261211, 1.0, 600


def reps(n):
    return max(20, int(n * SCALE))


# ---------- simulated data ----------
def simulate(rng, T=T, gap_rate=0.03):
    """Two channels: a target y (AR(1) plus a 12-step season) and an exogenous x that drives it, with short
    runs of missing values (1 to 3 steps) in x at about gap_rate of the times."""
    t = np.arange(T)
    x = np.zeros(T)
    e = rng.normal(0, 1, T)
    for i in range(1, T):
        x[i] = 0.8 * x[i - 1] + e[i]
    y = np.zeros(T)
    u = rng.normal(0, 0.5, T)
    season = 2 * np.sin(2 * np.pi * t / 12)
    for i in range(1, T):
        y[i] = 0.6 * y[i - 1] + 0.5 * x[i - 1] + u[i]
    y = y + season + 10
    xo = x.copy()
    starts = np.where(rng.random(T) < gap_rate / 2)[0]
    for s in starts:
        if 20 < s < T - 5:
            xo[s:s + rng.integers(1, 4)] = np.nan
    return np.column_stack([y, xo])


# ---------- feature steps with known information dates ----------
def _roll_mean(v, w):
    c = np.cumsum(np.insert(v, 0, 0.0))
    out = np.full(len(v), np.nan)
    out[w - 1:] = (c[w:] - c[:-w]) / w
    return out


def _ffill(v):
    idx = np.where(~np.isnan(v), np.arange(len(v)), 0)
    np.maximum.accumulate(idx, out=idx)
    return v[idx]


def _bfill(v):
    return _ffill(v[::-1])[::-1]


def _interp(v):
    i = np.arange(len(v))
    ok = ~np.isnan(v)
    return np.interp(i, i[ok], v[ok])


def _centred(v, half, end_weight=0.5):
    """Centred moving average of width 2*half+1 with half weight on the two ends (the 13-month SILSO rule
    when half=6)."""
    w = np.ones(2 * half + 1); w[0] = w[-1] = end_weight; w /= w.sum()
    out = np.full(len(v), np.nan)
    out[half:len(v) - half] = np.convolve(v, w, mode="valid")
    return out


def _ewma(v, a=0.3):
    """out[0] = v[0], out[i] = a v[i] + (1 - a) out[i-1], in closed form (exact up to rounding)."""
    p = (1 - a) ** np.arange(len(v))
    w = v / p; w[1:] *= a
    return np.cumsum(w) * p


def _expanding_z(v):
    n = np.arange(1, len(v) + 1)
    m = np.cumsum(v) / n
    s = np.sqrt(np.maximum(np.cumsum(v * v) / n - m * m, 1e-12))
    return (v - m) / s


def _fft_lowpass(v, keep=0.1):
    f = np.fft.rfft(v - v.mean())
    f[int(len(f) * keep):] = 0
    return np.fft.irfft(f, len(v)) + v.mean()


# name: (function of data (T x 2), leaks?, true look-ahead in steps; -1 = global, None = depends on the gaps)
FEATURES = {
    "lag_1":           (lambda d: np.r_[np.nan, d[:-1, 0]], False, 0),
    "trailing_mean_12": (lambda d: _roll_mean(d[:, 0], 12), False, 0),
    "ewma":            (lambda d: _ewma(d[:, 0]), False, 0),
    "expanding_z":     (lambda d: _expanding_z(d[:, 0]), False, 0),
    "seasonal_diff":   (lambda d: np.r_[np.full(12, np.nan), d[12:, 0] - d[:-12, 0]], False, 0),
    "ffill_x":         (lambda d: _ffill(d[:, 1]), False, 0),
    "centred_mean_13": (lambda d: _centred(d[:, 0], 6), True, 6),
    "centred_mean_3":  (lambda d: _centred(d[:, 0], 1, 1.0), True, 1),
    "lead_bug":        (lambda d: np.r_[d[1:, 0], np.nan], True, 1),
    "bfill_x":         (lambda d: _bfill(d[:, 1]), True, None),
    "interp_x":        (lambda d: _interp(d[:, 1]), True, None),
    "global_z":        (lambda d: (d[:, 0] - d[:, 0].mean()) / d[:, 0].std(), True, -1),
    "minmax_scaled":   (lambda d: (d[:, 0] - d[:, 0].min()) / (d[:, 0].max() - d[:, 0].min()), True, -1),
    "fft_lowpass":     (lambda d: _fft_lowpass(d[:, 0]), True, -1),
}
NAMES = list(FEATURES)


def zoo(d):
    return np.column_stack([FEATURES[k][0](d) for k in NAMES])


# ---------- the method ----------
def _replace_future(d, t, rng, mean, sd):
    """Rows after t replaced by Gaussian noise with each column's mean and sd; missing values stay missing,
    so a gap-filling step sees the same gaps."""
    out = d.copy()
    noise = rng.normal(mean, sd, (len(d) - t - 1, d.shape[1]))
    fut = out[t + 1:]
    fut[~np.isnan(fut)] = noise[~np.isnan(fut)]
    return out


def _replace_unavailable(d, t, rng, mean, sd, delays):
    """Like _replace_future, but column c is known only up to t - delays[c] (a label that becomes available
    some steps after its time stamp); everything later is replaced."""
    out = d.copy()
    for c, a in enumerate(delays):
        s = max(t + 1 - int(a), 0)
        seg = out[s:, c]
        m = ~np.isnan(seg)
        seg[m] = rng.normal(mean[c], sd[c], m.sum())
    return out


def _changed(a, b, atol, rtol):
    both_nan = np.isnan(a) & np.isnan(b)
    diff = np.abs(np.nan_to_num(a - b, nan=np.inf))
    return ~both_nan & (diff > atol + rtol * np.abs(np.nan_to_num(a)))


def future_replacement_check(pipeline, d, origins, rng, draws=1, atol=1e-9, rtol=1e-9, max_lookahead=24,
                             lookahead=True, delays=None):
    """For each origin t and draw: replace every row after t with noise, rerun the whole pipeline, and flag any
    feature whose value at rows <= t changed. Then, at each origin where a feature was flagged, find its
    look-ahead: the smallest k such that replacing only rows after t + k leaves its value at row t unchanged.
    The reported look-ahead is the largest over those origins, or -1 when it exceeds max_lookahead (the feature
    depends on the far future, e.g. a whole-series statistic). With delays declared, the look-ahead search
    replaces what is unavailable at t + k (each column up to t + k - delay), so k counts rows past t until the
    value is knowable, declared delays included (changed after independent review 1; R4 does not use it).
    Returns (flagged, max change, look-ahead, number of origins flagged), one entry per feature."""
    base = pipeline(d)
    mean, sd = np.nanmean(d, 0), np.nanstd(d, 0)
    F = base.shape[1]
    maxchg = np.zeros(F); hits = np.zeros(F, int); look = np.zeros(F, int)
    hit_at = []
    for t in origins:
        hit_t = np.zeros(F, bool)
        for _ in range(draws):
            rep = _replace_future(d, t, rng, mean, sd) if delays is None else \
                _replace_unavailable(d, t, rng, mean, sd, delays)
            new = pipeline(rep)
            ch = _changed(base[:t + 1], new[:t + 1], atol, rtol)
            hit_t |= ch.any(0)
            dif = np.abs(np.nan_to_num(base[:t + 1] - new[:t + 1], nan=0.0))
            maxchg = np.maximum(maxchg, np.where(ch, dif, 0).max(0))
        hits += hit_t
        hit_at.append(hit_t)
    flagged = hits > 0
    for t, hit_t in zip(origins, hit_at if lookahead else []):
        open_ = hit_t & (look != -1)                 # features whose look-ahead at t is still unknown
        k = 0
        while open_.any():
            if t + k + 1 - (0 if delays is None else min(delays)) >= len(d):
                break
            ch = np.zeros(F, bool)
            for _ in range(draws):
                new = pipeline(_replace_future(d, t + k, rng, mean, sd) if delays is None else
                               _replace_unavailable(d, t + k, rng, mean, sd, delays))
                ch |= _changed(base[t], new[t], atol, rtol)
            done = open_ & ~ch
            look[done] = np.maximum(look[done], k)
            open_ &= ch
            k += 1
            if k > max_lookahead:
                look[open_] = -1
                break
    return flagged, maxchg, look, hits


def random_origins(rng, n, T=T, lo=100, hi=None):
    hi = T - 80 if hi is None else hi
    return np.sort(rng.choice(np.arange(lo, hi), n, replace=False))


# ---------- Round 1: does the check sort a zoo of feature steps correctly? ----------
def round1(rng):
    R = reps(100)
    det = {k: 0 for k in NAMES}; det1 = {k: 0 for k in NAMES}
    look_ok = {k: 0 for k in NAMES}
    for _ in range(R):
        d = simulate(rng)
        orig = random_origins(rng, 20)
        fl, _, lk, hits = future_replacement_check(zoo, d, orig, rng)
        for i, k in enumerate(NAMES):
            det[k] += int(fl[i])
            truth = FEATURES[k][2]
            if FEATURES[k][1] and truth is not None and fl[i]:
                look_ok[k] += lk[i] == truth
        # one origin only
        fl1, _, _, _ = future_replacement_check(zoo, d, orig[:1], rng)
        for i, k in enumerate(NAMES):
            det1[k] += int(fl1[i])
    causal = [k for k in NAMES if not FEATURES[k][1]]
    leak = [k for k in NAMES if FEATURES[k][1]]
    out = {"n": R, "flag_rate_20": {k: det[k] / R for k in NAMES}, "flag_rate_1": {k: det1[k] / R for k in NAMES},
           "false_alarm_rate": float(np.mean([det[k] / R for k in causal])),
           "dense_leaks_flag_rate": float(np.mean([det[k] / R for k in leak if k not in ("bfill_x", "interp_x")])),
           "lookahead_exact": {k: look_ok[k] / max(det[k], 1) for k in leak if FEATURES[k][2] is not None},
           "n_causal": len(causal), "n_leaky": len(leak)}
    return out


# ---------- Round 2: which origins catch leaks that happen only at some times? ----------
def gap_origins(d, lo=100, hi=None):
    """Origins just before or inside a run of missing values in any column: where row t + 1 has a gap."""
    hi = len(d) - 80 if hi is None else hi
    nxt = np.isnan(d[1:]).any(1)
    return np.array([t for t in range(lo, hi) if nxt[t]], int)


def event_fix(d, events):
    """A calendar fix: on event dates (say, holidays) the value is replaced by the mean of its two neighbours."""
    y = d[:, 0].copy()
    y[events] = (d[events - 1, 0] + d[events + 1, 0]) / 2
    return y


def round2(rng):
    R = reps(100)
    leaks = ["bfill_x", "interp_x", "event_fix"]
    strategies = ("random_20", "random_100", "gap_targeted", "all")
    caught = {s: {k: 0 for k in leaks} for s in strategies}
    calls = {s: 0 for s in strategies}
    for _ in range(R):
        d = simulate(rng)
        events = np.sort(rng.choice(np.arange(20, T - 20), int(0.02 * T), replace=False))
        pipe = lambda z: np.column_stack([_bfill(z[:, 1]), _interp(z[:, 1]), event_fix(z, events)])
        sets = {"random_20": random_origins(rng, 20), "random_100": random_origins(rng, 100),
                "gap_targeted": gap_origins(d), "all": np.arange(100, T - 80)}
        for s, o in sets.items():
            fl, _, _, _ = future_replacement_check(pipe, d, o, rng, lookahead=False)
            for i, k in enumerate(leaks):
                caught[s][k] += int(fl[i])
            calls[s] += len(o)
    return {"n": R, "flag_rate": {s: {k: caught[s][k] / R for k in leaks} for s in strategies},
            "mean_origins": {s: calls[s] / R for s in strategies}}


# ---------- Round 3: does a flag say how much harm, and does as-of recomputation remove it? ----------
def as_of(pipeline, d, rows):
    """Each row's features as they could have been computed at that time: run the pipeline on the data up to
    that row and keep, per feature, the latest value that exists (a step whose value at t is not yet known,
    like a centred average, falls back to its most recent known value)."""
    out = []
    for t in rows:
        f = pipeline(d[:t + 1])
        last = np.full(f.shape[1], np.nan)
        for j in range(f.shape[1]):
            ok = np.where(~np.isnan(f[:, j]))[0]
            if len(ok):
                last[j] = f[ok[-1], j]
        out.append(last)
    return np.array(out)


def ridge_rmse(Xtr, ytr, Xte, yte, lam=1e-3):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    A = np.column_stack([np.ones(len(Xtr)), (Xtr - mu) / sd])
    B = np.column_stack([np.ones(len(Xte)), (Xte - mu) / sd])
    beta = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ ytr)
    return float(np.sqrt(np.mean((B @ beta - yte) ** 2)))


def spearman(a, b):
    """Rank correlation (ties broken by order); None when either input is constant."""
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def _lags(v, L):
    return np.column_stack([np.r_[np.full(i, np.nan), v[:len(v) - i]] for i in range(L)])


def round3(rng):
    """Two base forecasters: (a) the current value of y and x, as first planned; (b) added after the first run,
    the last 12 values of y and the current x, because (a) could not use what a centred average carries.
    Added after independent review 1: within-feature correlations and a change size divided by the feature's
    standard deviation, because the pooled correlation mixes features on different scales."""
    R = reps(100)
    leak = [k for k in NAMES if FEATURES[k][1] and k not in ("bfill_x", "interp_x")]
    bases = {"base2": lambda z: np.column_stack([z[:, 0], _ffill(z[:, 1])]),
             "base12": lambda z: np.column_stack([_lags(z[:, 0], 12), _ffill(z[:, 1])])}
    tr, te = np.arange(100, 400), np.arange(400, T - 20)
    rows = np.r_[tr, te]
    ntr = len(tr)
    out = {"n": R}
    sims = [simulate(rng) for _ in range(R)]
    for bname, base_pipe in bases.items():
        ratio_full = {k: [] for k in leak}; ratio_asof = {k: [] for k in leak}
        sizes, infl, feat, scaled = [], [], [], []
        for d in sims:
            target = d[rows + 1, 0]
            Bf = base_pipe(d)[rows]
            rb = ridge_rmse(Bf[:ntr], target[:ntr], Bf[ntr:], target[ntr:])
            orig = random_origins(rng, 5)
            for k in leak:
                pipe = lambda z, k=k: FEATURES[k][0](z)[:, None]
                full = pipe(d)[rows]
                X = np.column_stack([Bf, full])
                rf = ridge_rmse(X[:ntr], target[:ntr], X[ntr:], target[ntr:])
                Xa = np.column_stack([Bf, as_of(pipe, d, rows)])
                ra = ridge_rmse(Xa[:ntr], target[:ntr], Xa[ntr:], target[ntr:])
                ratio_full[k].append(rf / rb); ratio_asof[k].append(ra / rb)
                _, chg, _, _ = future_replacement_check(pipe, d, orig, rng, lookahead=False)
                sizes.append(float(chg[0])); infl.append(ra / rf)
                feat.append(k); scaled.append(float(chg[0]) / (float(np.nanstd(full)) + 1e-12))
        infl, sizes, feat, scaled = np.array(infl), np.array(sizes), np.array(feat), np.array(scaled)
        within = {k: spearman(sizes[feat == k], infl[feat == k]) for k in leak}
        within_scaled = {k: spearman(scaled[feat == k], infl[feat == k]) for k in leak}
        vals = [v for v in within.values() if v is not None]
        out[bname] = {
            "leaky_over_honest": {k: float(np.mean(np.array(ratio_full[k]) / np.array(ratio_asof[k]))) for k in leak},
            # one-sided: the leak did not lower the error by more than 1% (includes leaks that made it worse)
            "share_not_improved_1pct": float(np.mean(infl < 1.01)),
            # two-sided: the leak moved the error by less than 1% either way
            "share_within_1pct": float(np.mean(np.abs(infl - 1) < 0.01)),
            "rmse_ratio_full": {k: float(np.mean(v)) for k, v in ratio_full.items()},
            "rmse_ratio_as_of": {k: float(np.mean(v)) for k, v in ratio_asof.items()},
            "spearman_change_vs_inflation": spearman(sizes, infl),
            # added after independent review 1: the pooled figure mixes features on different scales, so
            # correlate within each feature, and pooled again with the change divided by the feature's sd
            "spearman_within_feature": within,
            "spearman_within_min": float(min(vals)), "spearman_within_max": float(max(vals)),
            "spearman_within_feature_scaled": within_scaled,
            "spearman_scaled_change_vs_inflation": spearman(scaled, infl)}
    return out


# ---------- Round 4: which ways of wrapping a pipeline hide a leak from the check? ----------
def is_deterministic(pipeline, d):
    """The guard the tool runs first: two runs on the same data must agree exactly."""
    a, b = pipeline(d), pipeline(d)
    return bool(np.array_equal(a, b, equal_nan=True))


def round4(rng):
    R = reps(100)
    cases = ("label_computed_inside", "label_as_column", "label_as_column_declared_delay",
             "scaler_fitted_inside", "scaler_fitted_outside", "random_jitter")
    flagged = {c: 0 for c in cases}
    guard = {c: 0 for c in cases}
    for _ in range(R):
        d = simulate(rng)
        y = d[:, 0]
        # a label stamped at t that summarises y five steps later (the TGB pattern)
        label = np.r_[(y[5:] + y[4:-1]) / 2, np.nan, np.nan, np.nan, np.nan, np.nan]
        dl = np.column_stack([y, label])
        mu, sd = y.mean(), y.std()
        jit = np.random.default_rng(rng.integers(1 << 31))
        pipes = {
            "label_computed_inside": (d, lambda z: np.r_[np.nan, ((z[5:, 0] + z[4:-1, 0]) / 2)[:-1],
                                                         np.full(5, np.nan)][:len(z), None], None),
            "label_as_column": (dl, lambda z: np.r_[np.nan, z[:-1, 1]][:, None], None),
            "label_as_column_declared_delay": (dl, lambda z: np.r_[np.nan, z[:-1, 1]][:, None], [0, 6]),
            "scaler_fitted_inside": (d, lambda z: ((z[:, 0] - z[:, 0].mean()) / z[:, 0].std())[:, None], None),
            "scaler_fitted_outside": (d, lambda z: ((z[:, 0] - mu) / sd)[:, None], None),
            "random_jitter": (d, lambda z: (_roll_mean(z[:, 0], 12) + jit.normal(0, 1e-6, len(z)))[:, None], None),
        }
        orig = random_origins(rng, 20)
        for c, (data, pipe, delays) in pipes.items():
            guard[c] += int(not is_deterministic(pipe, data))
            fl, _, _, _ = future_replacement_check(pipe, data, orig, rng, lookahead=False, delays=delays)
            flagged[c] += int(fl[0])
    return {"n": R, "flag_rate": {c: flagged[c] / R for c in cases},
            "guard_fired": {c: guard[c] / R for c in cases}}


ROUNDS = {"R1": round1, "R2": round2, "R3": round3, "R4": round4}


def _own_sha():
    """sha256 of this file, so the article can show which code produced its numbers (None in a browser)."""
    try:
        import hashlib
        with open(__file__, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except Exception:
        return None


def main(argv):
    global SCALE
    if "--scale" in argv:
        SCALE = float(argv[argv.index("--scale") + 1])
    which = [a for a in argv if a in ROUNDS] or list(ROUNDS)
    out = {"seed": SEED, "scale": SCALE, "code_sha256": _own_sha(), "results": {}}
    for k in which:
        t0 = time.time()
        r = ROUNDS[k](np.random.default_rng([SEED, int(k[1])]))
        r["seconds"] = round(time.time() - t0, 1)
        out["results"][k] = r
    json.dump(out, sys.stdout, indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1:])
