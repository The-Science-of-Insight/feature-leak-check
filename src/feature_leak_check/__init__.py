"""pit_leak_check 0.1.0: a future-replacement check for time-indexed feature pipelines.

From the case study "Point-in-time evaluation" (The Science of Insight, Data Science Methods, December 11,
2026). Prototype: tested only on that study's simulations.

What it does
    You hand it your feature pipeline (a function from a time-ordered table to a table of features with the
    same rows) and your data. For each forecast origin t it replaces every input row after t with noise,
    reruns the whole pipeline, and flags any feature whose values at rows <= t changed. A causal pipeline gives
    exactly no change. For each flagged feature it also finds the look-ahead: how many rows past t the feature
    at row t reads (6 for a centred 13-month average; "far" for a whole-series statistic); with delays
    declared, it counts rows past t until the value is knowable, delays included. as_of() recomputes features
    as they could have been known at each row (hiding values of delayed columns that were not yet known), so
    you can rescore your model and see how much a flagged leak actually moved the score.

    from pit_leak_check import check, as_of
    rep = check(build_features, df)                 # df: rows in time order
    print(rep.summary())
    rep.leaking                                     # names of features that read the future
    honest = as_of(build_features, df, rows=test_rows, delays={"label": 5})   # point-in-time features

    python pit_leak_check.py data.csv --pipeline features.py:build_features [--origins all|gaps|N]
                             [--delay label=6] [--json]

When to trust it
    * For a deterministic pipeline a flag is reliable: some output at or before t changed when only data after
      t changed (a pipeline with randomness would change anyway; the check refuses one). In the study the
      check never flagged a causal step (0 of 6 kinds, 100 series each) and flagged every leak that acts at
      every row (centred averages, look-ahead bugs, whole-series scaling, full-series filtering).
    * The look-ahead it reports was exact for every local leak in the study.

When not to trust it
    * No flag is not proof of no leak. It only sees what happens inside the function you pass:
      - state fitted outside the function (a scaler, encoder or model fitted on all the data and captured
        in a closure) is invisible; fit it inside the function;
      - a column that is itself computed from the future (a label stamped at query time but summarising
        later events) looks like ordinary past data; declare its availability delay with delays=, or
        compute it inside the function from the raw events.
    * Leaks that act only at some rows (back-filled or interpolated gaps, calendar fixes on event dates)
      are caught only if an origin falls on one of those rows. The default, origins="all", tests every row;
      with 20 random origins the study caught such leaks in only 38% to 39% of series.
    * The size of a change does not measure harm. Within each leaking feature of the study it did not track
      how much the leak improved a forecast score; use as_of() and rescore.
    * Pipelines must be deterministic; the check refuses one that gives different output on the same data.
    * Noise keeps each column's mean and sd. A feature that reads the future only through rare extremes (for
      example a min-max scaling) may be unchanged by some draws; more origins or draws=2 help.
"""
import argparse
import importlib.util
import json
import sys

import numpy as np

__version__ = "0.1.0"


def _to_array(x, n_rows, what):
    """Pipeline output or data as a float 2-D array, with column names when available."""
    names = None
    if hasattr(x, "columns"):                                   # pandas DataFrame
        names = [str(c) for c in x.columns]
        x = x.to_numpy(dtype=float)
    elif hasattr(x, "to_numpy"):                                # pandas Series
        names = [str(getattr(x, "name", None) or "feature_0")]
        x = x.to_numpy(dtype=float)
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be numeric")
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError(f"{what} must be one- or two-dimensional")
    if n_rows is not None and a.shape[0] != n_rows:
        raise ValueError(f"{what} has {a.shape[0]} rows; the pipeline must return one row per input row "
                         f"({n_rows})")
    return a, names


def _replace_future(d, t, rng, mean, sd):
    out = d.copy()
    noise = rng.normal(mean, sd, (len(d) - t - 1, d.shape[1]))
    fut = out[t + 1:]
    fut[~np.isnan(fut)] = noise[~np.isnan(fut)]
    return out


def _replace_unavailable(d, t, rng, mean, sd, delays):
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


class LeakReport:
    """Result of check(): one entry per feature, plus the settings used."""

    def __init__(self, names, flagged, maxchg, look, hits, origins, max_lookahead, delays):
        self.names = names
        self.origins = [int(t) for t in origins]
        self.max_lookahead = max_lookahead
        self.delays = delays
        self.features = []
        for i, n in enumerate(names):
            la = None
            if flagged[i]:
                la = "far" if look[i] == -1 else int(look[i])
            self.features.append({"name": n, "leaks": bool(flagged[i]), "max_change": float(maxchg[i]),
                                  "lookahead": la, "origins_flagged": int(hits[i])})

    @property
    def leaking(self):
        return [f["name"] for f in self.features if f["leaks"]]

    @property
    def ok(self):
        return not self.leaking

    def summary(self):
        lines = [f"pit_leak_check {__version__}: {len(self.features)} features, {len(self.origins)} origins"
                 + (f", declared delays {self.delays}" if self.delays else "")]
        for f in self.features:
            if f["leaks"]:
                la = (f"reads beyond {self.max_lookahead} rows ahead" if f["lookahead"] == "far"
                      else f"reads {f['lookahead']} row(s) ahead")
                if self.delays:
                    la += " (counting declared delays)"
                lines.append(f"  LEAK  {f['name']}: changed at {f['origins_flagged']} of {len(self.origins)} "
                             f"origins; {la}")
            else:
                lines.append(f"  ok    {f['name']}")
        lines.append("No flag is not proof: state fitted outside the pipeline and columns computed from the "
                     "future are invisible to this check." if self.ok else
                     "A flag says the feature reads the future; rescore with as_of() to see how much it matters.")
        return "\n".join(lines)

    def to_dict(self):
        return {"tool": f"pit_leak_check {__version__}", "ok": self.ok, "leaking": self.leaking,
                "n_origins": len(self.origins), "delays": self.delays, "features": self.features}


def _norm_delays(delays, is_df, cols, C):
    """Declared delays as a list with one whole number per column, or None. For a DataFrame, dict keys are
    matched to column names as strings (so {1: 5} names a column labelled 1); two keys that name the same
    column are refused. For an array, dict keys must be column positions."""
    if delays is None:
        return None
    if isinstance(delays, dict):
        if is_df:
            norm = {}
            for k, v in delays.items():
                if str(k) in norm:
                    raise ValueError(f"delays names column {k!r} twice")
                norm[str(k)] = v
            unknown = [k for k in norm if k not in cols]
            if unknown:
                raise ValueError(f"delays names unknown columns {unknown}")
            delays = [norm.get(c, 0) for c in cols]
        else:
            if any(isinstance(k, bool) or not isinstance(k, (int, np.integer)) for k in delays):
                raise ValueError("for an array, delays keys must be column positions")
            unknown = [k for k in delays if not 0 <= k < C]
            if unknown:
                raise ValueError(f"delays names unknown columns {unknown}")
            delays = [delays.get(i, 0) for i in range(C)]
    else:
        delays = list(delays)
        if len(delays) != C:
            raise ValueError(f"delays needs one entry per column ({C})")
    try:
        bad = any((not float(a).is_integer()) or a < 0 for a in delays)
    except (TypeError, ValueError):
        bad = True
    if bad:
        raise ValueError("delays must be non-negative whole numbers of rows")
    return [int(a) for a in delays]


def gap_origins(d, lo=0, hi=None):
    """Origins on the missing rows themselves (any column), where a back-fill or interpolation reads later rows.
    The case study's round 2 used the row before each gap instead, which misses one-row gaps; this rule
    replaces it (see the tests)."""
    hi = len(d) - 1 if hi is None else hi
    miss = np.isnan(d).any(1)
    return np.array([t for t in range(lo, hi) if miss[t]], int)


def check(pipeline, data, origins="all", draws=1, delays=None, atol=1e-9, rtol=1e-9, max_lookahead=24,
          lookahead=True, seed=0, rng=None):
    """Future-replacement check of `pipeline` on `data`.

    pipeline   function taking data of the same type as `data` (numpy array or pandas DataFrame, rows in time
               order) and returning features with one row per input row (array, Series or DataFrame).
    origins    "all" (every row but the last), "gaps" (rows with missing values; covers gap-filling leaks only), an int
               (that many random rows), or an explicit list of row positions.
    draws      noise draws per origin.
    delays     availability delay per input column, in rows: a dict {column: delay} (column names for a
               DataFrame, matched as strings; positions for an array) or a list with one entry per column.
               Column c is treated as known at t only up to row t - delay, in the check and in the
               look-ahead search.
    atol, rtol tolerance for "changed" (float noise), max_lookahead the longest look-ahead searched.
    Returns a LeakReport. Raises ValueError for bad input or a pipeline that is not deterministic."""
    is_df = hasattr(data, "columns") and hasattr(data, "iloc")
    d, cols = _to_array(data, None, "data")
    T, C = d.shape
    if T < 3:
        raise ValueError("data needs at least 3 rows")
    if np.isinf(d).any():
        raise ValueError("data contains infinite values")
    if not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("draws must be a positive whole number")
    if not isinstance(max_lookahead, (int, np.integer)) or max_lookahead < 0:
        raise ValueError("max_lookahead must be a non-negative whole number")
    delays = _norm_delays(delays, is_df, cols, C)
    rng = rng if rng is not None else np.random.default_rng(seed)

    def run(arr):
        z = data.__class__(arr, index=data.index, columns=data.columns) if is_df else arr
        out, names = _to_array(pipeline(z), T, "pipeline output")
        return out, names

    if isinstance(origins, str):
        if origins == "all":
            origins = np.arange(0, T - 1)
        elif origins == "gaps":
            origins = gap_origins(d)
            if len(origins) == 0:
                raise ValueError('origins="gaps" but the data has no missing values; use "all" or a number')
        else:
            raise ValueError('origins must be "all", "gaps", a number or a list of row positions')
    elif isinstance(origins, (int, np.integer)) and not isinstance(origins, bool):
        if not 1 <= origins <= T - 1:
            raise ValueError(f"origins must be between 1 and {T - 1}")
        origins = np.sort(rng.choice(np.arange(0, T - 1), int(origins), replace=False))
    else:
        origins = np.asarray(list(origins))
        if origins.size == 0 or not np.all(np.equal(np.mod(origins, 1), 0)):
            raise ValueError("origins must be whole row positions")
        origins = origins.astype(int)
        if origins.min() < 0 or origins.max() > T - 2:
            raise ValueError(f"origins must lie between 0 and {T - 2} (each needs at least one later row)")

    base, names = run(d)
    again, _ = run(d)
    if not np.array_equal(base, again, equal_nan=True):
        raise ValueError("the pipeline gave different output on the same data; fix its random seed first")
    F = base.shape[1]
    names = names or [f"feature_{j}" for j in range(F)]
    mean, sd = np.nanmean(d, 0), np.nanstd(d, 0)
    sd = np.where(np.isnan(sd), 1.0, sd)
    mean = np.where(np.isnan(mean), 0.0, mean)

    def replaced(t):
        return _replace_future(d, t, rng, mean, sd) if delays is None else \
            _replace_unavailable(d, t, rng, mean, sd, delays)

    maxchg = np.zeros(F); hits = np.zeros(F, int); look = np.zeros(F, int)
    hit_at = []
    for t in origins:
        hit_t = np.zeros(F, bool)
        for _ in range(draws):
            new, _ = run(replaced(t))
            ch = _changed(base[:t + 1], new[:t + 1], atol, rtol)
            hit_t |= ch.any(0)
            dif = np.abs(np.nan_to_num(base[:t + 1] - new[:t + 1], nan=0.0))
            maxchg = np.maximum(maxchg, np.where(ch, dif, 0).max(0))
        hits += hit_t
        hit_at.append(hit_t)
    flagged = hits > 0
    # look-ahead search: with delays declared, replace what is unavailable at t + k, so k counts rows past t
    # until the value is knowable, declared delays included
    for t, hit_t in zip(origins, hit_at if lookahead else []):
        open_ = hit_t & (look != -1)
        k = 0
        while open_.any():
            if t + k + 1 - (0 if delays is None else min(delays)) >= T:
                break
            ch = np.zeros(F, bool)
            for _ in range(draws):
                new, _ = run(replaced(t + k))
                ch |= _changed(base[t], new[t], atol, rtol)
            done = open_ & ~ch
            look[done] = np.maximum(look[done], k)
            open_ &= ch
            k += 1
            if k > max_lookahead:
                look[open_] = -1
                break
    return LeakReport(names, flagged, maxchg, look, hits, origins, max_lookahead, delays)


def as_of(pipeline, data, rows, delays=None):
    """Features as they could have been computed at each row: run the pipeline on the data up to that row and
    keep, per feature, the latest value that exists. Returns an array (or a DataFrame indexed by those rows when
    `data` is a DataFrame and the pipeline returns one).

    delays     availability delay per input column, as in check(). At row t, values of column c after row
               t - delay are not yet known and are set to missing (NaN) before the pipeline runs, so the
               pipeline must accept missing values. Without delays, a column stamped before it was complete (a
               label) is used as if known at its time stamp, and the result is not point-in-time."""
    is_df = hasattr(data, "columns") and hasattr(data, "iloc")
    d, cols = _to_array(data, None, "data")
    delays = _norm_delays(delays, is_df, cols, d.shape[1])
    rows = np.asarray(list(rows))
    if rows.size == 0 or not np.all(np.equal(np.mod(rows, 1), 0)) or rows.min() < 0 or rows.max() >= len(d):
        raise ValueError(f"rows must be whole row positions between 0 and {len(d) - 1}")
    out, names = [], None
    for t in rows.astype(int):
        if delays is None:
            z = data.iloc[:t + 1] if is_df else d[:t + 1]
        else:
            a = d[:t + 1].copy()
            for c, lag in enumerate(delays):
                if lag:
                    a[max(t + 1 - lag, 0):, c] = np.nan
            z = data.__class__(a, index=data.index[:t + 1], columns=data.columns) if is_df else a
        f, names = _to_array(pipeline(z), t + 1, "pipeline output")
        last = np.full(f.shape[1], np.nan)
        for j in range(f.shape[1]):
            ok = np.where(~np.isnan(f[:, j]))[0]
            if len(ok):
                last[j] = f[ok[-1], j]
        out.append(last)
    out = np.array(out)
    if is_df and names:
        import pandas as pd
        return pd.DataFrame(out, index=data.index[rows.astype(int)], columns=names)
    return out


def _load_pipeline(spec):
    if ":" not in spec:
        raise ValueError("--pipeline must look like path/to/file.py:function")
    path, fn = spec.rsplit(":", 1)
    s = importlib.util.spec_from_file_location("user_pipeline", path)
    if s is None:
        raise ValueError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    if not hasattr(mod, fn):
        raise ValueError(f"{path} has no function {fn}")
    return getattr(mod, fn)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Future-replacement leak check for a feature pipeline.")
    ap.add_argument("csv", help="CSV with rows in time order")
    ap.add_argument("--pipeline", required=True, help="file.py:function taking a DataFrame, returning features")
    ap.add_argument("--time", help="optional time column: rows are sorted by it and it becomes the index")
    ap.add_argument("--origins", default="all", help='"all", "gaps" or a number of random origins')
    ap.add_argument("--delay", action="append", default=[], help="column=rows availability delay (repeatable)")
    ap.add_argument("--draws", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    import pandas as pd
    df = pd.read_csv(a.csv)
    if a.time:
        df = df.sort_values(a.time).set_index(a.time)
    delays = {}
    for item in a.delay:
        k, _, v = item.partition("=")
        if not v.strip().isdigit():
            ap.error(f"--delay {item}: use column=rows")
        delays[k.strip()] = int(v)
    origins = int(a.origins) if a.origins.isdigit() else a.origins
    rep = check(_load_pipeline(a.pipeline), df, origins=origins, draws=a.draws, delays=delays or None,
                seed=a.seed)
    print(json.dumps(rep.to_dict(), indent=1) if a.json else rep.summary())
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
