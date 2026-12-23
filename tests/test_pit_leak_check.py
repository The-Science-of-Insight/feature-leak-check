"""Tests for pit_leak_check: it must reproduce the case study's check exactly and refuse bad input.

Run: python test_pit_leak_check.py   (or pytest)"""
from conftest import load_study
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

inv = load_study()
import feature_leak_check as plc

HERE = os.path.dirname(os.path.abspath(__file__))


def _tool_backed(pipeline, d, origins, rng, draws=1, atol=1e-9, rtol=1e-9, max_lookahead=24, lookahead=True,
                 delays=None):
    rep = plc.check(pipeline, d, origins=list(origins), rng=rng, draws=draws, atol=atol, rtol=rtol,
                    max_lookahead=max_lookahead, lookahead=lookahead, delays=delays)
    fl = np.array([f["leaks"] for f in rep.features])
    chg = np.array([f["max_change"] for f in rep.features])
    look = np.array([0 if f["lookahead"] is None else (-1 if f["lookahead"] == "far" else f["lookahead"])
                     for f in rep.features])
    hits = np.array([f["origins_flagged"] for f in rep.features])
    return fl, chg, look, hits


def test_same_result_as_investigation_on_the_zoo():
    for seed in range(5):
        d = inv.simulate(np.random.default_rng(seed))
        orig = inv.random_origins(np.random.default_rng(100 + seed), 20)
        a = inv.future_replacement_check(inv.zoo, d, orig, np.random.default_rng(seed))
        b = _tool_backed(inv.zoo, d, orig, np.random.default_rng(seed))
        for x, y in zip(a, b):
            assert np.array_equal(x, y), (seed, x, y)


def test_reproduces_round1_numbers_exactly():
    want = json.load(open(os.path.join(HERE, "results.json")))["results"]["R1"]
    orig_fn, inv.SCALE = inv.future_replacement_check, 1.0
    try:
        inv.future_replacement_check = _tool_backed
        got = inv.round1(np.random.default_rng([inv.SEED, 1]))
    finally:
        inv.future_replacement_check = orig_fn
    want = {k: v for k, v in want.items() if k != "seconds"}
    assert got == want, (got, want)


def test_declared_delay_catches_label_column():
    rng = np.random.default_rng(3)
    d = inv.simulate(rng)
    y = d[:, 0]
    label = np.r_[(y[5:] + y[4:-1]) / 2, np.full(5, np.nan)]
    dl = np.column_stack([y, label])
    past_label = lambda z: np.r_[np.nan, z[:-1, 1]]
    assert plc.check(past_label, dl, origins=30).ok                     # invisible without the delay
    rep = plc.check(past_label, dl, origins=30, delays=[0, 6])
    assert rep.leaking == ["feature_0"]


def test_lookahead_honours_declared_delays():
    # review 1 bug (a): with a delay declared the look-ahead used to read 0; the label at t - 1 is complete only
    # at t + 5, so the feature at t is knowable 5 rows after t
    d = inv.simulate(np.random.default_rng(3))
    y = d[:, 0]
    dl = np.column_stack([y, np.r_[(y[5:] + y[4:-1]) / 2, np.full(5, np.nan)]])
    rep = plc.check(lambda z: np.r_[np.nan, z[:-1, 1]], dl, origins=30, delays=[0, 6])
    assert rep.features[0]["lookahead"] == 5, rep.features
    assert "reads 5 row(s) ahead (counting declared delays)" in rep.summary()
    # a delayed column that is not read keeps a causal feature clean; an undelayed leak keeps its look-ahead
    rep = plc.check(lambda z: np.column_stack([z[:, 0], np.r_[z[1:, 0], np.nan]]), dl, origins=20,
                    delays=[0, 6])
    assert [f["leaks"] for f in rep.features] == [False, True] and rep.features[1]["lookahead"] == 1


def test_dataframe_delay_keys_with_non_string_names():
    # review 1 bug (b): delays={1: 6} on a DataFrame whose columns are 0 and 1 passed validation but was dropped
    import pandas as pd
    d = inv.simulate(np.random.default_rng(3))
    y = d[:, 0]
    df = pd.DataFrame(np.column_stack([y, np.r_[(y[5:] + y[4:-1]) / 2, np.full(5, np.nan)]]))   # columns 0, 1
    past = lambda z: z[[1]].shift(1)
    assert plc.check(past, df, origins=30).ok
    for keys in ({1: 6}, {"1": 6}):
        rep = plc.check(past, df, origins=30, delays=keys)
        assert rep.leaking == ["1"] and rep.delays == [0, 6], (keys, rep.delays)
    assert _raises(plc.check, past, df, origins=5, delays={1: 6, "1": 2})        # same column twice
    assert _raises(plc.check, past, df, origins=5, delays={2: 6})                # no such column


def test_as_of_with_delays():
    # review 1 bug (c): as_of had no delays; at row t a label with delay 6 is known only through row t - 6
    import pandas as pd
    d = inv.simulate(np.random.default_rng(3))
    y = d[:, 0]
    label = np.r_[(y[5:] + y[4:-1]) / 2, np.full(5, np.nan)]
    dl = np.column_stack([y, label])
    past = lambda z: np.r_[np.nan, z[:-1, 1]]
    rows = np.arange(100, 110)
    assert np.allclose(plc.as_of(past, dl, rows)[:, 0], label[rows - 1])             # not point-in-time
    assert np.allclose(plc.as_of(past, dl, rows, delays=[0, 6])[:, 0], label[rows - 6])
    df = pd.DataFrame(dl, columns=["y", "label"])
    got = plc.as_of(lambda z: z[["label"]].shift(1), df, rows, delays={"label": 6})
    assert np.allclose(got["label"].to_numpy(), label[rows - 6])
    assert _raises(plc.as_of, past, dl, rows, delays=[0])


def test_dataframe_names_lookahead_and_as_of():
    import pandas as pd
    d = inv.simulate(np.random.default_rng(5))
    df = pd.DataFrame(d, columns=["y", "x"], index=pd.date_range("2020-01-01", periods=len(d), freq="D"))

    def build(z):
        return pd.DataFrame({"trail": z["y"].rolling(12).mean(),
                             "centred": z["y"].rolling(13, center=True).mean(),
                             "zscore": (z["y"] - z["y"].mean()) / z["y"].std(),
                             "x_ffill": z["x"].ffill()}, index=z.index)
    rep = plc.check(build, df, origins=40, seed=1)
    feats = {f["name"]: f for f in rep.features}
    assert rep.leaking == ["centred", "zscore"]
    assert feats["centred"]["lookahead"] == 6 and feats["zscore"]["lookahead"] == "far"
    assert "LEAK  centred" in rep.summary() and rep.to_dict()["tool"].startswith("pit_leak_check")
    honest = plc.as_of(build, df, rows=[100, 101])
    assert list(honest.columns) == ["trail", "centred", "zscore", "x_ffill"]
    # as of row 100 the centred average is known only up to row 94
    assert abs(honest["centred"].iloc[0] - df["y"].iloc[88:101].mean()) < 1e-9
    assert abs(honest["trail"].iloc[0] - df["y"].iloc[89:101].mean()) < 1e-9


def test_gap_rule_catches_one_row_gaps():
    # a single missing row, back-filled: the round 2 rule (row before the gap) misses it, the tool's rule does not
    d = np.column_stack([np.arange(30.0), np.arange(30.0)])
    d[12, 1] = np.nan
    bfill = lambda z: inv._bfill(z[:, 1])
    assert list(inv.gap_origins(d, lo=0, hi=29)) == [11]
    assert not inv.future_replacement_check(lambda z: bfill(z)[:, None], d, [11], np.random.default_rng(0))[0][0]
    rep = plc.check(bfill, d, origins="gaps")
    assert rep.origins == [12] and rep.leaking == ["feature_0"]


def test_as_of_matches_investigation():
    d = inv.simulate(np.random.default_rng(9))
    rows = np.arange(100, 130)
    assert np.array_equal(plc.as_of(inv.zoo, d, rows), inv.as_of(inv.zoo, d, rows), equal_nan=True)


def test_cli_exit_codes():
    d = inv.simulate(np.random.default_rng(2))
    with tempfile.TemporaryDirectory() as tmp:
        csv = os.path.join(tmp, "p.csv")
        with open(csv, "w") as f:
            f.write("day,y,x\n" + "".join(f"{i},{d[i, 0]},{'' if np.isnan(d[i, 1]) else d[i, 1]}\n"
                                          for i in range(200)))
        with open(os.path.join(tmp, "feats.py"), "w") as f:
            f.write("def good(df):\n    return df[['y']].rolling(3).mean()\n"
                    "def bad(df):\n    return df[['x']].bfill()\n")
        base = [sys.executable, plc.__file__, csv, "--time", "day"]
        ok = subprocess.run(base + ["--pipeline", os.path.join(tmp, "feats.py") + ":good"], capture_output=True,
                            text=True)
        assert ok.returncode == 0, ok.stderr
        bad = subprocess.run(base + ["--pipeline", os.path.join(tmp, "feats.py") + ":bad", "--json"],
                             capture_output=True, text=True)
        assert bad.returncode == 1 and json.loads(bad.stdout)["leaking"] == ["x"], bad.stdout + bad.stderr


def _raises(fn, *a, **kw):
    try:
        fn(*a, **kw)
    except ValueError:
        return True
    return False


def test_rejects_bad_input():
    d = inv.simulate(np.random.default_rng(1))[:50]
    f = lambda z: z[:, :1]
    assert _raises(plc.check, f, d[:2])                                   # too short
    assert _raises(plc.check, lambda z: z[:-1], d)                        # wrong number of rows
    assert _raises(plc.check, lambda z: z + np.random.normal(0, 1, z.shape), d)   # not deterministic
    assert _raises(plc.check, f, d, origins=[49])                         # no later row
    assert _raises(plc.check, f, d, origins=[-1])
    assert _raises(plc.check, f, d, origins=[2.5])
    assert _raises(plc.check, f, d, origins="sometimes")
    assert _raises(plc.check, f, d, origins=0)
    assert _raises(plc.check, f, d, draws=0)
    assert _raises(plc.check, f, d, delays=[1])                           # one per column
    assert _raises(plc.check, f, d, delays=[0, -2])
    assert _raises(plc.check, f, d, delays={"y": 1})                      # names need a DataFrame
    assert _raises(plc.check, f, np.where(np.isnan(d), 0, d), origins="gaps")   # no gaps to target
    assert _raises(plc.check, f, np.array([["a", "b"]] * 5))
    assert _raises(plc.as_of, f, d, rows=[60])


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print("ok  ", t.__name__)
        except Exception as e:                                          # noqa: BLE001
            failed += 1
            print("FAIL", t.__name__, repr(e)[:300])
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
