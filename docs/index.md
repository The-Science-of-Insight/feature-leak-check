# feature-leak-check

[![CI](https://github.com/The-Science-of-Insight/feature-leak-check/actions/workflows/ci.yml/badge.svg)](https://github.com/The-Science-of-Insight/feature-leak-check/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/soi-feature-leak-check.svg)](https://pypi.org/project/soi-feature-leak-check/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/The-Science-of-Insight/feature-leak-check/blob/main/LICENSE)
![Status](https://img.shields.io/badge/status-prototype%2C%20simulation--tested-orange)

**In simulation, a future-replacement check caught row-wide leaks, not externally prepared ones.**

pit_leak_check is a Python tool: a team gives it its own feature function and time-ordered data, and it reports which features read data from after the prediction time and how far ahead. It has been tested only in simulation; use it before trusting a backtest, declaring delays for columns such as labels; a clean result does not prove there is no leak.

In its case study, and in the docstring below, this tool is called `pit_leak_check`. Import it as `feature_leak_check`.

A product of [The Science of Insight](https://github.com/The-Science-of-Insight). It came out of a published
Data science methods case study (2026-12-11): [overview](https://insight.agenticstandardmodel.ai/datascience/2026-12-11/case/) · [paper](https://insight.agenticstandardmodel.ai/datascience/2026-12-11/case/paper/) ·
[software](https://insight.agenticstandardmodel.ai/datascience/2026-12-11/case/software/) · [knowledge graph](https://insight.agenticstandardmodel.ai/datascience/2026-12-11/case/graph/).

## Install

```bash
pip install soi-feature-leak-check
```

numpy is the only dependency (pandas optional). Python 3.10 or newer.

## Use

```python
import feature_leak_check
```

```bash
feature-leak-check --help          # or: python -m feature_leak_check --help
```

| Function |
|---|
| `gap_origins(d, lo=0, hi=None)` |
| `check(pipeline, data, origins="all", draws=1, delays=None, atol=1e-9, rtol=1e-9, max_lookahead=24, lookahead=True, seed=0, rng=None)` |
| `as_of(pipeline, data, rows, delays=None)` |

## Worked example

[docs/examples/walkthrough.ipynb](examples/walkthrough.ipynb) applies the tool to data outside its case study, step by step, with outputs.

## When to trust it

Every result from this tool is scoped to the case study's simulation. The docstring below, copied verbatim from the reviewed code, says when to trust it and when not to.

```text
pit_leak_check 0.1.0: a future-replacement check for time-indexed feature pipelines.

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
```

## Tests

The tests re-run the case study's simulation and check every number matches the published results exactly
(same seed, same code hash), check the tool's functions agree with the investigation's, and check bad input is
refused. CI builds the wheel, installs it and tests the installed package on Python 3.10 to 3.13.

```bash
pip install -e ".[test]"
pytest                 # everything
pytest -m "not slow"   # skip the full simulation re-run
```

## Benchmarks

```bash
python benchmarks/bench.py
```

## Documentation

[https://the-science-of-insight.github.io/feature-leak-check/](https://the-science-of-insight.github.io/feature-leak-check/) (built from `docs/` with `mkdocs serve`).

## Releases

Tag `vX.Y.Z` matching the version in `pyproject.toml`; the release workflow tests the wheel and publishes it
to PyPI with trusted publishing.

## License

Apache 2.0. Copyright The Science of Insight.
