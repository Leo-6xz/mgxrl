# mgxrl: resilient consensus secondary control of islanded microgrids

Models, scripts, and results for studying false data injection on distributed
secondary control of inverter-based microgrids, and for testing defenses.

**Current study (version 2).** What does a corrupted neighbor do to frequency,
bus voltage, power sharing, inverter loading, and losses, and what does the
defense itself cost when there is no attack? Two test systems are used: the
islanded IEEE 33-bus feeder with six unequal grid-forming inverters, and a
full-order 380 V microgrid with eight inverters.

**Method.** Bounded-influence consensus: every neighbor difference in the
secondary controller is limited to a calibrated value. No link is ever cut, and
the controller is unchanged while the differences stay within the limits.

**Paper.** E. E. Ogar and S. Chaitusaney, *Bounded-influence consensus for
frequency, voltage, and power-sharing resilience of islanded microgrids under
false data injection* (manuscript, 2026).

**Archive.** doi:[10.5281/zenodo.24134204](https://doi.org/10.5281/zenodo.24134204)
(concept DOI, always resolves to the latest version).

**Earlier study (versions 1.0 and 1.1).** Source-level trust weighting, W-MSR,
and a learned policy on a ten-unit reduced-order model. Its documentation is in
[`docs/README_v1.1.md`](docs/README_v1.1.md); its code and results are unchanged.
Three of its statements are corrected by the current study, see `FINDINGS.md`,
Part III.

## Main results

Islanded 33-bus feeder, ring communication, 20 randomized operating days per
class, means. Full tables are in `results/feeder/`.

| Class | Peak frequency deviation (mHz): none / W-MSR / proposed | Time outside ±5 % (s) | Highest loading (pu) | Final sharing spread (pu) |
|---|---|---|---|---|
| Attack-free | 2.0 / 2.0 / 2.0 | 0.0 / 0.0 / 0.0 | 0.71 / 0.94 / 0.71 | 0.002 / 0.553 / 0.002 |
| Frequency bias | 108.5 / 3.8 / 3.9 | 0.0 / 0.0 / 0.0 | 0.86 / 0.97 / 0.72 | 0.427 / 0.599 / 0.010 |
| Voltage bias | 5.9 / 2.1 / 2.1 | 23.4 / 0.0 / 0.0 | 0.74 / 0.94 / 0.72 | 0.002 / 0.554 / 0.002 |
| Combined bias | 108.5 / 3.8 / 3.9 | 27.6 / 0.1 / 0.0 | 0.86 / 0.97 / 0.72 | 0.427 / 0.598 / 0.010 |
| Ramp | 533.4 / 2.5 / 3.9 | 11.1 / 0.0 / 0.0 | 1.65 / 0.97 / 0.72 | 2.067 / 0.598 / 0.010 |
| Sinusoid | 91.2 / 8.4 / 3.0 | 16.5 / 0.0 / 0.0 | 0.87 / 0.87 / 0.72 | 0.225 / 0.365 / 0.009 |
| Coordinated | 129.8 / 5.3 / 4.5 | 27.6 / 1.3 / 0.0 | 0.84 / 1.03 / 0.72 | 0.385 / 0.693 / 0.013 |
| Frozen value | 2.2 / 2.0 / 2.2 | 0.0 / 0.0 / 0.0 | 0.71 / 0.87 / 0.71 | 0.005 / 0.407 / 0.005 |

* Without an attack, W-MSR on a ring lets clock errors of ±20 ppm accumulate
  into a power-sharing error; inverters exceed their rating on 6 of 20 days.
* On a 3-connected graph W-MSR works well. The problem is specific to sparse
  graphs.
* On a ring the proposed method tolerates one attacked source or an adjacent
  pair. Opposite sources, or an attack combined with the loss of a unit, need a
  graph with vertex connectivity of at least three.

## Reproduce

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest -q
python scripts\32_threshold_design.py
python scripts\31_feeder_figures.py
python scripts\30_feeder_study.py --part stats
```

`31_feeder_figures.py` redraws all figures from the archived results in about a
minute. `30_feeder_study.py --part all` repeats every experiment. Runs already
present in a CSV file are skipped, so delete the file first to repeat them.

A C compiler (gcc or clang) is optional for the 33-bus model, which falls back
to a slower NumPy version with the same results, and required for the 380 V
model. With a compiler and two cores the complete study takes about two hours.

| Part | Content |
|---|---|
| `calib` | influence limits from 20 attack-free days |
| `traces` | time responses |
| `stats` | eight classes, 20 paired days, four schemes |
| `critical` | attack size at which operating limits are violated |
| `clock` | clock tolerance from 0 to 50 ppm |
| `graphs`, `trips` | communication graphs, loss of a unit |
| `near`, `aware`, `frozen` | biases near the limit, informed adversary, frozen value |
| `ablation`, `margin` | limiting against rejection, calibration margin |
| `comms` | delay and packet loss |
| `modes` | small-signal modes of the complete model |
| `lv` | 380 V system |

## Layout of the current study

```
src/mgxrl/feeder/feeder33.py    33-bus feeder, inverters, secondary control
src/mgxrl/feeder/defense.py     attacks and defenses
src/mgxrl/feeder/lv380.py       380 V system
scripts/30_feeder_study.py      experiments
scripts/31_feeder_figures.py    figures
scripts/32_threshold_design.py  limits required by the cut condition
results/feeder/                 all result tables
tests/test_feeder33.py          model checks
```

## License and citation

Code: Apache-2.0 (`LICENSE`). Result tables: CC BY 4.0. Figures are not distributed here. See
`CITATION.cff`.
