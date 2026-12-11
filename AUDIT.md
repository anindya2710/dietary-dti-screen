# Audit log

Three rounds of adversarial review were run against this repository, each aimed at
falsifying its claims rather than confirming them. This file is the full record: what
each round found, what changed, and where the regression test lives. The
[README summary](../README.md#a-note-on-how-these-conclusions-were-checked) is the short
version.

None of the findings below changed a conclusion. They are recorded rather than quietly
patched, because a repository whose headline result is a null result has to be auditable
to be worth anything.

---

## Round 1 — the code

The first round correctly identified (a) the sample-size problem in
[§3](../README.md#3-against-an-mw-only-baseline-two-of-three-aucs-vanish) and (b) a genuine mathematical error. An
earlier version asserted that aggregating in pKd space was "equivalent" to DeepPurpose's
nM-space aggregation. It is not — see [§5](../README.md#5-the-ranking-depends-on-an-undocumented-deeppurpose-flag) and
`screen.aggregate_pkd`. Both are fixed. The claim about BindingDB in
[§4](../README.md#4-the-decoys-are-over-predicted-and-the-actives-are-not) was also withdrawn as a
result.

Fixing (b) is what surfaced §5: once both aggregation branches were implemented, running
the benchmark under each showed that two of three targets cross the uncorrected
significance line depending on which one is used. That was not visible before the audit,
and it is the single most important caveat in this repository.

## Round 2 — control matching

The second round found a latent defect in the control matching itself. The
pipeline identifies a user's compound as a control by canonical SMILES, but the benchmark
selected controls by *name* — so a library listing caffeine as, say,
"1,3,7-trimethylxanthine" would have it flagged as a control and then silently excluded
from the AUC, costing one of four ADORA2A actives with no warning. It did not affect the
results here, because the bundled library happens to use matching names. Control matching
is now keyed on structure throughout (`controls.role_series`), with regression tests in
`tests/test_control_matching.py`.

## Round 3 — the published artifacts

A third round, in November 2026, audited the repository as published rather than the
code alone, and found eight defects. None of them changes a conclusion. What they have
in common is a gap between what the repository claims and what it actually does.

Three were in the committed artifacts. Firstly, `results/control_benchmark.csv` still
carried the pre-audit verdicts, so the committed file described CB1's ranking as having
"signal" while `interpret_benchmark` and `tests/test_screen.py` both say the opposite.
That verdict is a function of the AUC, the exact p and the two group sizes, all of which
were already in the file, so it was recomputed from them rather than re-run. Secondly, the
README's [§2](../README.md#2-molecular-size-explains-part-of-the-score-and-most-of-it-inside-the-control-set)
controls-only correlations came from no code path at all: `size_correlation()`
only measured across all 72 molecules. It now takes `controls_only`, as
`cross_target_correlation()` already did, and implementing it immediately showed why
that mattered. Two of the three numbers reproduced exactly; ADORA2A's was 0.755 in the
table and is 0.751 when computed, so it had been mistranscribed. The correction does
not change the section's point, which is that size correlates more strongly inside the
control set than across the library, but it is the sort of error that only a committed
code path can catch. Thirdly, only one of the three per-target prediction CSVs had been
committed, so `dti-screen analyze --indir results` failed outright and none of the
diagnostics in `results/` could be re-derived from the repository. All three are now
committed, along with `all_targets_predictions.csv`; the files are about 30 KB together.
Re-running `analyze` over them reproduced every other committed diagnostic unchanged.

Two were in the Colab notebook, which could not have worked. Fourthly, `pip install
git+...` resolves `pyproject.toml`, not `requirements.txt`, so `descriptastorus` was
never installed and the screen failed with an `ImportError` several cells later, after
the restart. The notebook's own text said it was being installed. It now is. Fifthly,
that notebook still presented the pre-audit "AUC >= 0.8 means signal" table and never
ran `analyze`, the step the README calls mandatory. Both are fixed, and the magnitude
table in the README and in `benchmark.py` is now labelled as a description of magnitude rather
than as a verdict.

Three were in the code and its tests. Sixthly, per-model columns were selected with
`endswith("bindingdb")`, which matches nothing on the Davis or KIBA checkpoints the
configuration allows, so diagnostic 5 would have disappeared from the report without a
warning. Seventhly, `run_analysis` never passed the run's own aggregation to that
diagnostic, so a `max_effect` run was reported at rho 0.51–0.65 when the two spaces in
fact agree exactly. Eighthly, the test in `TestVerdictRespectsResolution` claimed to
check that a one-pair delta is called indistinguishable, but its fixture produced a
delta of zero and it never asserted on the verdict at all. All three now have regression
tests, at the end of `tests/test_crosstarget.py` and in `tests/test_statistics.py`.

The first two rounds audited the code. This one audited what a reader meets first: the
committed CSVs, the numbers quoted in the README, and the notebook. Those can be wrong
while the code is right, and here they were.

---

## Current state

Every table in the README is re-derivable from the committed CSVs in
[`results/`](../results/):

```bash
dti-screen analyze --indir results            # pkd space (default)
dti-screen analyze --indir results --space nm # the other aggregation branch
```

Both aggregation spaces are committed (`results/` and `results/nm_space/`), so §3 and §5
can be checked without installing torch or downloading a checkpoint.
