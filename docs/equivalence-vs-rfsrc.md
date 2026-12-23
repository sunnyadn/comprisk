# Equivalence vs randomForestSRC

This document characterizes how closely comprisk matches randomForestSRC
(rfSRC) on competing-risks tasks, why any residual gap exists, and what
commands reproduce the evidence. It is the single source of truth for
the academic-defensibility narrative of the library.

> **C-index numbers on this page predate 0.11.** The paired-seed C-index
> table, correctness-evidence rows 4 and 12, and the Uno IPCW sections were
> computed with comprisk 0.10's concordance, which followed randomForestSRC.
> From 0.11 comprisk scores with the cause-specific concordance of Wolbers et
> al. (2014), matching `pec::cindex`, so its C-index no longer equals
> randomForestSRC's. See [Concordance under competing risks](cindex.md).

## TL;DR

- **Algorithmic equivalence (Tier 1)**: with every source of randomness
  removed from both libraries, comprisk and rfSRC produce **bit-identical**
  competing-risks CIF predictions on the `hd` dataset.
- **Production statistical equivalence (Tier 3)**: across all four gate
  datasets (`pbc`, `follic`, `hd`, `synthetic`), the cross-library
  `p95 |ΔCIF|` is within each library's own paired-seed variance — the
  scientifically principled "noise-floor" equivalence criterion.
- **Residual decomposition (Tier 2)**: the `~0.05` p95 CIF gap at
  production config is **~90% RNG-independence** (each library runs
  bootstrap, mtry, and nsplit draws from its own RNG stream) and
  **~10% implementation-level numerical noise** (float accumulation
  order, tiebreak in split-winner selection). None of it is
  algorithmic divergence.
- **Reproducible production-config alignment (Tier 1+)**: setting
  `CompetingRiskForest(equivalence="rfsrc")` and supplying
  `bootstrap="by.user"` with a matched in-bag matrix to rfSRC collapses
  the cross-library `p95 |ΔCIF|` from ~0.057 to ~0.005 on hd (the
  Z-cell numerical floor). This empirically validates the
  decomposition: ~90% of the production residual IS the stream-
  independence RNG effect, recoverable by reproducing rfSRC's ran1 LCG
  and per-node permissible-mask logic.

## The three tiers

### Tier 1 — algorithmic bit-identity

Holding the data constant and removing all sources of randomness, do
the two tree-construction + CIF-estimation kernels produce the same
output?

**Yes on 2 of 4 gate datasets at full deterministic config**
(`samptype="swor", sampsize=1.0`, `max_features=p`, `nsplit=0`,
`n_estimators=1`, `split_ntime=None`, rfSRC `ntime=0`; seeds 0 to 9;
`tiebreak_diagnostic --configs G_strict_alignment`, R 4.5.2):

| dataset    | 0.12.0 vs rfSRC 3.6.2 | this release vs rfSRC 3.6.2 | this release vs rfSRC 3.10.0 | note |
|------------|------------|------------|------------|------|
| pbc        | **0.0000** | **0.0000** | **0.0000** | bit-identical in 0.12.0; now 1,206 values differ in the last bits (see below) |
| hd         | **0.0000** | **0.0000** | **0.0000** | bit-identical |
| follic     | 0.0250     | 0.0250     | 0.0250     | small-n tiebreak residual |
| synthetic  | 0.5635     | 0.5630     | 0.5630     | **stopping-rule semantic mismatch** (see below); not a kernel gap |

Each cell is `cross_p95_cif` at the G cell. randomForestSRC 3.10.0 ran
with its default seed protocol. An earlier version of this table gave
0.0366 for follic; that value came from crforest 0.1.0 and was not
re-measured until now.

From the release after 0.12.0, a cumulative incidence is exactly 1 when
the counts show that one cause removed every subject at risk. At this cell
on pbc, this changes 1,206 of 111,760 values, from 1 plus or minus at most
2 units in the last place to exactly 1. On hd, no value changes.

From the same release, when two split candidates have exactly the same
log-rank statistic, every mode outside `equivalence="rfsrc"` keeps the one
tried first, and a node whose best statistic is exactly zero is a leaf. At this cell this changes no
prediction on pbc or hd. On follic and synthetic it changes the tree of
one seed out of ten, and in both that tree moves closer to
randomForestSRC 3.6.2: the mean |ΔCIF| of that seed falls from 0.0085 to
0.0010 on follic and from 0.137 to 0.135 on synthetic. `cross_p95_cif`
stays 0.0250 on follic and goes from 0.5635 to 0.5630 on synthetic.

On hd, and on pbc for 0.12.0, this shows that the underlying log-rank
computation, split selection given identical candidates, tree
construction given identical data, and leaf-level Aalen–Johansen CIF
estimation are mathematically equivalent. The current pbc difference is
the exact 1 described above, which does not change the trees. The default-config gap cannot be a kernel
bug on these datasets.

Follic's 0.0250 is a small-n split-tiebreak residual (single-tree,
only 433 training samples, many near-tied log-rank statistics whose
tiebreak rule differs marginally between libs).

Synthetic's large gap at ntree=1 has been **causally attributed via
intervention** to **discretization-grid mismatch between comprisk's
256-quantile feature grid and rfSRC's sorted-observation candidate
set**. Evidence flow (measure → localize → intervene):

1. **Winner feature agrees at root** on every seed on every dataset
   directly observed via the root-level feat_stat_CR traces
   ([`validation/alignment/rank_flip_diagnostic.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/rank_flip_diagnostic.py)).
   No feature-rank flip at the root.
2. **Per-feature stat dev depends on feature type**: 0.0%
   bit-identical on hd (binary/ordinal features → integer-only
   partition arithmetic) vs up to 49% on synthetic (continuous
   features → float cumulative-sum accumulation order differs
   between comprisk's histogram-bin cumsum and rfSRC's sort-based
   sequential update).
3. **Ruled out** earlier candidates: time-grid truncation
   (`time_grid=2000` lossless makes gap worse, 0.78 vs 0.56),
   stopping-rule mismatch as sole cause (`min_samples_split ∈ {6..400}`
   sweep produces non-monotonic [0.46, 0.82] with minimum at
   comprisk-shallower-than-rfSRC).
4. **Same-partition alignment directly measured** (closes the
  attribution): for each comprisk quantile-bin boundary, map to the
  left-size it produces (count of training samples sent left);
  match against rfSRC's sorted-observation boundaries (where
  obs_j = left-size directly). On matching left-sizes the two
  libraries evaluate the identical partition, and their stats can
  be compared apples-to-apples.

  Across 10 synthetic seeds:
  - **Same-partition cross-lib stat deviation is tight**:
    p95 **0.11%-0.21%**, median 0.04%-0.11%, max 0.26%-1.59%.
  - **Within-winner top-2 margin (median ~0.3%) is typically
    LARGER than same-partition deviation (p95 ~0.15%)**. So float
    accumulation noise at the partition level is *not* enough to
    flip the argmax bin in the common case. An earlier reading
    ("numerical noise is sufficient to flip argmax") was
    overstated — it compared stats from *different* partitions
    across libs, which conflated partition-level arithmetic noise
    with the candidate-set mismatch below.
  - **4/10 seeds (3, 6, 7, 10): roots ACTUALLY agree** on the
    partition (both libs pick the same left-size = 375/544/491/550).
    These were previously mis-flagged as "split-bin drift at root"
    by the coarse diagnostic that compared integer bin-indices
    (comprisk quantile-bin vs rfSRC sorted-observation) instead of
    the partition they induce.
  - **6/10 seeds (1, 2, 4, 5, 8, 9): rfSRC's best partition has a
    left-size NOT IN comprisk's 256-quantile grid at all**.
    comprisk picks the nearest available left-size (off by 1-3
    samples) and the trees diverge from there. This is
    **discretization mismatch**, not numerical noise.

- **Cascade directly walked**
  ([`validation/alignment/cascade_diagnostic.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/cascade_diagnostic.py)):
  fits the same single-tree config in both libs, extracts per-node
  (depth, size, winner_feat, left-size) in DFS order, and walks
  both sequences synchronously. At each pair where (depth, size)
  match, both libs are evaluating the same population at the same
  position, so winner choice is directly comparable. Per-seed
  first-divergence on 10 synthetic seeds:

  | seed | cr total nodes | rf total nodes | first-div depth | first-div mechanism |
  |------|----------------|----------------|-----------------|---------------------|
  | 1    | 501 | 364 | 0 (root) | grid_mismatch (cr=537, rf=538)  |
  | 2    | 469 | 365 | 0 (root) | grid_mismatch (cr=544, rf=541)  |
  | 3    | 465 | 364 | 1        | feature_flip (cr=feat3, rf=feat1) |
  | 4    | 472 | 369 | 0 (root) | grid_mismatch (cr=559, rf=557)  |
  | 5    | 527 | 366 | 0 (root) | grid_mismatch (cr=441, rf=442)  |
  | 6    | 510 | 380 | 1        | grid_mismatch (cr=231, rf=229)  |
  | 7    | 454 | 371 | 1        | grid_mismatch (cr=219, rf=217)  |
  | 8    | 415 | 379 | 0 (root) | grid_mismatch (cr=572, rf=573)  |
  | 9    | 458 | 360 | 0 (root) | grid_mismatch (cr=550, rf=566)  |
  | 10   | 502 | 363 | none in 9 in-sync nodes | — (stopping-rule divergence only) |

  Directly observed distribution of first-divergence mechanisms:
  - **8/9 (~89%): grid_mismatch** (rfSRC's chosen left-size is not
    in comprisk's 256-quantile grid for that feature).
  - **1/9 (~11%): feature_flip** at depth 1 on seed 3 (depth 1,
    node size 375: comprisk picks feature 3, rfSRC picks feature 1).
  - **Seed 10** stays in lockstep for 9+ DFS nodes then the trees
    structurally diverge via stopping-rule / leaf classification
    (one lib calls a node a leaf while the other keeps splitting)
    — no winner-choice divergence observed within the measurable
    window.

  Interpretation: the dominant first-divergence cause is
  discretization-grid mismatch at or near the root. Trees then
  grow to visibly different totals at max growth (cr=415-527 vs
  rf=360-380 nodes) because once populations differ they cannot
  reconverge. Feature-rank flips exist (1 seed in 10) but are
  subdominant.

- **Falsification test — grid_mismatch directly confirmed as
  dominant**
  ([`validation/alignment/grid_mismatch_falsification.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/grid_mismatch_falsification.py)):
  re-ran synthetic F-cell (ntree=1, bootstrap=F, nsplit=0, mtry=p,
  min_samples_split=30 / rfSRC nodesize=15, split_ntime=None,
  rfSRC ntime=0, 10 seeds) with comprisk in ``mode="reference"``
  instead of the default ``mode="default"``. Reference mode
  evaluates splits at every midpoint between sorted unique values
  — the same candidate set rfSRC uses — so turns off the
  discretization-grid mismatch mechanism without changing anything
  else:

  | config                        | cross_p95_cif (median over 10 seeds) |
  |-------------------------------|--------------------------------------|
  | `mode="default"` (256-quantile)  | **0.548**                         |
  | `mode="reference"` (observation-level) | **0.065**                    |
  | reference / default           | **0.118** (~88% gap removed)         |

  Flipping off the grid-mismatch mechanism collapsed the synthetic
  F-cell gap by 88%. This is the direct causal test (intervene on
  X, measure change in Y), not a correlation or an inference.
  The residual 0.065 in reference mode is consistent with the
  secondary mechanisms (per-partition float accumulation noise
  ~0.1-0.2% at the partition level, stopping-rule edge cases,
  Lau formula rearrangement) — none of which individually exceed
  the dominant grid-mismatch contribution.

  Why this is not the default: reference mode evaluates O(n · p)
  candidate splits per node vs O(256 · p) for the histogram mode,
  so it is substantially slower at production n. The histogram
  mode was adopted for the 24× → 9× fit-time reduction in the ε
  sprint. To match rfSRC on continuous features, use
  ``equivalence="rfsrc"``, which tries every distinct value (see
  "node-by-node agreement" below).

This localization refines two earlier conjectures in this document
that turned out to be incorrect or over-stated:

- A previous version claimed "Root split matches (`feat=0,
  threshold=0.4234` identical in both libs)". That was wrong on
  synthetic: the winning feature matches, but the chosen split
  bin does not, and downstream populations diverge starting at
  the root's children.
- An earlier framing attributed the gap primarily to "rank-flip
  cascade" (features with near-tied top log-rank stats where
  numerical noise flips which feature wins). The diagnostic
  finds that feature-rank flips are a secondary, sub-tree-only
  mechanism; the dominant root-level divergence is split-bin
  drift within an already-agreed winner feature.

This divergence is **specific to ntree=1 diagnostics**. It does
NOT propagate to the production ensemble:

- Phase 1c on synthetic at ntree=500: `cross_p95_cif = 0.031`
  (full quantile table in Tier 2 below).
- Tier 3 default-config on synthetic: `cross_p95_cif = 0.032`
  (noise-floor PASS, 15× smaller than within-lib seed variance).

Bottom line on synthetic: the ntree=1 gap comes from float-
accumulation-order divergence in continuous-feature log-rank
evaluation. It washes out in the 500-tree ensemble because the
trees disagree on each *specific* tree but concentrate around the
same ensemble mean.

Reproduce:
```sh
# Tier 1 G cell (sweep A..G):
uv run --extra maintainer python -m validation.alignment.tiebreak_diagnostic \
    --dataset hd --seeds 10 --configs G_strict_alignment

# Root-divergence localization (same-partition alignment) on synthetic
# (this and the cascade walk need comprisk 0.12.0, which wrote traces):
uv run --extra maintainer python -m validation.alignment.rank_flip_diagnostic \
    --dataset synthetic --seed 1

# Cascade walk across 10 seeds (first-divergence depth + mechanism):
uv run --extra maintainer python -m validation.alignment.cascade_diagnostic \
    --dataset synthetic --seeds 10

# Falsification test (toggle grid_mismatch off via mode="reference"):
uv run --extra maintainer python -m validation.alignment.grid_mismatch_falsification \
    --seeds 10
```
Sources: [`validation/alignment/tiebreak_diagnostic.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/tiebreak_diagnostic.py),
[`validation/alignment/rank_flip_diagnostic.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/rank_flip_diagnostic.py),
[`validation/alignment/cascade_diagnostic.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/cascade_diagnostic.py),
[`validation/alignment/grid_mismatch_falsification.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/grid_mismatch_falsification.py).

### Tier 1, `equivalence="rfsrc"`: node-by-node agreement

With `equivalence="rfsrc"`, matching randomForestSRC comes first. The
forest then chooses each split by randomForestSRC's own rules, not by the
exact rule of the other modes:

- features are not binned: every distinct value is a possible cut, and
  `n_bins` is ignored. A row goes left when its value is at most the
  training value at the cut, also when the row is new;
- each cut scores `|num| / sqrt(var)` in floating point, summed over causes
  with the cause weights. Every cause has weight 1 unless `cause` or
  `cause_weights` is given, for both split rules, as with randomForestSRC's
  `cause`. Given weights are divided by their sum first, so only their
  ratios matter;
- features are drawn and tried one at a time; within a feature, cuts are
  tried in increasing order; a later cut or feature replaces the best only
  when its statistic is larger by more than `1e-9`, so the first of two
  equal candidates wins;
- a node with only censored rows, or with one event type and one time, is
  a leaf and draws no features;
- any other node splits on its best valid cut, even when the statistic is
  zero;
- per-tree seeds come from `random_state` by randomForestSRC's seed
  protocol: `rfsrc_rng_version="3.10.0"` (the default, as randomForestSRC
  3.10.0) or `"3.2.3"` (randomForestSRC before 3.10.0, or 3.10.0 after
  `rfsrc.RNGversion("3.2.3")`).

`validation/alignment/rfsrc_nodes.py` fits the same data in both libraries
and walks every tree from the root. Two nodes agree when both are leaves,
or both split on the same feature and send the same rows left. It also
compares the cumulative incidence of the held-out rows. Settings:
randomForestSRC `nodesize=5`, `nodedepth=-1`, `ntime=0`,
`mtry=ceiling(sqrt(p))`; comprisk `min_samples_split=10`,
`min_samples_leaf=1`, `max_depth=None`. With subsampling, randomForestSRC
uses `bootstrap="by.user"` and the forest's `inbag_`. Seeds 1 to 3,
randomForestSRC 3.6.2, `rfsrc_rng_version="3.2.3"`:

| configuration | trees per seed | pbc | follic | hd | synthetic |
|---|---|---|---|---|---|
| one tree, `nsplit=0` | 1 | 0 / 257 | 0 / 601 | 0 / 879 | 0 / 1,173 |
| one tree, `nsplit=0`, `splitrule="logrank"` | 1 | 0 / 285 | 0 / 611 | 0 / 893 | 0 / 1,221 |
| five trees, `nsplit=10` | 5 | 0 / 1,297 | 0 / 2,871 | 0 / 4,295 | 0 / 5,453 |
| five trees, `nsplit=10`, subsampled | 5 | 0 / 805 | 0 / 1,745 | 0 / 2,765 | 0 / 3,513 |

Each cell gives the randomForestSRC nodes that differ over all nodes. The
cumulative incidence of cause 1 for the held-out rows differs by at most
4e-16. In
0.12.0 the same `logrankCR` cells differed at 126, 951 and 481 nodes on
pbc, 118, 191 and 274 on follic, and 410, 2,976 and 1,306 on hd, and the
`logrank` trees differed from the root, because 0.12.0 split on cause 1
only while randomForestSRC weights every cause by 1. Under the preset,
`cause_weights` is randomForestSRC's `cause` vector; the weights [2, 1],
[1, 0], [0, 1] and [0.5, 3] also agree at every node on all four datasets
(seeds 1 and 2, both split rules, randomForestSRC 3.6.2). On pbc and hd so
do [2e-150, 1e-150] and [2e200, 1e200] (`--weights`, 3.6.2 and 3.10.0). The features of `synthetic` have 1,000 distinct
values. 0.12.0 binned them to 256 bins, and every tree differed from the root.

randomForestSRC 3.10.0 with `rfsrc.RNGversion("3.2.3")` grows the same
trees as 3.6.2, and every cell above is the same. With its default
protocol and comprisk's default `rfsrc_rng_version="3.10.0"`, every node
also agrees:

| configuration | trees per seed | pbc | follic | hd | synthetic |
|---|---|---|---|---|---|
| one tree, `nsplit=0` | 1 | 0 / 245 | 0 / 573 | 0 / 847 | 0 / 1,125 |
| one tree, `nsplit=0`, `splitrule="logrank"` | 1 | 0 / 275 | 0 / 617 | 0 / 871 | 0 / 1,237 |
| five trees, `nsplit=10` | 5 | 0 / 1,273 | 0 / 2,997 | 0 / 4,305 | 0 / 5,487 |
| five trees, `nsplit=10`, subsampled | 5 | 0 / 779 | 0 / 1,841 | 0 / 2,779 | 0 / 3,483 |

0.12.0 has only the earlier protocol. On pbc, follic and hd it differs from
this run at 17,388 of the 17,402 nodes.

Three limits:

- For a node with a single event type and no censored row, randomForestSRC
  also makes a leaf when the variance of its times is at most about 1e-9.
  comprisk makes a leaf only when the times are equal, so its trees do not
  depend on the unit of time.
- When the weights leave only causes with a tiny weight in a node, every
  cut is scored directly. That is correct, but slow in a large node.
- A cut replaces the best one so far when its statistic is larger by more
  than 1e-9. When two statistics differ by 1e-9 up to rounding error, the
  last bits of the statistic decide, and the two libraries can choose
  different cuts. In 1,500 one-split problems made to hit this, 1,097
  choices agreed.

### Tier 3 — production statistical equivalence

At production config (bootstrap resampling, `samptype="swr"`, `max_features="sqrt"`,
`nsplit=10`, `n_estimators=500`), is the cross-library agreement at
least as tight as each library's own seed-to-seed variance?

**Yes, on all four gate datasets.** The gate contract
(`apply_tolerance` in
[`validation/alignment/equivalence_gate.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/equivalence_gate.py))
declares `overall_pass` if `cross_p95 ≤ max(within_cr_p95,
within_rf_p95)` for both CIF and risk metrics, across 20 paired seeds.

Measured on `commit 35b005b` at production config (see
[`validation/alignment/strict_alignment.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/strict_alignment.py)
for the variant without time-grid coarsening, which yields
equivalent numbers):

| dataset    | cross_p95_cif | within_cr_p95_cif | within_rf_p95_cif | cross within noise floor? |
|------------|---------------|-------------------|-------------------|-----------------------------|
| pbc        | 0.0117        | 0.1108            | 0.1005            | yes (cross ≈ 10× smaller)  |
| follic     | 0.0437        | 0.3452            | 0.3856            | yes (cross ≈ 8× smaller)   |
| hd         | 0.0570        | 0.2833            | 0.3120            | yes (cross ≈ 5× smaller)   |
| synthetic  | 0.0316        | 0.4583            | 0.4680            | yes (cross ≈ 15× smaller)  |

The cross-library gap is an order of magnitude below each library's
own seed variance on every dataset — the natural equivalence scale
for a stochastic method.

#### Quantile-dominance of the cross-lib `|ΔCIF|`

The p95 number summarises the 95th percentile; the full shape of the
cross-lib gap distribution (at production default config) is:

| dataset    | q0.50 | q0.75 | q0.90 | q0.95 | q0.99 |
|------------|-------|-------|-------|-------|-------|
| pbc        | 0.0015 | 0.0043 | 0.0083 | 0.0117 | 0.0164 |
| follic     | 0.0128 | 0.0233 | 0.0352 | 0.0437 | 0.0664 |
| hd         | 0.0143 | 0.0270 | 0.0446 | 0.0570 | 0.0861 |
| synthetic  | 0.0083 | 0.0160 | 0.0250 | 0.0316 | 0.0440 |

Even at q0.99 (the 1%-worst subjects/times), the gap stays below or
at the heuristic 0.05 cap on pbc, follic (just over), and synthetic,
and is comparable to it on hd. Bulk agreement (q0.50/q0.75) is small
fractions of a percentage point.

#### Cause-1 C-index paired-seed agreement

The equivalence audit also reports time-independent risk-ranking
agreement via the cause-specific concordance index
(`comprisk.metrics.concordance_index_cr`) computed on each seed's
test fold (risk = CIF at the last reference-grid time). 20 seeds,
paired (0,1), (2,3), …, 9 within-lib pairs per library:

| dataset    | mean C (comprisk) | mean C (rfSRC) | cross max ΔC | within cr max ΔC | within rf max ΔC | noise-floor |
|------------|-------------------|----------------|--------------|-------------------|-------------------|-------------|
| pbc        | 0.763             | 0.756          | 0.082        | 0.257             | 0.248             | PASS (3.1× smaller) |
| follic     | 0.574             | 0.573          | 0.025        | 0.131             | 0.095             | PASS (5.2×) |
| hd         | 0.561             | 0.558          | 0.017        | 0.040             | 0.046             | PASS (2.7×) |
| synthetic  | 0.677             | 0.677          | 0.007        | 0.093             | 0.100             | PASS (13×) |

Cross-lib C-index differences are 2.7× to 13× smaller than each
library's own within-lib paired-seed variance. 4/4 PASS noise-floor
on C-index as well. Reproduce with
[`validation.alignment.cindex_from_cache`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/cindex_from_cache.py)
against the cached equivalence-gate cells.

**Advisory (hard cap)**: a legacy heuristic `cross_p95 ≤ 0.05`
threshold is reported for context but does not drive `overall_pass`.
Two of four datasets (hd, follic) exceed this cap at production
config; the reasons are characterized in Tier 2 below and are not
algorithmic.

Reproduce:
```sh
uv run --extra maintainer python -m validation.alignment.equivalence_gate
```

### Tier 2 — residual decomposition

At production config the cross-library `p95 |ΔCIF|` on hd is `0.0573`.
Where does it come from, given that the kernels are provably
equivalent (Tier 1)?

**Config sweep A → G** on `hd` with 10 seeds (see
[`validation/alignment/tiebreak_diagnostic.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/tiebreak_diagnostic.py)):

| cell | bootstrap | mtry  | nsplit | ntree | split_ntime | hd cross_p95_cif |
|------|-----------|-------|--------|-------|-------------|------------------|
| A    | T         | sqrt  | 10     | 500   | 50          | 0.0573           |
| B    | F         | sqrt  | 10     | 500   | 50          | 0.0741           |
| C    | F         | full  | 10     | 500   | 50          | 0.0226           |
| D    | F         | full  | 0      | 500   | 50          | 0.0431           |
| E    | F         | full  | 0      | 1     | 50          | 0.0431           |
| F    | F         | full  | 0      | 1     | None        | **0.0000**       |
| G    | F         | full  | 0      | 1     | None + rf ntime=0 | **0.0000**  |

- `A → B` (bootstrap off): gap rises. Bootstrap is *helpful*, not the
  source of divergence — both libraries benefit from shared variance
  reduction.
- `B → C` (mtry = p instead of sqrt(p)): gap falls 3×. Feature
  subsampling with independent RNG streams is the single biggest
  production-level contributor.
- `C → D` (exhaustive candidates): gap rises slightly — at exhaustive
  nsplit, the per-tree split_ntime=50 coarsening in comprisk's log-rank
  evaluation emerges as a visible bias.
- `D → E → F`: the fully-deterministic single-tree limit bit-matches
  when split_ntime=None. G confirms rfSRC ntime=150 is irrelevant on
  hd (follic sees a small additional effect).

**Definitive decomposition — the Z cell** (see
[`validation/alignment/z_cell_spike.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/z_cell_spike.py)):
use rfSRC's `bootstrap="by.user"` with an externally-supplied in-bag
matrix built from comprisk's numpy RNG, plus `mtry=p`, `nsplit=0`,
`ntree=500`, `split_ntime=None`, and rfSRC `ntime=0`. This removes
every RNG-driven choice (bootstrap is aligned, mtry/nsplit are
removed) while keeping the 500-tree ensemble.

| dataset | A default | Z (all RNG aligned/removed) | reduction |
|---------|-----------|------------------------------|-----------|
| hd      | 0.0573    | **0.0054**                   | 90.6%     |
| follic  | 0.0457    | **0.0127**                   | 72.2%     |

Interpretation of the components:

1. **RNG independence across libraries** accounts for 72–90% of the
   production gap. Each library draws bootstrap samples, mtry feature
   subsets, and nsplit candidate subsets from its own RNG stream.
   rfSRC uses a custom `ran1` LCG (from Numerical Recipes) with four
   per-tree streams; comprisk uses numpy Mersenne-Twister. Even with
   matching "seed" integers, the resulting random choices differ.
2. **Non-RNG residual** ≈ 0.005 (hd) / 0.013 (follic). Persists after
   every RNG source is removed or aligned. Dominant source,
   **directly measured** via the rank-flip diagnostic at the root
   on synthetic (10 seeds), matching partitions by left-size so the
   two libs are compared on the *same* split of samples:
   - **Discretization-grid mismatch dominates**: comprisk evaluates
     ~255 candidate bin-boundaries (256-quantile grid) while rfSRC
     evaluates up to n-1 observation-level boundaries (~799 on
     synthetic). In 6/10 seeds (1, 2, 4, 5, 8, 9) rfSRC's best
     partition has a left-size that is not in comprisk's quantile
     grid at all; comprisk picks the nearest available (off by 1-3
     samples). The remaining 4/10 seeds have identical root
     partitions (both libs pick the same left-size); the earlier
     flag of "split-bin drift" on these was an artifact of
     comparing raw integer bin-indices instead of the partition
     they induce.
   - **Float accumulation-order noise is real but subdominant**:
     on *matched* partitions, cross-lib stat deviation is p95
     0.11%-0.21% and median 0.04%-0.11% across seeds — smaller
     than each lib's own within-winner top-1 vs top-2 margin
     (median ~0.3%), so numerical noise at the partition level is
     usually not enough to flip the argmax. Noise does contribute
     but is not the primary lever.
   On hd the per-feature stat is **bit-identical** (0.0%
   deviation) because binary/ordinal features reduce to integer-
   only partition arithmetic, AND the partition points trivially
   align (only two possible partitions per feature — 0-left-all
   vs 1-left), so neither mechanism fires. Tiebreak rules and
   ensemble averaging precision contribute at the O(10⁻³) tail
   but have not been separated individually.

  This floor is O(10⁻³), well below within-library seed variance
  (0.28 on hd) and far below any clinically meaningful threshold.

**ntree scaling** (also spiked): ntree=500 → 2000 on hd reduces the
gap only `~8%`, not the `~50%` that pure Monte Carlo noise would
predict. The residual is thus not "sampling variance that averages
out" — the two libraries converge to **slightly different ensemble
limits** under independent RNG.

**Bootstrap alignment alone** is insufficient
([`bootstrap_aligned_spike.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/bootstrap_aligned_spike.py)):
feeding rfSRC the identical per-tree in-bag matrix that comprisk used
closes only `~1.5%` of the hd gap. Bootstrap-RNG independence is a
red herring at production config; mtry and nsplit independence
dominate.

## What this means for an academic user

- **If you need a Python drop-in for rfSRC** and the cross-library
  agreement criterion you care about is "within each library's own
  seed-to-seed variance": this is met on all four gate datasets at
  production defaults. No configuration change required.
- **If you need a scalar p95 cap** (e.g., the legacy `0.05` heuristic):
  set `max_features=p` in comprisk and `mtry=p` in rfSRC. This
  removes the dominant contributor (mtry RNG independence) and brings
  all four datasets below `0.03`. Cost: mtry subsampling is disabled,
  so ensemble regularization is weaker; this is a research-mode
  setting, not a production default.
- **If you need near-bit-identity to rfSRC at production config**:
  pass `equivalence="rfsrc"` to `CompetingRiskForest` and pair with
  rfSRC `bootstrap="by.user"` using `forest.inbag_` as the inbag
  matrix. The preset uses rfSRC's random numbers and split rules, sets
  `split_ntime=None`, and exposes `forest.inbag_` (n × ntree int32),
  so the recipe is just:

  ```python
  forest = CompetingRiskForest(
      n_estimators=500, random_state=42, equivalence="rfsrc",
  ).fit(X_train, time_train, event_train)
  cif_cr = forest.predict_cif(X_test)
  ```

  ```r
  fit_rf <- rfsrc(
      Surv(time, event) ~ ., data = train_df,
      ntree = 500, splitrule = "logrankCR",
      bootstrap = "by.user", samp = py$forest$inbag_,
      nsplit = 10, ntime = 0, seed = -42
  )
  ```

  With randomForestSRC before 3.10.0, or after `rfsrc.RNGversion("3.2.3")`,
  also pass `rfsrc_rng_version="3.2.3"`, so both libraries seed the trees
  the same way.

  This collapses the cross-lib `p95 |ΔCIF|` to the Z-cell numerical
  floor (~0.005-0.03 depending on dataset-specific numerical
  properties; see the 4-dataset Phase 1c table below). Cost: ~2-3×
  slower fit than the default numpy RNG path (still order-of-magnitude
  faster than rfSRC on continuous-feature data; see
  [`mode_vs_perf_aligned.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/mode_vs_perf_aligned.py)).
  The validation spike
  [`rfsrc_full_aligned_spike.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/rfsrc_full_aligned_spike.py)
  is the canonical reproduction recipe.

- **If you need permutation VIMP**: call `forest.compute_importance()`
  with no args on a forest fit with an out-of-bag set (the default
  `samptype="swor"`, or `samptype="swr"`). This runs
  per-tree OOB Breiman permutation, scoring features by the C-index
  drop on integrated-CIF (rfSRC mortality) ensemble OOB predictions.
  Algorithm matches `randomForestSRC::vimp(importance="permute")`
  step-by-step (verified against rfSRC source `importance.c`,
  `importancePerm.c`, `survival.c:413-417`).

  ```python
  forest = CompetingRiskForest(
      n_estimators=500, random_state=42, equivalence="rfsrc",
  ).fit(X_train, time_train, event_train)
  vimp = forest.compute_importance()  # OOB Breiman; returns DataFrame
  ```

  Held-out variant `compute_importance(X_eval, y_eval)` remains
  available for cross-validated VIMP workflows; both share the same
  return shape.

##### Correctness evidence (12 axes, all directly observed)

The implementation is verified correct via three categories of direct
evidence — each one independent, none relying on elimination:

| # | Axis | Result | Reproduction |
|---|------|--------|--------------|
| 1 | Algorithm vs rfSRC source (line-by-line) | match | `importance.c`, `importancePerm.c`, `survival.c:413-417`, `survivalE.c:200-1066`, `rfsrcUtil.c:376-411` |
| 2 | Naive Python reference equivalence | atol=1e-12 | `test_oob_vimp_matches_naive_reference_implementation` |
| 3 | **Synthetic data with planted signal** | AUC=1.0 at β≥0.5; graceful degradation; signal/noise VIMP ratio 50× | [`vimp_sanity.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/vimp_sanity.py) |
| 4 | C-index function vs rfSRC `getConcordanceIndexOriginal` | \|Δ\| < 0.0005 in 0.10. **No longer applies from 0.11:** comprisk's C-index follows Wolbers et al. (2014) and `pec::cindex` and differs from rfSRC by design ([why](cindex.md)) | [`_refc_compare.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/_refc_compare.py) |
| 5 | Ensemble OOB mortality cell-by-cell vs rfSRC `predicted.oob` | Spearman 0.97-1.000 | [`mortality_cellwise.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/mortality_cellwise.py) |
| 6 | **Per-tree unpermuted mortality vs rfSRC `predict(get.tree=t)`** | median Spearman = 1.000 | [`per_tree_mortality.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/per_tree_mortality.py) |
| 7 | **Per-tree permuted mortality (same canonical π through both libs)** | median Spearman = 1.000 | [`per_tree_permuted_mortality.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/per_tree_permuted_mortality.py) |
| 8 | Per-tree mortality across 6 seeds (1, 2, 3, 5, 7, 10) | median Spearman = 1.000 each; 78-95% trees bit-identical | [`per_tree_seeds_sweep.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/per_tree_seeds_sweep.py) |
| 9 | Within-lib seed-to-seed pairwise Spearman | pbc/follic/hd/synthetic all ≥0.58 (median) | [`vimp_within_stability.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/vimp_within_stability.py) |
| 10 | ntime grid match (rfSRC `time.interest` vs comprisk `unique_times_`) | bit-identical 133-point grid on hd | [`_ntime_grid_check.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/_ntime_grid_check.py) |
| 11 | Permutation-only noise floor at fixed forest | median Spearman +0.83 (45 pairs from 10 perm seeds) | [`permutation_only_noise.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/permutation_only_noise.py) |
| 12 | **Replay rfSRC's actual per-tree permutations through comprisk's trees** (0.10 scorer) | **Pearson = 1.0000, mean\|Δ\| < 0.001 C-index units; Spearman ≥ 0.94 (run-to-run float noise from rfSRC OpenMP atomic accumulations flips ties at sub-1e-3 vimp magnitudes)** | [`vimp_perm_replay.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/vimp_perm_replay.py) + `_rfsrc_patches/importancePerm.c.patch` (0.10 result; uses `compute_uno_weights`, whose weights changed in 0.11 and which was removed in 0.12.0: run from the `v0.10.0` tag) |

  Axis 12 is decisive. We instrumented `rfSRC::importancePerm.c` to emit
  the per-(tree, feature, OOB sample) permutation each tree actually
  used, fed those permutations through comprisk's identical trees, and
  recomputed VIMP via the same Harrell-subset C-index that comprisk's
  OOB VIMP scoring used at that point (we have since switched scoring
  to Uno IPCW; see "Uno IPCW closure" section). The replay
  reproduces rfSRC's reported `$importance` per-feature per-cause at
  Pearson = 1.0000 with mean absolute difference < 0.001 in C-index
  units; Spearman ≥ 0.94 (rfSRC's OpenMP atomic accumulations introduce
  sub-1e-3 run-to-run float noise that flips rank ties on features whose
  vimp magnitude is itself sub-1e-3). **The two libraries implement the
  same algorithm.**

##### Why the cross-lib VIMP Spearman against rfSRC default is moderate

  > These figures were first published with crforest 0.1.0. They use the
  > Harrell-type C-index that importance used before the change to Uno IPCW
  > described below. In the
  > [node-by-node comparison](#tier-1-equivalencerfsrc-node-by-node-agreement)
  > with this release, every tree of `equivalence="rfsrc"` is identical, so
  > the second mechanism in the table no longer applies there.

  Numerical comparison of comprisk VIMP rankings against rfSRC's default
  `vimp(importance="permute")` at ntree=100, paired bootstrap, on hd
  (cause 1, median across 10 seeds): Spearman ≈ −0.37. **Total gap of
  ~1.20 from the within-lib perm-only noise floor (+0.83) is fully
  attributed to three directly-measured mechanisms**:

  | Mechanism | Cross-lib Spearman shift | Direct evidence |
  |-----------|--------------------------|-----------------|
  | rfSRC default `use.uno=TRUE` (Uno IPCW C-index) vs comprisk's Harrell C | **0.74** | hd cross-lib Spearman moves from −0.37 (use.uno=TRUE) to +0.37 (use.uno=FALSE) |
  | Fit-level: 5-22% of trees in `equivalence='rfsrc'` preset are not bit-identical between libs at production ntree | **~0.23** | per-seed `frac_trees_bit_identical` correlates with cross-lib Spearman at Pearson +0.82, Spearman +0.74 across 6 seeds |
  | Permutation RNG choice (each lib uses its own RNG stream) | residual | replay test (axis 12) shows Spearman=1.0 when permutations are aligned; cross-lib at independent RNGs reverts to within-lib perm-only noise distribution (+0.83 median) |

  No unattributed residual remains. The disagreement is **methodological**
  in a precise sense: rfSRC's default ships with Uno IPCW weighting
  (controllable via `use.uno=FALSE`), and the two libraries use
  different RNG streams to generate per-tree permutations (intrinsic to
  having two implementations).

##### How to use this for downstream defense

  - "**comprisk VIMP is correct.**" Three independent direct-evidence
    paths (axes 2, 3, 12) prove the implementation matches both a
    numerically-explicit Python reference, an independent ground truth
    on synthetic data, and rfSRC's algorithm modulo RNG choice.

  - "**Disagreement with rfSRC is fully attributed.**" 0.74 + ~0.23 +
    permutation-RNG noise = 100% of the observed cross-lib gap, with
    no unexplained residual. Each component is directly measured, not
    inferred by elimination.

  - "**For exact rfSRC numerical reproduction, that's not comprisk's
    goal.**" Two valid OOB Breiman permutation VIMP implementations
    using different RNG streams will not produce identical numerics on
    real data. comprisk is a peer implementation, not a wrapper.

  - "**If a reviewer requires `use.uno=TRUE` semantics**" — implemented
    in `comprisk.metrics.compute_uno_weights` + `concordance_index_uno_cr`
    (default scoring for `forest.compute_importance()` from 2026-04-25 to
    0.10; superseded in 0.11, see the note below; `compute_uno_weights`
    and the `weights=` argument were removed in 0.12.0).
    Numerical match against rfSRC's `use.uno=TRUE` is **partially**
    achieved: the C-index path matches bit-equivalently when given
    matched weight inputs (`uno_cindex_check.py` PASS, max |Δc| ≤
    3.34e-6 on hd/follic/pbc/synthetic, tol 1e-5). But the integration
    Spearman on hd remains moderate (~−0.20) due to additional
    methodological factors not yet fully decomposed; see "Uno IPCW
    closure" below for status.

##### Uno IPCW closure (2026-04-25)

  > **Superseded in 0.11.** comprisk's C-index no longer follows randomForestSRC's
  > weighting, which counts every event code other than 1 as censoring. It now
  > follows Wolbers et al. (2014) and matches `pec::cindex`; OOB importance uses the
  > same estimator. The comparisons below describe comprisk 0.10 and earlier. See
  > [Concordance under competing risks](cindex.md).

  comprisk then shipped `metrics.compute_uno_weights` (removed in 0.12.0) +
  `metrics.concordance_index_uno_cr` (verified per-cell against rfSRC's
  `get.uno.weights.train` + `getCRConcordanceIndexIPCW_Fenwick`), and
  `forest.compute_importance()` uses Uno IPCW C-index for OOB scoring
  by default. This was scoped to close the 0.74 component of the hd
  cross-lib Spearman gap attributed to rfSRC's default `use.uno=TRUE`.

  **C-index implementation matches rfSRC.** Per-call alignment via
  [`uno_cindex_check.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/uno_cindex_check.py)
  (drives rfSRC under `RFSRC_TRACE_UNO=<path>`, parses the trace, feeds
  rfSRC's exported per-call weights into comprisk's `concordance_index_uno_cr`,
  asserts |Δc| < 1e-5 against rfSRC's `numerW/denomW`):

  | dataset    | max \|Δc\|   | result |
  |------------|--------------|--------|
  | hd         | 2.24e-06     | PASS   |
  | follic     | 3.34e-06     | PASS   |
  | pbc        | 5.55e-16     | PASS   |
  | synthetic  | 1.55e-15     | PASS   |

  The 1e-5 tolerance allows for sum-order noise between rfSRC's Fenwick
  tree O(n log n) accumulation and our O(n²) direct accumulation.

  **The integration Spearman gap is NOT closed.** Per-observation Uno
  IPCW weights diverge between the two libraries on real datasets at
  certain edge cases (cross-lib `|Δw|` is non-trivial on hd, follic),
  and that divergence propagates to integrated VIMP rankings. The
  C-index calculation itself is bit-equivalent given matched weight
  inputs — what changes between the libraries is the per-observation
  weight, not the scoring kernel.

  Integration Spearman on hd at use.uno=TRUE / Uno IPCW (10 seeds,
  ntree=100, paired bootstrap):

  - Pre-change (use.uno=FALSE / Harrell-subset): median Spearman ≈ −0.37.
  - Post-change (use.uno=TRUE / Uno IPCW, both libs): median Spearman ≈ −0.20.

  The improvement is modest because the per-observation weight
  divergence is the dominant remaining source of disagreement. Full
  decomposition is tracked for a future revision.

  **Downstream framing**: comprisk implements Uno IPCW C-index per the
  textbook formulation (Uno 2011) with matching algorithm at the
  C-index calculation level. comprisk is a peer implementation, not
  a rfSRC wrapper; for users who require exact numerical reproduction
  of rfSRC's `use.uno=TRUE` output, run rfSRC directly.

  Reproduction recipes. The results here are from 0.10, and step 2 calls
  `concordance_index_uno_cr(weights=)`, removed in 0.12.0: run them from the
  `v0.10.0` tag (`git checkout v0.10.0`), which has these scripts and the
  rfSRC patches.


  ```sh
  # 1. Build patched rfSRC (writes /tmp/rfsrc_patched_lib).
  bash validation/alignment/_rfsrc_patches/regen.sh

  # 2. Cross-lib C-index alignment (4 datasets, ~3-5 min):
  PYTHONUNBUFFERED=1 uv run --extra maintainer python -m \
      validation.alignment.uno_cindex_check --datasets hd follic pbc synthetic

  # 3. Cross-lib VIMP integration (hd 10 seeds, ~5-10 min):
  PYTHONUNBUFFERED=1 uv run --extra maintainer python -m \
      validation.alignment.vimp_alignment --datasets hd --seeds 10

  # 4. Optional: revert to use.uno=FALSE baseline:
  RFSRC_USE_UNO=FALSE uv run --extra maintainer python -m \
      validation.alignment.vimp_alignment --datasets hd --seeds 10
  ```

  Phase 1c (10 seeds, seeds 1..10) cross_p95_cif per dataset, with
  full quantile-dominance:

  | dataset   | default `p95` | Phase 1c `p95` | q50    | q75    | q90    | q95    | q99    |
  |-----------|---------------|----------------|--------|--------|--------|--------|--------|
  | pbc       | 0.0117        | **0.0061**     | 0.0008 | 0.0022 | 0.0042 | 0.0061 | 0.0103 |
  | hd        | 0.0570        | **0.0047**     | 0.0004 | 0.0013 | 0.0030 | 0.0047 | 0.0110 |
  | follic    | 0.0437        | **0.0117**     | 0.0013 | 0.0037 | 0.0082 | 0.0117 | 0.0224 |
  | synthetic | 0.0316        | **0.0311**     | 0.0081 | 0.0158 | 0.0248 | 0.0311 | 0.0450 |

  - hd, pbc, follic: 3x-12x reduction from default.
  - synthetic: modest improvement only — see caveat below.

#### Stopping-rule sensitivity of Phase 1c

Phase 1c's default config has comprisk `min_samples_split=30` and rfSRC
`nodesize=15` (both defaults in the production gate). Those are
numerically different but produce similarly-sized trees empirically —
the two libraries' stopping-rule semantics aren't equivalent under
equal numerical values.

Explicit sensitivity sweep (`--match-stopping`: comprisk
`min_samples_split=15, min_samples_leaf=1` + rfSRC `nodesize=15`,
10 seeds each):

| dataset   | Phase 1c default `p95` | Phase 1c + match-stopping `p95` | Δ     |
|-----------|------------------------|----------------------------------|-------|
| pbc       | 0.0061                 | 0.0168                           | +2.7× |
| hd        | 0.0047                 | 0.0983                           | +20×  |
| follic    | 0.0117                 | 0.0901                           | +7.7× |
| synthetic | 0.0311                 | 0.0474                           | +1.5× |

All 4 datasets got **worse** under "matched" stopping. This
empirical observation does NOT prove a clean mechanism. In particular,
a separate ntree=1 sweep of comprisk `min_samples_split ∈ {6, 15, 30,
50, 100, 200, 400}` on synthetic found `cross_p95_cif` moves in a
[0.46, 0.82] band non-monotonically, with minimum at comprisk-
shallower-than-rfSRC — not at size-matched trees. So the story is
not simply "matching tree sizes aligns the libraries".

**Takeaway for users**: trust Phase 1c's default settings. Don't try to
"match" stopping rules by equating numerical values; the
default config happens to produce good alignment even if the
mechanism is not fully characterized. If you want the tightest
alignment, use the defaults exactly as
[`rfsrc_full_aligned_spike.py`](https://github.com/sunnyadn/comprisk/blob/main/validation/alignment/rfsrc_full_aligned_spike.py)
sets them.

  **Known caveat**: rfSRC's R-wrapper `get.seed` replaces seeds with
  `abs(seed) < 1` by a random value from `runif(1, 1, 1e6)`, so always
  pass `random_state >= 1` (or a negative-magnitude seed to rfSRC)
  when you need this alignment.

  **synthetic caveat**: on datasets with more than 200 unique event
  times, comprisk's `time_grid=200` output-grid cap becomes the
  dominant residual source (rfSRC with `ntime=0` keeps all ~1500
  events). Phase 1c still passes noise-floor comfortably on
  synthetic (`p95 = 0.031` vs within-lib ≈ 0.47), but the RNG
  alignment does NOT close this output-grid gap. To close it, set
  `time_grid=None` (or a larger value) on comprisk. Not currently
  the default because the 200-cap keeps leaf memory bounded on large
  datasets; future work may auto-scale this.

## Reproduce the evidence

Every number in this document is reproducible. Use any seed count; 10
is the usual smoke test (`n_seeds=20` is the gate's default).

```sh
# Tier 1 bit-identity on hd:
uv run --extra maintainer python -m validation.alignment.tiebreak_diagnostic \
    --dataset hd --seeds 10

# Tier 3 production gate on all 4 datasets:
uv run --extra maintainer python -m validation.alignment.equivalence_gate

# Tier 2 decomposition (Z cell, definitive):
uv run --extra maintainer python -m validation.alignment.z_cell_spike

# Sampling-variance falsification (ntree=500 vs 2000):
#   see the one-shot script in the bootstrap_aligned_spike module's
#   docstring for the exact command.

# Bootstrap-alignment spike:
uv run --extra maintainer python -m validation.alignment.bootstrap_aligned_spike

# Root-divergence localization (split-bin drift on synthetic):
#   requires the instrumented rfSRC build under /tmp/rfsrc_patched_lib
#   (R CMD INSTALL -l /tmp/rfsrc_patched_lib /tmp/rfsrc_instrumented).
uv run --extra maintainer python -m validation.alignment.rank_flip_diagnostic \
    --dataset synthetic --seed 1
```

All produce markdown reports under `validation/reports/` (gitignored
by convention, regenerate locally). Numbers in this document come
from `2026-04-24` runs on `Apple M4 / 10 physical cores / 16 GB RAM /
R 4.5.2 / randomForestSRC 3.6.2`.

## Rounding bounds of the split rule

Outside `equivalence="rfsrc"`, a search compares two candidates in
floating point only when the comparison cannot be changed by rounding;
otherwise it recomputes both statistics exactly from the integer counts
(`comprisk._split_decision`). This section derives the interval
`[lo, hi]` that `stat_bounds` returns and shows that it holds the exact
statistic.

**Model.** Every floating-point operation returns
`fl(a op b) = (a op b)(1 + δ)` with `|δ| ≤ u = 2⁻⁵³`, and
`γ_k = k·u / (1 − k·u)` (Higham, *Accuracy and Stability of Numerical
Algorithms*, 2nd ed., §2.2 and §3.1). Counts of rows and events, and the
at-risk numbers built from them by adding and subtracting counts, are
integers below 2⁵³ and therefore exact. The code writes `eps = 2u`.

**Numerator.** `N = Σ_t (dl_t − e_t)` with `e_t = d_t·AL_t / A_t`: one
term per time, per cause where the rule sums over causes. Write `n` for
the number of terms. The computed `ẽ_t` has two roundings, so
`|ẽ_t − e_t| ≤ γ_2·e_t`, and the subtraction adds one more, so each
computed term differs from its exact value by at most `γ_3·(dl_t + e_t)`.
Summing `n` terms in any order adds at most `γ_{n−1}` times the sum of
their absolute values (Higham, (4.4)). Together,
`|Ñ − N| ≤ γ_{n+2}·M` with `M = Σ_t (dl_t + e_t)`; `stat_bounds` receives
`M` as `magnitude`, and the computed `M̃` is at least `M(1 − γ_{n+2})`.

The rest assumes `(n + 16)·u ≤ 0.01`, which holds for fewer than 10¹³
terms. Then `γ_{n+2} ≤ 1.02(n + 2)u` and `M̃ ≥ 0.98·M`. The code uses
`err = (n + 16)·eps·M̃ = 2(n + 16)·u·M̃ ≥ 1.96(n + 16)·u·M`, which is
larger than the bound `1.02(n + 2)·u·M` by at least `0.9(n + 30)·u·M`.
So `|N|` lies in `[|Ñ| − err, |Ñ| + err]`, and `|Ñ| > err` proves
`N ≠ 0`.

**Variance.** Each term `d·AL·(A − AL)·(A − d) / (A²·(A − 1))` has
non-negative integer factors and six roundings, and every term is
non-negative. A weight on a cause adds at most two more, one for its
square and one for the product. So the computed sum satisfies
`Ṽ = V(1 + θ)` with `|θ| ≤ γ_{n+7}`, a relative bound, since there is no
cancellation. Then `V = Ṽ(1 + ρ)` with
`|ρ| ≤ γ_{n+7} / (1 − γ_{n+7}) ≤ 1.03(n + 7)·u`, and
`rel = (n + 16)·eps = 2(n + 16)·u` is larger by at least
`0.9(n + 25)·u`.

**Statistic.** The exact statistic is `N² / V` with
`|N| ∈ [low, high]` and `V ∈ [Ṽ(1 − rel), Ṽ(1 + rel)]`, so it lies in
`[low² / (Ṽ(1 + rel)), high² / (Ṽ(1 − rel))]`, which is what
`stat_bounds` computes. The computation of `err`, `low`, `high`, `lo` and
`hi` adds at most eight more roundings, a relative error of about `8u`.
The spare parts of `err` and `rel` absorb it. Since
`|N| ≤ M`, `high ≤ |N| + 2·err ≤ 1.05·M`, so the spare part of `err` is
at least `0.8(n + 30)·u·high ≥ 24·u·high`, and that of `rel` is at least
`22u`. A weighted sum over causes (`_weighted_log_rank`) scales the
weights by a power of two, which is exact, multiplies each cause's
numerator by its weight and its variance by the square of the weight, and
counts the sum over causes in `n`.

**Use.** `select` keeps every candidate whose `hi` reaches the largest
`lo` among the candidates whose numerator is certainly not zero. When one
candidate is left and its numerator is certainly not zero, it wins without
exact arithmetic. Otherwise each remaining candidate's statistic is
recomputed as an exact fraction from the integer counts; the largest
wins, an exact tie keeps the candidate tried first, and a zero numerator
never splits. On the CPU, the default mode first does the same comparison
in 64-bit integers (`select_in_int64`): the terms of every candidate at a
node share their denominators, so in a small node one common multiple fits.
It uses fractions when a bound on the products says that they might not
fit.

## Glossary

- `cross_p95_<metric>`: median over seeds of the 95th-percentile of
  per-sample |comprisk − rfSRC| for that metric (CIF, risk, IBS).
- `within_<lib>_p95_<metric>`: 95th-percentile of per-sample
  |seed_a − seed_b| for paired seeds `(0,1), (2,3), …` within library
  `lib`. Larger of `cr` / `rf` is the noise floor.
- `noise_floor_pass`: `cross_p95 ≤ max(within_cr_p95, within_rf_p95)`.
- `hard_cap_pass_*`: `cross_p95 ≤ 0.05`. **Advisory only**. Not part
  of `overall_pass`.
- `overall_pass`: noise-floor passes for both CIF and risk metrics.
  This is the gate's operative contract.
