# V1 verification — Group 6

Verified on macOS ARM64 with CPU-only tools on `chloe/data-verification`,
2026-12-06 (Asia/Taipei). The main defect is a large initial-position distribution
mismatch. V1 does contain positional randomization, but around different centers
and a different object ordering from the official evaluation. Lighting and the
two instruction forms pass the stated marginal coverage requirements.

V1: [`pai26-group6/toyblocks-v1`](https://huggingface.co/datasets/pai26-group6/toyblocks-v1/tree/2ff1b2828562881fa210df36388b948af655494b),
revision `2ff1b2828562881fa210df36388b948af655494b`.
Evaluations: [`pai26-group6/toyblocks-eval-results`](https://huggingface.co/datasets/pai26-group6/toyblocks-eval-results/tree/65d6d4ec0a2f3aca422df6c0c5473988fc082dea),
revision `65d6d4ec0a2f3aca422df6c0c5473988fc082dea`.
Repository base commit `cf954ffcd27affc4b3c61f7366628c01fff3fe0f` includes teammate
collection change `6caa23fa6ccf1320a42079f92e3dc4a845ce7e7c`.

The five downloaded V1 metadata/Parquet files total 26,379,336 bytes; no videos
or weights were downloaded. The dataset has 83 episodes and 201,275 frames at
60 Hz, with 2,425 frames per episode. The training subset, IDs 0–73, has
179,450 frames; held-out IDs are 74–82. This split agrees with the published
`step-100000` training JSON at model-repository revision
`50cd1c1016607a25822601a5c0cdcd4016cb627b`, although HF dataset metadata labels
all 83 episodes as train. The collection log independently reports 100 attempts,
83 successes and 17 failures; successful outcomes were not physically replayed.

## Position coverage

The official evaluation uses ±3 cm offsets around green (3.45, 0.82), blue
(3.33, 0.82), and red (3.39, 0.72), in metres in the environment-local frame.
Collection config uses ±5 cm around green (3.25, 0.95), blue (3.40, 0.80),
and red (3.50, 0.90). Observed ranges agree with collection support, rather than
the preliminary suggestion that positions were completely fixed.

| Block | Observed V1 X range (m) | Observed V1 Y range (m) | Official X / Y ranges (m) | In official rectangle, full / train | Covered 2 cm cells, full / train |
|---|---|---|---|---|---|
| Green | 3.20273–3.29927 | 0.90126–0.99826 | 3.42–3.48 / 0.79–0.85 | 0/83 / 0/74 | 0/9 / 0/9 |
| Blue | 3.35075–3.44999 | 0.75062–0.84681 | 3.30–3.36 / 0.79–0.85 | 3/83 / 1/74 | 0/9 / 0/9 |
| Red | 3.45023–3.54847 | 0.85023–0.94932 | 3.36–3.42 / 0.69–0.75 | 0/83 / 0/74 | 0/9 / 0/9 |

Recorded initial Z is constant across all 83 episodes (and the training subset):
green **0.39277383685112 m**, blue **0.392776757478714 m**, red
**0.3927750289440155 m**. Both collection and official configuration spawn Z at
0.45 m with zero Z randomization; rollout start logs record approximately
0.449999988 m. This is a measured difference between recorded snapshots and
configured/logged spawn conditions. Reset/settling timing may explain it, but
that explanation requires simulator validation. The supplied coverage verifier
and reported grids check XY only; they do not certify 3D pose coverage.

Each official rectangle is divided into 3×3 cells, requiring ≥3 episodes per
cell. The green/red failures persist even with one cell and a one-episode minimum,
because neither block ever starts in its official rectangle. All 27 object cells are deficient in both subsets; 25 full-data cells
and 26 training cells are empty. Mean XY distance to the official nominal center
is 23.25 cm green, 7.82 cm blue, 21.02 cm red (full data).
Neither subset contains a joint layout with all three objects inside their
official rectangles.

Of the 27 cells, full V1 has **25 empty and 2 nonempty but insufficient** (blue
counts 2 and 1). Training has **26 empty and 1 nonempty but insufficient** (blue
count 1). Grid resolution and the ≥3 minimum are audit choices, not mandated
evaluation thresholds or proven requirements for learning.

The complete [cell deficit table](position_cell_deficits.csv) gives exact
boundaries and counts. Training deficits total 80 **object placements**, not 80
new episodes: a joint demonstration contributes one placement for each block.
At least 27 carefully chosen new successful episodes are needed in principle to
fill green/red's nine cells three times; feasibility, failed attempts and joint
diversity make a larger collection budget appropriate. This minimum is not a
recommendation to train on only 27 new episodes.

![Recorded versus official initial XY support](figures/initial_xy.png)

## Relative layouts and other axes

Every V1 episode has X ordering **green < blue < red** (83/83; train 74/74).
Official ranges imply **blue ≤ red ≤ green**, apart from measure-zero shared
boundaries. Official red is also below both other blocks in Y, a relationship
absent from V1, whose blue is always lowest. Along Y, full data has blue < red < green in 75 episodes and
blue < green < red in 8 (training: 68 and 6). Thus the dataset has many distinct
coordinates but lacks the official relative arrangement.

Full-data pairwise XY distances, minimum / median / maximum:

| Pair | Distance (cm) |
|---|---|
| Green–blue | 13.24 / 21.61 / 30.19 |
| Green–red | 17.26 / 25.12 / 34.27 |
| Blue–red | 8.20 / 14.96 / 21.76 |

No initial pair is below the configured 8 cm root-distance constraint. This
does not verify full mesh collision clearance. Joint XY tuples occupy 83 unique
rounded 1 cm layouts (training 74); at 2 cm rounding there are 82 (training 73).
These are quantized signatures, sensitive to rounding boundaries, not counts
of all physically distinct configurations. Marginal coverage does not imply
coverage of the 9³ possible cell combinations, and rejection sampling couples
the positions of the blocks.

![Distances and translation-invariant relative positions](figures/relative_layouts.png)

| Axis | All 83 episodes | Training 74 | Official result |
|---|---|---|---|
| Positions, ≥3 per 2 cm cell | 0/27 object cells | 0/27 | Fail, 27 violations each |
| Lighting, ≥3 per 3×3 cell | 9/9, cell counts 7–13 | 9/9, cell counts 7–11 | Pass |
| Name / color form, ≥20 each | 43 / 40 | 37 / 37 | Pass for each of three blocks |
| Constant recorded object colors | Constant per object | Constant per object | Pass |

Observed lighting is intensity 2531.49–7996.06 and temperature
3038.12–6497.99 K, inside the configured official 2500–8000 and 3000–6500 K
ranges. These are observed extrema, not claims of continuous support. All 18
lighting-cell × instruction-form strata occur, but the least populated contains
only one episode in both subsets. Passing the marginal checks does not establish
robust joint lighting/language coverage or language grounding. The two instruction
forms ask for the same three objects and task, limiting what this semantic axis
can establish about policy comprehension.

![Lighting and instruction frequencies](figures/lighting_instructions.png)

## Dataset versus rollouts

Log configuration hashes match the current official file and the downloaded
diagnostic file. Horizons below are confirmed by execution logs. Coverage uses
the **74 training episodes**, not held-out demonstrations. Official requirements
are never enlarged to make V1 pass. A second explicitly labeled collection-support
screen uses diagnostic ±5 cm ranges, 3×3 cells and the same minimum 3 episodes.
Its coarser 3⅓ cm cells must not be confused with the official 2 cm cells.

| Evaluation | Horizon / GUI | Successes / finished | Aborted | 95% Wilson interval | Covered finished runs under collection-support screen |
|---|---|---|---|---|---|
| B, **official** positions | 100 / yes | **0/10 (0%)** | 0 | 0–27.8% | 0/10; outside success 0/10 |
| A, diagnostic collection positions | 100 / no | 1/5 (20%) | 0 | 3.6–62.4% | 5/5; covered success 1/5 |
| A2, diagnostic collection positions | 20 / yes | 2/4 (50%) | 1 | 15.0–85.0% | 4/4; covered success 2/4 |

A2 has five attempted episodes, including the abort; 2/5 is success per attempt,
not success among finished episodes. No aborted outcome is silently treated as a
completed failure or success. Under the official-support screen, every run in
all three logs is uncovered: the official cells are too sparse and the diagnostic
positions lie outside those rectangles. An official covered-run success rate
therefore cannot be estimated (zero denominator). Under both screens, every
finished run is covered for lighting and wording.

The auxiliary collection-position screen covers all sampled diagnostic starts,
but one red collection cell contains only two training examples and fails the
≥3 threshold; the diagnostics did not sample that cell. The report does not
claim complete collection-position coverage.

As a separate joint-layout metric, for each rollout start we find the actual
training layout minimizing the largest per-block XY gap. Median gaps are
19.95 cm for official B, 3.36 cm for A, and 3.24 cm for A2. This strengthens
the evidence of a joint positional shift without inventing a joint in/out cutoff.

![Success uncertainty and joint layout gaps](figures/rollout_comparison.png)

The mismatch is established in recorded initial conditions. Its role in policy
failure is a plausible explanation supported by these associations, not a proven
cause. Samples are tiny, seeds/conditions overlap, GUI differs between A and B,
and A2 changes horizon as well as positions relative to B. The intervals are
descriptive binomial uncertainty, not evidence of independent controlled trials.
Poor A performance also shows that fixing positions may not solve all errors.
Orientations, actual grasp order, position memorization and recovery behavior
were not independently verified from these metadata/logs. No camera video or
simulation was used to infer those behaviors.

## Next collection round

Prioritize the [V2 collection recommendation](../v2_proposal/README.md): match
official centers and ranges, fill positional deficits jointly, and cover the
blue–red–green X arrangement. Keep existing lighting and 50/50 wording while
isolating the positional intervention. Recovery demonstrations, changed grasp
sequences and other policy interventions should be separate, labeled experiments.

Reproduction commands and requirement rationale are in
[the CPU workflow guide](../../../docs/data_verification_cpu.md). Reusable scripts
are under `scripts/verification/`, with completed specs in `specs/data_verification/`.
Raw episode factors, full official CLI reports, JSON results, SPARQL output,
small RDF stores and comparison heatmaps are included here. Environment, source
data, model JSON metadata and caches are ignored by Git. Both official verify
commands return 1 because coverage fails; there are no verification errors.
The CPU regression suite passes 138 tests. No simulator or training package was
installed. The reviewed work is maintained on `chloe/data-verification`;
publication of that branch does not merge it into `main`.

Remaining provenance limits: the training JSON does not pin a dataset revision,
and the rollout headers do not hash their local checkpoint weights. Published
training metadata corroborates the split, but cannot establish byte identity of
the historical training data/weights with current Hub artifacts. Positions are
the recorder's first frame, not a remeasured post-settling simulator state.

Final review on 2026-12-07: all numerical summaries were recomputed and remain
unchanged after excluding out-of-range lighting from the supplementary joint
strata. Plotting imports are now deferred until drawing figures. Six boundary
regression cases were added. The V2 holdout proposal was stratified to 3–4
placements per object cell; the 180 training proposals remain balanced at 20.
The coverage-budget rationale and 60/15 alternative are in the V2 recommendation.
