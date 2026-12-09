# V2 data verification — Group 6 Toy Blocks

V2 substantially broadens **recorded initial position and relative-layout support** over V1. It reaches every cell of the declared wide region for every block, but nine marginal cells still contain fewer than three demonstrations. Lighting and wording checks pass. Object rotations, the actual policy split, visual quality and physical feasibility remain unverified. No policy-performance conclusion follows from this audit.

## Sources and scope

- Canonical dataset: [`pai26-group6/toyblocks-v2`](https://huggingface.co/datasets/pai26-group6/toyblocks-v2/tree/cd28ac1bab4948c3e8f6da11c0debd7835a9ff94), immutable revision **`cd28ac1bab4948c3e8f6da11c0debd7835a9ff94`**.
- Reused the existing CPU environment and local Hugging Face authentication. This dataset is public; seven metadata/README/Parquet files, **96,679,000 bytes**, were sufficient. No videos/checkpoints or evaluation-results files were downloaded for V2. [Download hashes](download_manifest.json).
- Observed **420 episodes, IDs 0–419; 1,018,500 frames; exactly 2,425 frames/episode at 60 Hz**. All-frame numeric audit covers actions, robot state, XYZ, lighting, colors and frame/task keys. Zero missing/null/nonfinite values, wrong vector widths, duplicate episode/frame keys, duplicate global indices, timestamp inconsistencies or duplicate complete numeric trajectories. Episode metadata agrees. [Integrity details](integrity.json).
- HF declares `train: 0:420`, a storage label. **Actual policy training/validation membership is unavailable.** All V2 results below use the full 420; no V1 split or card holdout example was imposed. The card's last-stage holdout is an example, not evidence of an actual split.
- V1 comparison uses the preserved 83-episode factors at revision `2ff1b2828562881fa210df36388b948af655494b`. Its actual training subset was 74; separate V1-train metrics remain in [metrics.json](metrics.json) and [CSV](v1_v2_summary.csv). The main comparison is full versus full; sample sizes differ.

Available float32 factors are action[8], robot state[9], each object's XYZ[3] and RGB[3], lighting[intensity, temperature], and timestamp; integer keys identify episode, frame, global row and task. Object orientations, surface/material labels and an executed collector configuration are absent. The audit checks all numeric frames; distribution/coverage results use frame zero once per episode.

The pinned uploader card declares shared X=3.20–3.55, Y=0.68–1.00, yaw offsets ±45°, minimum root separation 8 cm, 23 stages ×25 attempts and success-only retention (420/575, **73.04% declared collection success**, not policy evaluation). The 23 declared stage ranges partition the observed IDs with 14–21 saved episodes/stage. Seeds and attempts are card declarations, not reconstructed execution logs. [Stage aggregates](stage_summary.csv).

The actual V2 collector/configuration was not uploaded or located in inspected `main` (`95e5c662…`), `dataset-generate` (`6caa23fa…`) and `training-setup` (`795223c1…`) branches. Checked-in collection configuration still describes V1 per-object ±5 cm offsets. It must not be attributed to V2. The repository recorder uses env-local positions; the card calls its bounds world-frame. Numeric coordinates match the declared region, but the V2 transform/source provenance remains missing. [Configuration evidence](configuration_evidence.json).

## Comparable screens

The original official specs are unchanged: per-object **3×3 XY grids, 2×2 cm cells, ≥3 episodes/cell**; lighting 3×3, ≥3/cell over intensity 2500–8000 and temperature 3000–6500 K; every object's name/color phrase ≥20. These are marginal occupancy screens, not sample-complexity guarantees or joint coverage tests. Empty means 0, insufficient means 1–2; the categories do not overlap.

| Full-dataset metric | V1 | V2 |
|---|---:|---:|
| Episodes / frames | 83 / 201,275 | 420 / 1,018,500 |
| Public-position cells ≥3 / 27 | 0 | **5** |
| Public-position empty / insufficient | 25 / 2 | **9 / 13** |
| Wide cells occupied / 168 | 20 | **168** |
| Wide cells ≥3 / 168 | 18 | **159** |
| Wide empty / insufficient | 148 / 2 | **0 / 9** |
| Distinct X / Y orderings | 1 / 2 | **6 / 6** |
| Unique joint XYZ-projected XY signatures, 2 cm rounding | 82 | **420** |
| Lighting cells ≥3 / 9 | 9 | **9** |
| Name / color instructions | 43 / 40 | **226 / 194** |
| Minimum initial pairwise root XY distance | 8.196 cm | **8.012 cm** |

Initial XY extrema below are rounded to nine decimal places; machine-precision values are in [CSV](v1_v2_summary.csv) and [metrics](metrics.json). Units are metres.

| Block | V1 X | V1 Y | V2 X | V2 Y | Official X; Y |
|---|---|---|---|---|---|
| Green / bridge | 3.202731133–3.299270391 | .901256204–.998263299 | **3.200037479–3.549597025** | **.680687428–.999335289** | 3.42–3.48; .79–.85 |
| Blue / cylinder | 3.350753546–3.449985743 | .750624418–.846809864 | **3.200471640–3.548039913** | **.680351198–.999084651** | 3.30–3.36; .79–.85 |
| Red / triangle | 3.450225115–3.548469305 | .850231171–.949323177 | **3.200023651–3.549343824** | **.681143641–.999613881** | 3.36–3.42; .69–.75 |

| Block | V1 public empty / insufficient / ≥3 | V2 episodes inside public rectangle | V2 public empty / insufficient / ≥3 |
|---|---:|---:|---:|
| Green | 9 / 0 / 0 | 11 | **3 / 5 / 1** |
| Blue | 7 / 2 / 0 | 18 | **2 / 4 / 3** |
| Red | 9 / 0 / 0 | 8 | **4 / 4 / 1** |

No V1 or V2 episode has all three blocks simultaneously inside their respective public rectangles. V2's 1,223 out-of-public-rectangle **block observations** are verifier warnings, not integrity failures or wide-region violations. The official verifier has 22 coverage violations, zero execution errors. A separate wide spec has nine coverage violations and zero out-of-region warnings. Independent histograms agree with both. [Compact verifier results](toyblocks-v2-full_verification.json).

The public screen is intentionally retained for comparability. Its cell area is .0004 m² versus .112 m² for the wide region: an unconditioned uniform-area reference gives only **420×.0004/.112=1.5 episodes/cell** (13.5 per public rectangle). The reference ignores separation rejection and success filtering. Roughly 840 draws merely gives mean three per cell, not universal coverage. **Do not oversample public positions to force this screen to pass.** These counts do not establish private-test generalization.

## Wide coverage and concentration

Use the declared region for all blocks, **7×8 equal cells of 5×4 cm**, threshold ≥3, fixed before examining occupancy. There are 56 cells/object, 168 across blocks. At 420 episodes the mean reference is 7.5/cell; the minimum requires at least 168 placements/object and detects sparse bins without an infeasible fine grid. No threshold was relaxed to fit observed counts. [New spec](specs/object_pose_wide.ttl) is confined to this report; official specs are preserved.

| Block | Empty | Insufficient (1–2) | ≥3 / 56 | Count range | Occupancy CV | Normalized entropy | Density range (episodes/m²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Green | **0** | 4 | **52** | 2–14 | .3952 | .9793 | 1,000–7,000 |
| Blue | **0** | 3 | **53** | 1–14 | .3912 | .9791 | 500–7,000 |
| Red | **0** | 2 | **54** | 2–16 | .3992 | .9804 | 1,000–8,000 |

All **1,260 initial block observations** are inside the declared bounds, even without floating-point tolerance. Uniform-reference density is 3,750 episodes/m². Densest cells contain 14/14/16 episodes (1.87/1.87/2.13× mean); green X3.35–3.40,Y.92–.96, blue X3.45–3.50,Y.68–.72, red X3.45–3.50,Y.68–.72 (ties also exist). V1 entropy on this same grid is .4091/.4629/.4215, versus ~.98 in V2. This demonstrates broader occupancy and less concentration at this resolution. It does not prove independent, unbiased or uniformly distributed draws: joint separation constraints and successful-only retention can alter marginals. Unequal sample sizes also affect occupancy.

[Every cell's bounds, count, density and deficit](cell_coverage.csv) are available for a broad-area collection check. Nine sparse cells need **10 additional marginal block placements** to reach three at the current full-dataset size; that is not a count of required joint episodes or a guarantee after splitting. [Actionable recommendations](recommendations.md).

## Relative layouts, distances and Z

G/B/R mean green/blue/red; `<` orders increasing recorded coordinate, not pick sequence. Ties within 1 µm are handled explicitly; no V2 ties were observed.

| Ordering | V1 X | V2 X | V1 Y | V2 Y |
|---|---:|---:|---:|---:|
| G < B < R | 83 | 72 | 0 | 80 |
| G < R < B | 0 | 74 | 0 | 69 |
| B < G < R | 0 | 72 | 8 | 77 |
| B < R < G | 0 | 63 | 75 | 70 |
| R < G < B | 0 | 81 | 0 | 55 |
| R < B < G | 0 | 58 | 0 | 69 |

All 420 V2 joint initial XY layouts are unique exactly and at 1 mm, 1 cm and 2 cm rounding. V1 has 83/83/83/82 respectively. Relative to the blue origin, **419/420 versus 82/83** signatures are unique at 2 cm rounding, so the change includes relative geometry rather than translation alone. V2 realizes **all 36 X/Y ordering combinations** (5–22 episodes each), versus two in V1. The median nearest-other layout distance (maximum matched-block XY displacement) increases from **2.773 cm to 6.846 cm**; 21/83 versus 4/420 layouts have another within 2 cm. This is descriptive and sample-size dependent; marginal orderings and distinct layouts do not establish complete continuous joint support. All counts are saved in metrics.

| Pair | V1 min / median / max (cm) | V2 min / median / max (cm) |
|---|---:|---:|
| G–B | 13.239 / 21.606 / 30.191 | **8.022 / 19.744 / 40.207** |
| G–R | 17.262 / 25.120 / 34.270 | **8.012 / 19.096 / 37.001** |
| B–R | 8.196 / 14.964 / 21.763 | **8.124 / 19.354 / 39.181** |

**Zero of 1,260 pair distances is below 8 cm.** Distances are root XY distances at frame zero, not mesh clearances. Near-threshold rotated bridges/triangles, far-separated layouts, workspace edges and occluded layouts still require simulator validation of collisions, reachability and grasps.

V1 initial Z is constant per object (.392773837/.392776757/.392775029 m). V2 ranges are green **.392765224–.393049002**, blue **.391952306–.392908692**, red **.392774969–.396030039 m**. Green/blue/red have 4/9/17 distinct Z values; red spans **3.255 mm**. This is a recorded anomaly to inspect, not proof of collision, tilt or rotation. Spawn-config Z=.45 m and recorded settled heights are different quantities; the V2 recording/reset timing needs confirmation.

## Lighting, instructions and rotation limits

V2 lighting spans intensity **2510.813–7955.911**, temperature **3008.182–6497.223 K**. All nine cells pass with **38–59** episodes/cell, zero outside bounds (V1 7–13). Intensity-major, temperature-minor counts are `[[38,39,49],[59,54,48],[47,43,43]]`.

Exactly two task strings occur: **226 name-based (53.81%)**, **194 color-based (46.19%)**. Each refers to all three objects, so every name/color pair passes ≥20. All-frame task IDs are valid and constant within episode. Recorded object RGB factors match V1 and remain constant under the official property checker; values above one are the existing simulator factors, not treated as invalid normalized RGB. No surface/material factor or realized texture is recorded. No claim of surface diversity is possible.

All 18 lighting-cell × wording-form strata are occupied; their minimum count is **15** in V2 versus **1** in V1. This supplementary joint check does not certify position–lighting–rotation combinations.

**No object orientation/quaternion is recorded.** The card's ±45° yaw randomization cannot be measured or verified from XYZ, robot joints or Z variation. Internal recorder documentation says `[x,y,z,qw,qx,qy,qz]`, but only XYZ survives in Parquet; the executed V2 convention, base yaw, local axes and mesh/texture symmetries are unavailable. Consequently no rotation histogram or symmetry-reduced diversity statistic is defensible. Future checks must normalize and validate object quaternions, identify component/frame conventions, account for q≡−q, and apply only verified object symmetries (do not assume a visually textured cylinder is yaw-invariant). [Availability record](rotation_availability.json).

## Figures and next steps

- [Initial XY: V1 versus V2](figures/v1_v2_initial_xy.png)
- [Wide-area cell counts and gaps](figures/wide_xy_coverage.png)
- [Unchanged public-position screen](figures/official_xy_coverage.png)
- [Relative layout and ordering comparison](figures/relative_layout_comparison.png)
- [Lighting and instruction distributions](figures/lighting_instructions.png)
- [Initial Z and distance distributions](figures/initial_z_and_distances.png)

Before retraining, freeze an explicit stage-disjoint split and rerun the same screens on actual training IDs; confirm collector provenance and locally inspect visual resets and the high-Z/near-separation/edge cases. V2 addresses V1's narrow position support and fixed spatial ordering; rotation diversity, scene reset quality, surface variation, held-out performance and causal effects on policy quality remain open. No evaluation or GPU jobs were run.

Reproduce with [CPU instructions](../../../docs/data_verification_cpu.md#v2-wide-only-audit). [Manifest](manifest.json) pins sources/specs/scripts; [validation](validation.json) checks hashes, independent/framework agreement and preserved sources; [regression results](tests.txt) record the CPU suite. V1 reports, official specs and the historical V2 proposal remain unchanged. No commit, push or merge was performed for this audit.
