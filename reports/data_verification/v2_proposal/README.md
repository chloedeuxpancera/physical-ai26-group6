# Proposed V2 collection — requires teammate GPU validation

The first experiment should correct the established positional mismatch while
keeping lighting, reference wording, colors and collection behavior stable.
These proposals are separate from simulator and official evaluation code.

Use these nominal positions and the official ±0.03 m XY offsets:

| Block | Nominal XYZ (m) | Absolute X / Y support (m) |
|---|---|---|
| Green bridge | (3.45, 0.82, 0.45) | 3.42–3.48 / 0.79–0.85 |
| Blue cylinder | (3.33, 0.82, 0.45) | 3.30–3.36 / 0.79–0.85 |
| Red triangle | (3.39, 0.72, 0.45) | 3.36–3.42 / 0.69–0.75 |

Preserve the official 0.08 m minimum root XY separation and resample overlapping
joint proposals. Keep storage box, robot, camera and orientation configuration
stable for this experiment; matching their configuration does not verify their
recorded state. The main layout shift is from V1's green–blue–red X order to
the official blue–red–green arrangement. Filling each block's marginal grid is
necessary, but vary all three jointly and inspect relative distances and
translation-invariant layouts rather than repeating one joint template.

[position_cell_deficits.csv](../v1/position_cell_deficits.csv) specifies the
missing cells. All green and red cells need at least three more training
placements. Blue cell (i=2,j=0), X=3.34–3.36, Y=0.79–0.81, has one training
episode and needs two; its other eight cells each need three. Full-data blue
counts must not be used to credit held-out episodes toward training coverage.

Start with 5–10 GPU smoke-test attempts covering the new arrangement and range
edges. Check successful full-task trajectories and reset/settling behavior before
spending the full collection budget. Then target **180 new successful training
demonstrations plus 30 separately held-out validation demonstrations** on the
official support. This is a practical first-round budget, not an empirically
proven sample complexity. The screening spec remains ≥3/cell; for collection,
aim at 20/cell and use 15 successful training episodes per marginal 2 cm cell
as the standard-budget collection target. This operational target is not a
proven minimum for learning or an additional official verification requirement.
Replace failed or physically rejected proposals and
recompute counts from the recorder, rather than crediting planned positions.

The 180 target is **9 cells × 20 placements per block**; one joint demonstration
counts for all three blocks, so it does not require 540 demonstrations. Thirty
held-out demonstrations allow at least 3 per marginal cell (9×3 = 27, with three
extra placements per block) and are 14.3% of the combined 210. This provides a
practical check of validation loss and support coverage. This is not a statistical power
calculation or a policy-success benchmark: evaluate the trained policy in
separate rollouts. The validation layouts are distinct proposals within the same
support, not necessarily distant from training layouts or out of distribution.

If time is limited, collect **60 successful training + 15 held-out validation
demonstrations**. Jointly balance the nine cells per block toward 6–7 placements
each, with a minimum target of 5; keep the official ≥3 occupancy screen unchanged.
Aim to place 1–2 of the 15 validation demonstrations in every marginal cell.
This is a smaller position-focused pilot with less repetition and weaker joint
coverage, not an equivalent substitute for 180. The existing CSV contains only
the standard 180/30 plan; a smaller plan would need its own stratified proposals
and simulator validation. Do not take the first 60 rows without checking quotas.

[candidate_initial_xy.csv](candidate_initial_xy.csv) contains a deterministic
CPU proposal: 180 training layouts with exactly 20 placements in every object
cell, and 30 different validation layouts with at least 3 placements per object
cell. The validation proposals were stratified during final review: the original
random 30-proposal selection left one red cell empty. They were chosen from 20,000 seeded
draws filtered by point-root separation; they are **not collected demonstrations**.
The greedy quotas deliberately stratify this sample and do not reproduce an
IID uniform distribution exactly. All 27 marginal cells admit proposals under
this geometric point constraint. No inference of full physical feasibility follows.

Before using the proposal, a teammate must validate robot reach, full mesh
collisions, table and box clearances, camera visibility, object settling, and
scripted success on the new ordering in Isaac Sim. Root separation alone is
not a mesh collision check. A rejection should trigger a documented feasibility
investigation and revised collection plan, not silent relaxation of official
requirements or changes to the official evaluator.

Keep intensity 2500–8000 and temperature 3000–6500 K and the name/color weights
0.5/0.5. V1 passes their coarse marginal checks, so they are lower priority than
positions. Balance forms across lighting cells and new pose cells: V1's least
populated lighting×wording stratum has only one episode. Preserve all official
phrases and do not recolor objects. Neither coverage nor the shared task goal
establishes that the policy understands language.

After a clean position-focused comparison, broaden collection with a separately
tagged exploratory component. For a 3:1 primary/exploratory budget, add about
60 exploratory training successes to 180 on official support. Validate the
reachable workspace before assigning wider numeric bounds. Sample feasible
intermediate layouts between V1 and official support, include the previously
missing blue–red–green order, and then introduce other physically feasible
orderings. Audit marginal positions, joint signatures, relative displacement
vectors and inter-block distances separately; count distinct coordinates alone
does not guarantee useful layout diversity.

Before V2 training:

1. Freeze the collection commit, exact HF dataset revision, successful/failed
   attempt counts, episode IDs and explicit training/validation lists. Hold out
   whole episodes and different layout proposals; prevent trajectory/frame leakage.
2. Re-run all three official axes on training alone and on the complete dataset.
   Inspect every deficient cell and verify actual recorded support and joint
   layout diversity. Confirm factors are finite, frame zero and task metadata
   are valid, and observed positions match intended reset conditions.
3. Have the GPU teammate validate physical feasibility and representative complete
   demonstrations, especially boundaries and compact layouts. Run the collection
   state machine successfully on the new positions before large-scale collection.
4. Keep model/training settings and action horizon stable for the primary
   V1-versus-V2 comparison. Use the unchanged official evaluator, more held-out
   episodes/seeds, and record checkpoint/config hashes. Keep diagnostic results
   separate; do not tune collection against the ten historical official outcomes.
   To investigate causation, also compare size-matched training cohorts with the
   same policy settings and evaluation conditions; comparing 74 V1 versus 180 V2
   demonstrations changes both position support and data quantity.
5. Investigate recovery demonstrations and grasp-sequence changes in separate
   labeled experiments after inspecting appropriate trajectory/video evidence.
   Metadata here does not establish that those behaviors caused the failures.

The machine-readable [configuration recommendation](collection_recommendation.json)
and candidate CSV are generated by `scripts/verification/propose_v2.py`.
No existing simulator or evaluation configuration has been edited.
