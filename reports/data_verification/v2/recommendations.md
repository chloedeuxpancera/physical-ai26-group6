# Actions before V2 retraining and for V3

V2 has 420 recorded demonstrations and strong broad-area position/layout diversity. Keep the agreed **wide-only** strategy. The old 180+30 V1-era targeted proposal is historical and was not the collection strategy audited here.

## Before retraining

1. **Publish the actual collector provenance:** commit/path, full executed overrides, coordinate frame and environment origin, reset/settling/recording timing, all stage seeds, selection/success criteria, rotation configuration/base orientations and exact dataset revision `cd28ac1bab4948c3e8f6da11c0debd7835a9ff94`. The card describes V2, while checked-in task configuration still describes V1. Keep these separate until reconciled.
2. **Freeze an explicit whole-stage policy split before tuning.** Current HF `train: 0:420` does not identify validation. Save train/validation IDs and stage membership in training metadata; check disjointness and identical snapshots. The card's last stage, IDs402–419, is an 18-episode example only. As a proposal, two or three independently seeded stages would give **29–63 validation demonstrations** across the observed distinct stages; this is not an actual split or guaranteed sufficient validation size. Select without public-evaluation outcomes and examine lighting, wording and wide-area support in the actual training subset. No episode split was created in this audit.
3. **Review source videos locally without adding them to Git:** the uploader reports residual blocks faintly visible in the box during roughly the first ten frames. Verify clean object removal, synchronization, first-frame timing, instruction correctness and successful task completion, including a sample from every stage. The metadata-only audit neither confirmed nor ruled out this visual issue. Check whether visual reset state can reveal stage/order or conflict with recorded positions.
4. **Replay targeted physical cases in the simulator:** smallest pair separations (8.012–8.124 cm), bridge/triangle orientations, outer workspace corners and far-apart layouts (maximum pair distance40.207 cm), red initial-Z tail (up to .396030039 m), and strong occlusions. Inspect mesh overlap, table support, gripper access, reachability, settling and camera visibility. An 8 cm root-distance rule does not certify these properties. All newly proposed V3 layouts need this validation before being called feasible; this audit proposes sampling cells, not validated joint poses.

## If collecting more demonstrations

Use a sampler balanced over the **entire shared X3.20–3.55,Y.68–1.00 region**, preserving minimum separation and simulator checks. Monitor the same 7×8 marginal grid for each block. Do not condition collection on public evaluation coordinates. Log accepted and rejected attempts to distinguish sampler imbalance from success-only selection.

The current full-dataset sparse cells are listed below. These are broad-grid deficits, independent of public rectangles. Intervals are lower-inclusive/upper-exclusive except the outer maximum. Randomize positions within cells, other blocks, lighting, wording and verified yaw; do not repeatedly use cell centers. Recheck counts after the actual split.

| Block | X interval (m) | Y interval (m) | Current count | Deficit to 3 |
|---|---|---|---:|---:|
| Green | 3.20–3.25 | .88–.92 | 2 | 1 |
| Green | 3.45–3.50 | .80–.84 | 2 | 1 |
| Green | 3.45–3.50 | .92–.96 | 2 | 1 |
| Green | 3.50–3.55 | .68–.72 | 2 | 1 |
| Blue | 3.35–3.40 | .84–.88 | 2 | 1 |
| Blue | 3.45–3.50 | .84–.88 | 1 | 2 |
| Blue | 3.50–3.55 | .88–.92 | 2 | 1 |
| Red | 3.35–3.40 | .72–.76 | 2 | 1 |
| Red | 3.40–3.45 | .84–.88 | 2 | 1 |

These ten marginal placement deficits are not ten required episodes: each joint episode contains all three blocks, constraints couple placements, some attempts fail and held-out stages do not count toward training support. A threshold of three is a coarse screen, not a reason to stop collection or a proven training requirement. Additional broad random stages or equal-area stratification are reasonable; claiming a particular extra-demo budget guarantees policy success would be unsupported.

## Make future rotation and surface audits possible

- Record **each object's full quaternion** at the same timestamps as XYZ, including immediately after reset and after settling. Document wxyz/xyzw order, world/env/local frame, local axes, base orientation and yaw perturbation. Validate finite unit norm and q≡−q equivalence; test known poses in the simulator. Record actual collector parameters and rejection outcomes. Keep orientation statistics distinct from intended ±45° randomization.
- Establish actual geometry and texture symmetries per object before folding yaw angles. A cylinder's outline alone does not prove rendered yaw symmetry; bridge and triangle may have different local axes or symmetry groups. With these inputs, report raw and symmetry-reduced yaw coverage and position–rotation combinations.
- Keep approximately balanced name/color instructions and broad lighting. Present V2 already passes both screens (226/194 wording; 38–59 episodes/light cell); the priority is verifying rotations, provenance, resets and the actual training subset rather than collecting more of an already dominant wording form.
- Collect different surfaces as separately labeled stages if desired. Record surface/material/texture IDs, preserve stage IDs, and reserve suitable held-out groups. Current metadata cannot establish surface diversity.

V2's wider support is demonstrated; better policy performance and private-test generalization are hypotheses until independently evaluated. Keep evaluation protocols fixed and distinguish completed versus aborted rollouts when results become available. No new rollout results were analyzed in this data-only audit.
