# Trellis lattice port (2026-10-16 – 2026-10-18)

The three lattice figures (`#fig:thinning`, `#fig:lambda`, `#fig:interaction`) used to be built from 88 report
cards copied from the companion research repo `contour` into `metrics-analysis/cards/`. This note records how the
`trellis/` workflow replaced them: a port onto the pinned manifold toolchain (like `s9/` and `rubisco/`), what the
port turned up, and how the recipe changed. The final workflow is in `trellis/README.md`. The scaling experiments
that followed are in `notes/2026-10-19-trellis-scaling-experiments.md`.

Commits on `main`: 31e1cf3 (the port, 950-ligand sweep), c083512 (the first 88 cards), 40260b5 / e0e0034 / 1f02827
(the fine-tune sweep), 75ac8f1 (108 fine-tune-sweep cards, figures redrawn), cd58978 (weights pinned on S3).

## 2026-10-16: provenance and the port

- **Where the old cards came from.** contour `scripts/v2/exp{A,B,C}_{sweep,card}.sh` → `train_substitution.py` +
  `report_card_v2.py`, run in `~/contour` on the shared GPU host. That tree was dirty with a stale HEAD (71eed3a); the real code is
  contour's local commits fe16d3c..5e98948 (2026-09-09 – 09-11), and the committed cards are the 5e98948 re-score
  (`--seen 32 --heldout 16`). The 100-ligand subset is `contour/scripts/v2/cotrain_subset_100.txt`.
- **The port.** manifold gained `model.kind: small` in the train-card path (contour's MaskedAAModel geometry), on
  branch `trellis-small`, with a per-analysis `trellis.manifold_ref` so s9 / rubisco keep their own pin. Every
  checkpoint was scored on two draws: `faithful` (contour's exact draw, to validate the replication) and `trained`
  (the trained ligands, for the manuscript). λ was set directly rather than through contour's gradient-norm ratio.
  The independent-trajectory tables use `n_max = 2000` (contour's registry said null; its caches prove 2000).
- **Validation gates**, against contour's caches on the shared GPU host:
  - G1: the substitution tables were byte-identical for all 100 ligands.
  - G2: all nine thinned MLM streams were identical (thinned N_θ exact).
  - G3: 288/288 faithful eval segments matched in keyframe hash and folded Δg, bit for bit.
  - G4: contour's checkpoints, converted, reproduced the committed cards to 1e-7.

- **Training.** manifold-trained trunks matched contour's cards within contour's seed spread on contour's ligand
  draw. Held-out-clade nonsyn ρ, families pooled:

  | arm | here | contour |
  |---|---|---|
  | MLM raw | 0.105 | 0.118 ± 0.018 |
  | MLM 83% | 0.182 | 0.223 ± 0.065 |
  | co-train | 0.462 | 0.448 ± 0.008 |

## The confound and the training regime

Two findings changed the analysis.

- **Contour's eval was confounded.** It drew its "seen" ligands from all 475 train-split ligands per family, and
  only 1–2 of 32 were trained. Its train / held-out clade / held-out trajectory arms therefore mostly measured
  unseen landscapes. The eval set here uses trained ligands, so the levels mean what their names say.
- **The training regime.** In a pilot, one epoch over all 950 ligands generalized better beyond the training
  landscapes than contour's 8 epochs over 100 ligands at matched compute (5,003 vs 4,213 steps). It also never
  repeats an example. Hence `configs/trellis.yaml`.

Also from the port:

- First readout on the trained-ligand draw (100 × 8 regime, final checkpoints): thinning reversed on held-out clade
  (raw MLM ρ 0.56 vs id83 0.28; shared ancestry plus memorization) but still helped held-out trajectory
  (0.10 → 0.20) and held-out ligand (0.11 → 0.20). Co-training beat both everywhere (clade 0.69, trajectory 0.43,
  ligand 0.44). Selecting by validation picked early (step 1,200) for MLM arms with lower ρ, so the model became the
  final checkpoint.
- Design fixed on 2026-10-17: 950 training ligands × 1 epoch (5,003 steps), final checkpoint, trained-ligand draw
  only; the contour replication stays out of the workflow and is recorded in the README. The metrics are info gain
  and recall@10%, each over all and over nonsynonymous fixations, plus nonsynonymous Spearman.
- The first 950 × 1 sweep (88 arms, from scratch) ran on a Lambda 8×A100 on 2026-10-17 (265/265 jobs, 4 h 38 min)
  and was promoted at c083512.

## 2026-10-17: plateau escape → base-then-fine-tune

A third finding, on 2026-10-17, changed the recipe to base-then-fine-tune.

- **From-scratch co-training escapes a plateau at random.** Every run reaches a validation info gain of about 1.12
  nats within 500 steps. Some then take off at a seed-dependent step (1,500–4,500), and others never do within the
  one epoch:

  | arms (from scratch) | escaped |
  |---|---|
  | pure MLM | 35/36 |
  | co-train λ = 0.3 | 4/5 |
  | λ = 0.4–0.6 | 1/3 |
  | λ ≥ 0.8 | 0/6 |

  So the from-scratch λ figure mixed escaped seeds (held-out-clade nonsyn info gain 1.1–1.5) with stuck ones (about
  0.84).
- **Why contour didn't show it.** Under contour's 100 × 8 regime both co-train seeds escape early (about step 700,
  during the second pass over the same trees). Contour's confounded draw would have hidden the difference anyway.
- **The budget test** (7 runs) fine-tuned the same recipe from converged MLM bases:
  - Seed sd of held-out-clade nonsyn info gain fell from 0.26 to 0.035 (λ = 0.3, 3 seeds).
  - The seed and the λ values that never escaped from scratch were above the plateau from step 500.
  - Every λ beat its from-scratch counterpart.
  - At matched compute, continued MLM gained almost nothing on held-out trajectory or ligand; the substitution
    objective drives the gains.

Budget-test numbers (held-out clade / trajectory / ligand nonsyn info gain):

| arm | clade | trajectory | ligand |
|---|---|---|---|
| λ 0.3 from scratch | 1.20 ± 0.26 | | |
| λ 0.3 on a raw MLM base (3 seeds) | 1.66 ± 0.035 | 0.76 | 0.80 |
| λ 0.8 on a raw base | 1.83 | 0.84 | 0.89 |
| λ 1 on a raw base | 1.78 | 0.85 | 0.88 |
| continued MLM (λ 0) on a raw base | 1.07 | 0.42 | 0.43 |
| λ 0.3 on an id83 base | 1.71 | 1.02 | 1.05 |

The thinned base was best by far on trajectory and ligand, and with an MLM base the λ optimum moves high. This led to
the fine-tune sweep: manifold `model.init_from` (trunk only; μ head, readout and optimizer fresh), manifold 9a9d958.

## 2026-10-18: the fine-tune sweep (A / B / C)

A = the 36 MLM bases (kept); B = fine-tunes of the `base_level` bases over the λ grid; C = fine-tunes of every other
level's bases at λ = 0 and λ\*. The design was sequential:

1. **Base.** `base_level` (94%) is the A level with the best held-out-trajectory nonsyn Spearman (0.271 ± 0.022).
   It is also best on held-out-trajectory nonsyn info gain (0.580, tied with 72%) and recall@10%.
2. **λ\*.** `interaction_lambda` is 0.4.
   - The pre-set rule, the B λ with the best mean held-out-trajectory nonsyn info gain, gave 0.2 at
     1.052 ± 0.033. Next came 0.4 (1.033), 0.6 (0.997), 0.8 (0.970) and 1 (0.947); continued MLM (λ = 0) reaches
     0.668.
   - 0.2's edge over 0.4 is within seed sd, though consistent across the 3 paired seeds (−0.009, −0.023, −0.026).
     So 0.4 was chosen for its clear held-out-clade gain: nonsyn info gain +0.08 nats in all 3 seeds, plus higher
     Spearman on every held-out level.

The C arms were added only after the B cards had fixed λ\*.

- `reference_mu_arm` became `ft-id94-lam-1-s0`; the A bases were re-carded with it (ρ identical to 5e-8).
- 72 fine-tunes ran on a Lambda 8×A100 in two passes (B, then C once λ\* was set; about 4 h), copied back and
  sha256-verified, then adopted at 75ac8f1.
- Checks:
  - All 42 λ > 0 fine-tunes were above the plateau at step 500 (minimum 1.205). The λ = 0 curves are on the MLM
    scale (~0.85) and aren't comparable.
  - Trajectory seed sd ≤ 0.057.
  - The worst clade spread is id61 λ 0.4 (sd 0.13), inherited from its bases.
- Interaction readout:
  - Co-training ≫ continued MLM at every level.
  - Co-train trajectory ρ is flat at ~0.55 from 94% identity down.
  - The raw base is worst on trajectory.
- Published at cd58978: all 108 arms to `s3://pegasus-model-weights/next-step-prediction/trellis/<run>/` with
  `model.pin.yaml`.
  - An earlier publish had died on a stale Snakemake lock; run `snakemake --unlock` first if a publish fails with
    LockException.
  - The superseded from-scratch `lam-*` / `cot-*` prefixes (52) were purged. The bucket is versioned, so the purge
    left delete markers. On 2026-10-19 the trellis prefix still held 130 noncurrent versions (1.4 GB) and 104
    delete markers. Deleting them by VersionId would free the space; this was offered but not done.

## Deviations from contour's recipe (as of the final design)

- λ is set directly. Contour resolved λ from a gradient-norm ratio r at init, so a nominal r gave a seed-dependent λ.
- The model is the final checkpoint. Contour picked the best validation information gain every 200 steps, which for
  pure-MLM arms selects early, noisy checkpoints.
- Training is one epoch over 950 ligands rather than 8 epochs over 100.
- The λ > 0 arms are fine-tunes of MLM bases (one more epoch) rather than trained from scratch, and the λ figure's
  λ = 0 point is continued MLM at the same compute.
- manifold's HF Trainer draws shuffled epochs; contour drew each batch independently.

## Open items

- The lattice figures use 1× (5,003-step) bases. The scaling sweep's long-budget control showed such bases are
  still improving, so revisit the lattice figures now that the scaling experiment is done.
- The 100 × 8 runs and pilots are on the shared GPU host under `~/nsp-trellis/trellis/data/{c100,c950}` (the host is on hold).
