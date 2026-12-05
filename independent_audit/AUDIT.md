# Independent audit: StBR vs SPOT, hopper-medium-v2, Table 5 (normalized score vs data fraction)

Scope: 70 runs from `raw_logs_clean.tar.gz` (StBR and SPOT × {100, 50, 25, 10, 5, 1}% × seeds 0–4, plus
the SPOT "official full-data VAE" ablation at 5% and 1%). Everything below comes from
`analyze.py` (standard library only), which parses scores from the `train.log` files. `results.json` is used
only as a cross-check. I wrote this report from the raw data and the code (`repro/` plus the authors' StBR
and SPOT repos at the pinned commits), without reading the team's results docs or PR descriptions.

Reproduce: `python3 independent_audit/analyze.py --logs raw_logs_clean.tar.gz --out independent_audit`
→ `runs.csv` (one row per run), `summary.csv` (one row per method × fraction), with stdout saved as
`analysis_output.txt`.

Conventions: scores ×100. A run counts as **killed** if it has fewer than 100 (StBR) or 200 (SPOT) evals.
Killed runs are excluded from mean/std (ddof=1) and counted separately. "±2sd" asks whether the paper mean lies
within our mean ± 2 std. "range" asks whether it lies within our [min, max]. `p` is a Welch t-test of our cell
against the paper cell, assuming 5 paper seeds (the paper's seed count is not given). Use `p` only as a rough guide.

## 1. Results under three checkpoint rules (surviving seeds)

### Final checkpoint (last eval)

| data | StBR ours [min–max] | StBR paper | ±2sd / range / p | SPOT ours (n alive) [min–max] | SPOT paper | ±2sd / range / p |
|---|---|---|---|---|---|---|
| 100% | 95.3 ± 11.4 [75.6–102.4] | 100.9 ± 1.0 | Y / Y / 0.33 | 85.5 ± 8.9 (5) [73.3–93.6] | 86.0 ± 8.7 | Y / Y / 0.93 |
| 50% | 89.3 ± 14.7 [64.7–100.5] | 100.4 ± 1.2 | Y / Y / 0.17 | 94.9 ± 5.1 (3) [89.1–98.4] | 83.2 ± 14.0 | N / N / 0.15 |
| 25% | 69.1 ± 32.8 [16.7–97.6] | 99.5 ± 1.5 | Y / N / 0.11 | 84.1 ± 12.8 (4) [67.0–97.1] | 83.6 ± 6.2 | Y / Y / 0.95 |
| 10% | 86.5 ± 19.6 [53.1–100.4] | 97.2 ± 4.1 | Y / Y / 0.29 | 79.1 (1) | 72.9 ± 4.5 | – |
| 5% | 88.7 ± 10.6 [75.3–97.5] | 78.2 ± 2.7 | Y / Y / 0.09 | 10.5 (1) | 44.1 ± 15.0 | – |
| 1% | 53.0 ± 6.5 [44.6–59.8] | 65.6 ± 14.5 | Y / N / 0.13 | none survive (0) | 38.8 ± 19.0 | – |

### Best checkpoint (max over evals)

| data | StBR ours [min–max] | StBR paper | ±2sd / range / p | SPOT ours (n alive) [min–max] | SPOT paper | ±2sd / range / p |
|---|---|---|---|---|---|---|
| 100% | 102.0 ± 0.4 [101.4–102.4] | 100.9 ± 1.0 | N / N / 0.07 | 99.2 ± 2.4 (5) [95.4–101.0] | 86.0 ± 8.7 | N / N / 0.03 |
| 50% | 101.2 ± 0.3 [100.8–101.6] | 100.4 ± 1.2 | N / N / 0.22 | 100.7 ± 0.2 (3) [100.5–100.9] | 83.2 ± 14.0 | N / N / 0.05 |
| 25% | 101.4 ± 0.5 [100.8–102.0] | 99.5 ± 1.5 | N / N / 0.04 | 97.1 ± 7.7 (4) [85.5–101.3] | 83.6 ± 6.2 | Y / N / 0.03 |
| 10% | 100.7 ± 0.6 [99.8–101.2] | 97.2 ± 4.1 | N / N / 0.13 | 96.1 (1) | 72.9 ± 4.5 | – |
| 5% | 98.4 ± 1.9 [95.3–100.3] | 78.2 ± 2.7 | N / N / <0.001 | 79.7 (1) | 44.1 ± 15.0 | – |
| 1% | 71.9 ± 11.3 [59.6–88.9] | 65.6 ± 14.5 | Y / Y / 0.47 | none survive (0) | 38.8 ± 19.0 | – |

### Last-5 (mean of the last 5 evals: last 50k steps for StBR, last 25k for SPOT)

| data | StBR ours [min–max] | StBR paper | ±2sd / range / p | SPOT ours (n alive) [min–max] | SPOT paper | ±2sd / range / p |
|---|---|---|---|---|---|---|
| 100% | 97.1 ± 6.0 [86.5–100.8] | 100.9 ± 1.0 | Y / N / 0.24 | 85.5 ± 8.3 (5) [74.2–93.6] | 86.0 ± 8.7 | Y / Y / 0.93 |
| 50% | 89.3 ± 11.3 [75.6–100.7] | 100.4 ± 1.2 | Y / Y / 0.09 | 92.3 ± 1.1 (3) [91.7–93.6] | 83.2 ± 14.0 | N / N / 0.22 |
| 25% | 69.2 ± 25.4 [38.5–97.2] | 99.5 ± 1.5 | Y / N / 0.06 | 80.3 ± 11.1 (4) [67.0–93.3] | 83.6 ± 6.2 | Y / Y / 0.62 |
| 10% | 88.3 ± 17.4 [58.3–99.2] | 97.2 ± 4.1 | Y / Y / 0.32 | 80.0 (1) | 72.9 ± 4.5 | – |
| 5% | 87.3 ± 11.1 [69.7–97.5] | 78.2 ± 2.7 | Y / Y / 0.14 | 23.6 (1) | 44.1 ± 15.0 | – |
| 1% | 53.4 ± 10.0 [41.8–65.8] | 65.6 ± 14.5 | Y / Y / 0.16 | none survive (0) | 38.8 ± 19.0 | – |

### Killed seeds (SPOT kill switch `Q.mean() > 1e4`; StBR has none)

| SPOT variant | 100% | 50% | 25% | 10% | 5% | 1% |
|---|---|---|---|---|---|---|
| main (subset VAE), killed / 5 | 0 | 2 (s1 @55 evals, s2 @5) | 1 (s2 @5) | 4 (s1 @4, s2 @6, s3 @26, s4 @26) | 4 (s0 @17, s1 @8, s2 @4, s3 @33) | **5** (s0 @25, s1 @3, s2 @4, s3 @21, s4 @6) |
| official full-data VAE, killed / 5 | | | | | 3 (s0 @33, s1 @4, s2 @5) | 4 (s1 @4, s2 @4, s3 @33, s4 @5) |

Totals: 16 of 30 main SPOT runs and 7 of 10 ablation runs were killed. All 30 StBR runs completed 100/100 evals.
Every killed run has the launcher status `exited code=0`, and every full-length run has `completed`. In
SPOT's training path, `exit(0)` is called only by the kill switch, so all 23 early exits are critic-divergence
kills (`results.json` labels all 70 runs `completed`).

Ablation, surviving seeds (official VAE): 5% final 71.1 ± 7.2 (n=2), best 95.3 ± 9.4. 1% final 45.2 (n=1), best 54.6.

### Runs whose best minus final exceeds 30 points

| run | best (step) | final | drop | note |
|---|---|---|---|---|
| stbr_f0.5_s3 | 101.2 (680k) | 64.7 | 36.5 | completed |
| stbr_f0.25_s0 | 100.8 (160k) | 60.7 | 40.1 | completed |
| stbr_f0.25_s1 | 101.8 (650k) | 16.7 | 85.1 | completed |
| stbr_f0.1_s2 | 99.8 (190k) | 53.1 | 46.7 | completed |
| spot_f0.05_s4 | 79.7 (20k) | 10.5 | 69.2 | completed (the only 5% SPOT survivor) |
| spot_f0.5_s1 | 99.1 (110k) | 0.9 | 98.2 | killed @55 evals |
| spot_f0.1_s3 / s4 | 45.0 / 54.6 | 4.7 / 0.7 | 40.3 / 53.9 | killed @26 |
| spot_f0.05_s0 / s1 / s3 | 51.8 / 52.9 / 53.8 | 10.3 / 2.3 / 8.0 | 41.5 / 50.6 / 45.8 | killed @17 / 8 / 33 |
| spot_f0.01_s3_officialvae | 36.0 (20k) | 0.7 | 35.3 | killed @33 |

StBR runs are not collapsing outright; in some seeds they slowly drift down late in training. Among StBR runs at 10% data or more, 6 of 20
end below 80 even though all 20 reach ≥ 99.8 at some point. Besides the four above, these are stbr_f1.0_s4
(best 101.4, final 75.6) and stbr_f0.25_s2 (best 102.0, final 76.9).

## 2. Comparison with the paper and which checkpoint rule fits

Scorecard over cells with ≥ 2 surviving seeds:

| method | rule | paper in ±2sd | paper in range | mean abs. diff from paper | our std / paper std |
|---|---|---|---|---|---|
| StBR | final | 6/6 | 4/6 | 13.5 | 9.1× |
| StBR | best | 1/6 | 1/6 | 5.7 | 0.4× |
| StBR | last-5 | 6/6 | 4/6 | 12.6 | 6.9× |
| SPOT | final | 2/3 | 2/3 | 4.2 | 1.1× |
| SPOT | best | 1/3 | 0/3 | 14.7 | 0.5× |
| SPOT | last-5 | 2/3 | 2/3 | 4.3 | 0.9× |

How to read this: the "±2sd" check is weak when our spread is large. StBR passes 6/6 under final and last-5
only because our seed std is 7–9× the paper's.

- **StBR**: the paper's level *and* spread at 100/50/25/10% (≈97–101, std 1.0–4.1) look like our
  **best-checkpoint** numbers (100.7–102.0, std 0.3–0.6). The paper is 0.8–3.5 points below our best, which fits
  given that a max over 100 noisy 10-episode evals is biased upward. At 1%, best matches as well (71.9 ± 11.3 vs 65.6 ± 14.5).
  Under final or last-5, our StBR at ≥ 10% has std 6–33 because of the late drifts above. That spread is far
  wider than the paper's 1.0–1.5 at ≥ 25%. **5% matches no rule**: we score 87–98 under every rule, against
  78.2 ± 2.7 in the paper (best-rule p < 0.001). So no single rule reproduces the whole StBR column. Best fits
  5 of 6 cells in level, and 5% is a 10–20 point positive outlier on our side.
- **SPOT**: where a comparison is possible (≥ 25%), the paper is consistent with **final / last-5**, not best.
  At 100% we get 85.5 ± 8.9 against 86.0 ± 8.7. Under best we get 99.2 ± 2.4, and the paper value is far outside it. The paper's
  100% SPOT cell equals SPOT's own published hopper-medium-v2 result (SPOT paper, Table 2: 86.0 ± 8.7 over 10
  seeds), so it was probably copied rather than re-run. Our matching value therefore validates our SPOT setup at full data.
  At ≤ 10% no rule can be checked, because 13 of 15 seeds were killed.
- One inference, not proven: if StBR was reported near its peak and SPOT at the end of training,
  the comparison at high fractions is tilted toward StBR. A plain alternative is that the authors' StBR runs did
  not show the late drift we observe.

## 3. Verdict

**(a) Reported StBR numbers: partially reproduced.** All 20 StBR runs at ≥ 10% data reach expert-level scores
(best ≥ 99.8), so the paper's ≈ 97–101 is attainable. Its tight spreads only appear if checkpoints are
selected by peak score. Under final or last-5, means are 69–97 with std 6–33, because 6 of those 20 runs drift
down late in training. At 5% we beat the paper under every rule (final 88.7 ± 10.6, best 98.4 ± 1.9, vs
78.2 ± 2.7). At 1%, best matches (71.9 vs 65.6) but final and last-5 are about 12 points lower (53.0 ± 6.5, outside our
range for final). We also could not verify that β=0.003 actually reached the trainer at 5% and 1% (section 5).

**(b) Reported SPOT numbers: partially reproduced, and not reproduced in the low-data cells that carry
the claim.** At 100% (85.5 ± 8.9) and 25% (84.1 ± 12.8, n=4) the final-rule numbers match. At 50% we are
higher (94.9 ± 5.1, n=3, vs 83.2 ± 14.0), which is within the paper's own spread. At 10%, 5% and 1%, SPOT
as configured here diverges in 4/5, 4/5 and 5/5 seeds, so no mean ± std can be formed. The single survivors
score 79.1 at 10% and 10.5 at 5%. The paper's 72.9 / 44.1 / 38.8 imply SPOT trains stably at those sizes, and we do not see that.
Even with killed seeds kept and scored at their best eval before the kill, we get 39.5 / 47.8 / 14.1.

**(c) "StBR beats SPOT and degrades gracefully": partially reproduced.**
- Reproduced, and with a wider gap than the paper reports: at ≤ 10% StBR completes every run (final 86.5 / 88.7 / 53.0)
  while SPOT mostly diverges.
- Not reproduced at 50% and 25% on surviving-seed final scores: there SPOT is higher (94.9 vs 89.3 and
  84.1 vs 69.1). Under best, StBR leads SPOT by only 0.5–4.6 points at ≥ 10%, which is within noise. If killed
  SPOT seeds are counted as failures (scored at their last eval), StBR wins at every fraction from 50% down,
  though only narrowly at 25% (69.1 vs 67.4).
- "Graceful degradation" holds for peak performance (best ≥ 98 down to 5%, then 72 at 1%). It does not
  hold for the final checkpoint, which is non-monotonic, with 25% the worst cell (69.1) because of late drift, not data size.
- Caveat: SPOT was run with its full-data λ=0.1 at every fraction. The SPOT paper tunes λ per dataset (see
  section 4), so the size of the gap at ≤ 10% is measured against an untuned baseline.

## 4. Why SPOT dies so fast at 5% and 1%

Evidence from the logs (seed × fraction outcome; `K<n>` = killed after n evals; `*` = first eval is a
7-step fall, i.e. a degenerate policy already at 5k steps):

| seed | 100% | 50% | 25% | 10% | 5% | 1% | 5% offVAE | 1% offVAE |
|---|---|---|---|---|---|---|---|---|
| s0 | ok | ok | ok | ok | K17 | K25 | K33 | ok |
| s1 | ok* | K55* | ok* | K4* | K8* | K3* | K4* | K4* |
| s2 | ok* | K5* | K5* | K6* | K4* | K4* | K5* | K4* |
| s3 | ok | ok | ok | K26 | K33 | K21 | ok | K33 |
| s4 | ok* | ok* | ok* | K26* | ok* | K6* | ok* | K5* |

1. **There are two failure modes.** (i) *Instant kills* (3–8 evals, i.e. 15–40k gradient steps) happen only in
   seeds 1, 2 and 4. In those seeds the policy at the first eval already falls after 7 steps (normalized score
   0.008) **at every data fraction, including 100%, and with either VAE**. SPOT seeds torch before building the
   networks, so actor and critic initialization depend only on the seed and are identical across fractions.
   The degenerate start is therefore tied to the seed and the initialization, not to the subset. At 100% these seeds
   recover by evals 3–5. With less data they usually don't recover before Q passes 1e4. (ii) *Slow kills* (17–33
   evals) happen in seeds 0 and 3, which learn normally to ≈ 50 and then diverge, only at ≤ 10% data. The
   one completed 5% run (s4) also collapses from 79.7 to about 10.
2. **The kill is real divergence, not a hair trigger.** Hopper rewards are a few units per step, so with γ = 0.99
   a realistic Q is at most a few hundred. Q > 1e4 is a blow-up of more than 25×. SPOT's TD3 critic has no value
   clipping (StBR clips targets to `[Vmin, Vmax]` derived from the reward range, `clip_v=True`), and its actor loss
   `-Q/mean|Q| + λ·ELBO` uses λ = 0.1. A plausible mechanism, which can't be confirmed because Q traces are only in the
   tensorboard files and not in the tarball: with few states, the critic's extrapolation error on
   out-of-support actions is unchecked. Early on, |Q| ≈ 0, so the normalized Q term outweighs the λ = 0.1 support
   penalty and the actor saturates to extreme actions (the 7-step falls). The bootstrapped targets on those actions
   then run away.
3. **Setup checks on our side:**
   - *VAE*: the subset VAE is heavily over-trained at small fractions (100k iterations × batch 256 is about 2,600
     epochs over 9.8k transitions at 1%, and about 500 at 5%; no validation split, no weight decay). However, the
     authors' official full-data VAE fails almost as often (7/10 killed vs 9/10), with the same seeds dying
     instantly. The VAE is not the main cause, though survivors with the official VAE score better (5%: 71.1 vs 10.5).
   - *Normalization*: states are normalized with subset statistics, and the same statistics are used for the
     subset VAE, the policy, and evaluation (`replay_buffer.normalize_states()` → `eval_policy(..., mean, std)`).
     This is consistent. The official-VAE ablation adds a small train/test statistics mismatch, which does not
     change the outcome.
   - *Subsetting*: transition counts match the published recipes exactly. StBR and SPOT received identical subsets
     per (fraction, seed). Subsets are whole trajectories, and `terminals`/`timeouts` are handled by
     `d4rl.qlearning_dataset` before masking, so no transitions cross trajectory boundaries. I found no defect.
   - *Hyperparameters*: all of SPOT's settings are the authors' `configs/offline/hopper-medium.yml` (λ = 0.1)
     plus their defaults. That λ was tuned **for the full dataset**. The SPOT paper tunes λ per dataset from
     {0.05, 0.1, 0.2, 0.5, 1, 2} using online evaluation. The repro did not re-tune λ for the subsets, and the
     StBR paper does not say whether its authors did. This is the most likely protocol difference behind the
     paper's finite SPOT numbers at ≤ 10%. A larger λ would strengthen the support constraint exactly where
     extrapolation error is worst.
   - *Software*: PyTorch 2.4.1 and mujoco-py 2.1.2.14 (MuJoCo 2.1) instead of SPOT's pinned PyTorch 1.10.0 and
     mujoco-py 2.0.2.13. Since the 100% SPOT result matches the published 86.0 ± 8.7, this is unlikely to matter.

   **Diagnosis:** the fast divergence is inherent to SPOT as released, run with its full-data hyperparameters.
   It comes from an unclipped TD3 critic and a seed-determined degenerate early policy that is already visible
   at 100%. I found no bug in our VAE, normalization or subsetting. It is plausibly *avoidable* by re-tuning λ
   per subset, as SPOT's own protocol does. Without that, the ≤ 10% SPOT cells measure an untuned baseline.
   Testing this needs a λ sweep at 5% and 1%, which was out of scope (no training was launched).

## 5. Data sanity

- **Completeness**: 140 files, 70 run ids, all expected, every run with both a log and `results.json`. All runs:
  Tesla T4, StBR `c47ebe2`, SPOT `4be91cc`, d4rl `4aff6f8`, `max_timesteps` 1e6, `vae_iters` 1e5.
- **Duplicates / truncation**: no two logs are identical, and no two runs share even one identical eval (compared
  on the 10 per-episode returns). Three groups of runs have identical *score* sequences, all made of 7-step falls
  printing 0.008, with different returns. Every log has one header, one `Dataset size` line and one `[launch]`
  line. No run has more evals than expected. The early-ending runs are exactly the 23 kill-switch exits. Nothing
  is cut off mid-line: each ends with a complete eval block followed by the `[launch]` line.
- **Internal consistency**: every printed score equals the D4RL-normalized mean of its 10 printed episode returns
  (hopper reference −20.27 / 3234.3, max error 0.0005). `results.json` `eval_history`, `final_score` and
  `best_score` match the logs exactly. Wall-clock times are plausible (StBR about 2.5 h, full SPOT about 1.75 h, killed runs minutes).
- **n_transitions**: same for StBR and SPOT per (fraction, seed). 50%: 495,298–506,504. 25%: 246,473–254,227. 10%:
  98,725–102,920. 5%: 48,372–50,604. 1%: 9,068–10,271. That is roughly 0.91–1.03× the nominal fraction, as expected
  when sampling whole trajectories (22 and 109 of 2,186 trajectories at 1% and 5%). 50%, 5% and 1% match
  `repro/subsets/` exactly. 25% and 10% recipes are not in `repro/subsets/`, so they could not be checked
  against a recipe (the sizes are seed-consistent between methods). At **100%**, runs used 999,998 transitions,
  whereas `repro/subsets/subset_f1.0_*.json` lists 999,905. `launch.py` does not patch the loader when
  fraction = 1.0, so the f1.0 recipe files describe a dataset that was not used. The difference (93 rows of the
  final unterminated trajectory) is harmless, but the recipes are misleading.
- **Nested subsets**: for a given seed, the 1% ⊂ 5% ⊂ 50% trajectory sets are nested (same permutation, a longer
  prefix each time), and all 100% runs see the same data. Cells are therefore correlated across fractions
  through the seed. Seed 2, for example, is bad for SPOT everywhere except 100%.
- **β**: `stbr_beta` = 0.001 at 100% and 50%, and 0.003 at 5% and 1%, as intended. It is **missing** at 25% and 10%,
  whose `results.json` use an older schema (no `vae_source`, no `stbr_beta`). The authors' default is 0.001,
  which is the intended value there. Caveat: `stbr_beta` is computed by `modal_app.stbr_beta()` and written to
  `results.json`. It is not read back from the trainer. The trainer's `args.json` is under `runs/` on the
  volume and not in the tarball, so whether `--beta 0.003` actually reached StBR cannot be confirmed from this
  data. The code path (`stbr_beta_extra` → `launch.py --extra_args` → StBR argparse `--beta`) looks correct.
- **Reruns**: `spot_f0.25_s2` and `spot_f0.1_s4` use the newer schema, unlike the rest of their cells, so they are
  reruns. Both still end killed (5 and 26 evals), so there is no sign of cherry-picking. The original attempts
  are not in the tarball, so I can't tell why they were rerun.
- **Minor**: `subset_loader.py` prints a `[subset] …` line before `Dataset size`, but it appears in no log, even
  though the runtime copies downloaded from the HF dataset repo are byte-identical to `repro/`. Most likely the
  log cleaning removed it. A few tqdm remnants survived the cleaning, which is harmless. `results.json` reports
  `status: completed` for killed runs, so `n_evals` (or the launcher line) must be used to detect kills.

## Limitations

5 seeds per cell. The paper's seed count is unknown, so `p` values are rough. No Q, critic-loss or VAE
traces (tensorboard and `vae.log` are not in the tarball), so the divergence mechanism in section 4 is
inferred from eval behaviour and code, not observed directly. The "best" rule is optimistic by
construction: it is the max of 100–200 noisy 10-episode evals.
