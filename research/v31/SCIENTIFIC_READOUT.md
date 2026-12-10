# V3.1 scientific readout

December 5, 2026 · Frozen update 32 · Simulated optics study

## Executive summary

Manufacturing-aware GRPO improved unrestricted simulated manufacturing yield on the independent confirmation panel by **1.78 percentage points** over matched nominal-only GRPO and **5.54 points** over untouched Qwen3.5-4B. Both prespecified lineage-level comparisons passed their tests. The smaller comparison cleared the 0.05 threshold narrowly, with *p* = 0.04580. The effect sizes and their 95% intervals fell below the internal +5 and +10 point targets. JSON validity reached **99.78%** for the manufacturing-aware adapter.

The improvement over nominal-only RL persisted with the answer prefix supplied and after removing each one of the four challenge strata. Effects varied markedly across mechanisms. Alignment improved most, and the clearance-disagreement challenge regressed. The manufacturing-aware adapter scored below the physics heuristic and the oracle. The experiment supports a modest increment on this synthetic panel for this matched training pair. It leaves replication across training seeds, focus-specific transfer and physical manufacturing performance open. [Frozen protocol](PROTOCOL.md) · [Registered results](REPRODUCTION.md#preserved-archive)

Archive evidence referenced below is available at `outputs/v31/remote/{results,selection}.json`, `outputs/v31/release/scientific-evidence.json` and `outputs/v30/evidence.json`. See the [release inventory](../../release/PUBLISH.md) for archive and checksum locations.

## Primary endpoint

The panel contains 24 independently audited synthetic parent lineages, six per stratum. Each contributed two representative briefs and two challenge briefs. Both candidate orders and 24 seeded completions per order give 4,608 completions per arm. Each brief has the same weight within each lineage, and each lineage has equal weight. Invalid or nominally infeasible responses receive zero manufacturing yield. The two-sided tests flip paired lineage differences. The 95% intervals come from the registered within-stratum parent bootstrap with 10,000 replicates. The Qwen comparison followed the successful positive nominal-only comparison under the registered testing order.

| Arm | Unrestricted manufacturing yield | JSON validity | Nominally feasible per attempt |
|---|---:|---:|---:|
| Untouched Qwen | 78.43% | 95.23% | 89.50% |
| Nominal-only RL | 82.19% | 99.89% | 92.27% |
| Manufacturing-aware RL | **83.97%** | **99.78%** | **92.80%** |

| Manufacturing-aware contrast | Absolute gain | Relative gain | 95% CI, percentage points | Paired *p* | Internal target |
|---|---:|---:|---:|---:|---:|
| Versus nominal-only RL | +1.78 pp | +2.17% | [0.56, 3.08] | 0.04580 | +5 pp |
| Versus untouched Qwen | +5.54 pp | +7.07% | [3.77, 7.28] | 0.00052 | +10 pp |

Relative gain divides the absolute change by the comparator's yield. The nominal-only contrast was positive on 16 parents and negative on eight. Lineage effects ranged from −7.13 to +14.63 points, with a paired standard deviation of 4.23 points. The 24 units measure transfer across prescriptions for this fixed model pair. Both arms used training seed 17, so the intervals do not estimate uncertainty across retraining runs. [Receipt-derived evidence](REPRODUCTION.md#preserved-archive)

## Mechanisms and sensitivity

Each full stratum has 24 briefs across six lineages. The challenge-only rows use the 12 designated challenges per stratum. The representative subset pools the 48 representative briefs across all 24 lineages. All yields below use unrestricted attempts and the primary scoring rule. Individual rows are descriptive. The registered testing order applies to the pooled comparisons.

| Subset | Untouched Qwen | Nominal-only | Manufacturing-aware | Gain vs nominal | Gain vs Qwen |
|---|---:|---:|---:|---:|---:|
| Shape, full stratum | 85.28% | 88.74% | 90.45% | +1.71 pp | +5.17 pp |
| Alignment, full stratum | 79.60% | 87.04% | 93.07% | +6.03 pp | +13.47 pp |
| Clearance disagreement, full stratum | 67.15% | 67.54% | 66.30% | −1.24 pp | −0.85 pp |
| Profile reversal, full stratum | 81.67% | 85.44% | 86.06% | +0.62 pp | +4.39 pp |
| **Representative subset** | **91.12%** | **92.31%** | **94.37%** | **+2.06 pp** | **+3.25 pp** |
| Shape challenges | 79.10% | 85.39% | 87.15% | +1.76 pp | +8.06 pp |
| Alignment challenges | 69.82% | 80.59% | 91.06% | +10.47 pp | +21.24 pp |
| Clearance-disagreement challenges | 41.94% | 44.13% | 37.07% | −7.06 pp | −4.87 pp |
| Profile-reversal challenges | 72.05% | 78.14% | 78.97% | +0.83 pp | +6.92 pp |

The alignment gain was the strongest mechanism result. Removing the alignment challenges still left a positive pooled difference of +0.67 points. Removing the disagreement challenges increased the pooled difference to +3.24 points. The other exclusions gave +1.77 points without shape and +1.73 without reversal. Each exclusion retains the representative briefs. These are descriptive sensitivities. Grouping by the coarser power layout and stop definition produced **+2.24 points** over nominal-only across 21 groups, with 95% CI **[0.64, 4.02]** and *p* = **0.01324**. This grouping is a sensitivity check on the same observations.

The manufacturing-aware adapter had higher reversal-challenge yield, while its unrestricted selection of the nominated profile-specific winner was 9.90%, compared with 11.11% for nominal-only and 11.63% for Qwen. Forced pair-high probabilities were 41.62%, 40.99% and 47.94%, respectively. The results support a small gain in aggregate reversal-challenge yield. They leave systematic recognition of the nominated preference reversal unestablished. Four focus pools from four parents were retained in training, with one verified reward-bearing focus presentation. The confirmation panel has no dedicated focus stratum. [Receipt-derived evidence](REPRODUCTION.md#preserved-archive)

## Formatting, feasibility and selection

The unrestricted yield decomposes exactly into `P(valid JSON) × P(nominally feasible | valid) × mean simulated yield among feasible responses`. These conditional rates pool the selected responses. They differ in weighting from a mean of per-brief conditional rates.

| Arm | Valid attempts | Feasible among valid | Yield among feasible | Forced-prefix feasible-conditional yield |
|---|---:|---:|---:|---:|
| Untouched Qwen | 4,388 / 4,608 | 93.98% | 87.63% | 87.60% |
| Nominal-only RL | 4,603 / 4,608 | 92.37% | 89.07% | 88.75% |
| Manufacturing-aware RL | 4,598 / 4,608 | 93.00% | 90.49% | 89.97% |

| Gain in unrestricted yield | Validity contribution | Feasibility given validity | Yield among feasible | Total |
|---|---:|---:|---:|---:|
| Manufacturing-aware vs nominal-only | −0.09 pp | +0.56 pp | +1.31 pp | +1.78 pp |
| Manufacturing-aware vs Qwen | +3.79 pp | −0.86 pp | +2.61 pp | +5.54 pp |

Contributions average the marginal product change across all six replacement orders. This is arithmetic attribution on observed response distributions. Changes in which candidates meet nominal requirements can affect the conditional distributions, so these terms have no causal mediation interpretation. The independently registered forced-prefix probe normalizes the probabilities of the eight legal IDs after supplying the common answer prefix, then conditions on physically feasible IDs. That probe gives **+1.22 points** over nominal-only and **+2.37** over Qwen. It supports improved selection given a valid answer prefix for this panel. Its standalone significance was outside the registered tests. Forced-prefix feasible-conditional gains over nominal-only on challenge cases were +1.10 shape, +8.91 alignment, −1.17 disagreement, and +0.60 reversal points. Representative forced-prefix scores were near ceiling at 99.87% for manufacturing-aware and 99.79% for nominal-only. [Grading and probe implementation](evaluation.py) · [Receipt-derived evidence](REPRODUCTION.md#preserved-archive)

## Engineering controls and legacy transfer

| Confirmation comparator | Yield | Manufacturing-aware minus comparator |
|---|---:|---:|
| Uniform random over all eight starters | 69.23% | +14.74 pp |
| Maximum initial air clearance | 65.80% | +18.17 pp |
| Physics heuristic | 85.81% | −1.84 pp |
| Same-draw best candidate oracle | 98.49% | −14.53 pp |

The physics heuristic uses initial optical margins, throughputs and candidate sensitivity probes. The oracle uses scoring-draw outcomes to choose a candidate and marks an in-panel ceiling subject to Monte Carlo optimism. These differences were descriptive. The engineering baselines and the learned policy share the simulator and fixed candidate pools. [Registered results](REPRODUCTION.md#preserved-archive)

The 24 legacy development briefs used the original prompts and archived historical scoring and were rescored with the existing fresh 32-draw labels. The fresh analysis uses the same model responses. It probes draw sensitivity independently of sampling. This legacy set is historically inspected development evidence.

| Arm | Historical yield | Fresh yield | Historical threshold passes | Fresh threshold passes | Validity on both label streams |
|---|---:|---:|---:|---:|---:|
| Untouched Qwen | 40.58% | 37.91% | 38.54% | 27.08% | 96.61% |
| Nominal-only RL | 47.67% | 45.05% | 45.83% | 31.51% | 99.48% |
| Manufacturing-aware RL | 48.38% | 45.75% | 48.18% | 32.55% | 99.22% |

The yield lead over nominal-only was +0.71 points historically and +0.70 on the fresh labels. The lead over Qwen was +7.80 and +7.85 points. Across the five legacy manufacturing contrasts, the reported feasible-conditional yields for Qwen, nominal-only and manufacturing-aware were 67.47%, 70.34%, 70.69% historically and 55.27%, 60.12%, 60.08% fresh. Those contrasts give weak evidence for incremental selection on legacy, with the fresh conditional difference approximately zero. [Registered results](REPRODUCTION.md#preserved-archive) · [Fresh legacy evidence](REPRODUCTION.md#preserved-archive)

## Training dynamics and checkpoint choice

The training journals cover 64 optimizer updates and 512 matched prompt groups per arm, with 64 draws per group from the importance-corrected behavior distribution. Both arms used the same syntax objective on two rows per update. The manufacturing gradient was nonzero in all 244 reward-bearing groups in the manufacturing-aware arm, including 172 new and 72 historical presentations. It was zero in the nominal-only arm. This verifies that the intended reward term contributed a live gradient during training.

| Update window | Nominal policy yield | Manufacturing policy yield | Nominal behavior-sample yield | Manufacturing behavior-sample yield | Manufacturing gradient L1 per group |
|---|---:|---:|---:|---:|---:|
| 1–32 | 74.01% | 75.76% | 71.84% | 72.70% | 0.02141 |
| 33–48 | 76.55% | 77.29% | 73.00% | 73.51% | 0.02596 |
| 49–64 | 77.17% | 80.52% | 74.09% | 76.26% | 0.02542 |

Policy yield is replayed on scheduled training briefs using the pre-update temperature-2 distribution over legal digits and the recorded training labels. The behavior estimate uses the actual 64 sampled IDs per group. The scheduled pools differ across windows, so the rise in those scores may reflect both model changes and task mix. The policy's average largest legal-action probability changed from 52.17% to 36.72% for nominal-only and from 62.00% to 52.87% for manufacturing-aware. Average effective syntax weights were 0.0975 and 0.0989 for the first 32 updates and 0.1 in both later windows. The journal audit verified the registered bound in output-logit space.

| Matched update | Nominal calibration yield | Manufacturing calibration yield | Mean of both | JSON validity nominal / manufacturing | Clearance conditional nominal / manufacturing |
|---|---:|---:|---:|---:|---:|
| **32, frozen** | 92.97% | 95.57% | **94.27%** | 100.00% / 99.22% | 92.06% / 97.76% |
| 48 | 83.33% | 95.57% | 89.45% | 100.00% / 99.48% | 82.96% / 98.23% |
| 64 | 87.18% | 76.00% | 81.59% | 99.74% / 99.74% | 82.76% / 96.97% |

All three doses met the registered validity and clearance guards. Update 32 ranked first on mean calibration yield and was frozen before independent confirmation. Manufacturing-aware clearance was 1.66 points below the V3.0 reference of 99.42%, within the registered three-point retention tolerance. The decline at update 64 on repeated calibration, despite stronger training-window scores, is consistent with weaker held-out performance at that dose. The design cannot identify overfitting as the cause or compare final confirmation performance at other doses. [Selection receipt](REPRODUCTION.md#preserved-archive) · [Training calculations](release/readout.py)

## Claim strength

- **Supported.** At the frozen update 32, this manufacturing-aware run improved unrestricted simulated yield on the registered independent panel over both comparators, exceeded the JSON-validity target, and met the clearance retention guard. The increment over nominal-only also appears in the forced-prefix feasible-conditional probe and retains a positive sign under all registered stratum exclusions.
- **Suggestive.** The evidence points to improved prescription selection beyond formatting, with a particularly large alignment signal and a modest representative-subset advantage. The mechanism samples are small. The relative contributions are descriptive and the nominal-only result is close to the significance threshold. Legacy draw sensitivity, overlap among failure modes, and the decline after update 32 add context for interpretation.
- **Unsupported.** The internal +5 and +10 point gains, mechanism-wide improvement, focus-specific generalization, accurate identification of every tolerance-profile reversal, superiority over the physics heuristic, repeatability across training seeds, and claims about physical production lots or the original reserved final panel.

The exact results, calculations, source dependencies, and adapter checks are recorded in the [reproduction notes](REPRODUCTION.md). The [reserved final plan](RESERVED_FINAL_PLAN.md) describes the distinct evaluation and its missing input evidence.
