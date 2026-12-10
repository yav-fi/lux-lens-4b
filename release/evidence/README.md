# Recorded success and failure on one V3.1 training task

The manufacturing-aware arm sampled both actions in the first prompt group of optimizer update 4 for `train-2f3241229322-cohort81091-spec000-v31-alignment-limited`. The prompt presents eight lens starters and the numerical alignment-limited tolerance process. [Exact user prompt](training-prompt.txt) · [Raw evidence and prompt tokens](training-trajectories.json)

Training supplied the JSON answer prefix and sampled only the digit. The JSON examples below serialize the recorded choices for readability. There was no free-form response to parse. Both digits identify legal candidates and their serialized objects pass the JSON contract. Thinking mode was disabled. The investigator notes describe physical labels and observed decisions.

| Displayed ID | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original ID | 1 | 3 | 2 | 4 | 5 | 6 | 7 | 8 |
| Frozen outcome | High | High | High | Low | Infeasible | High | High | High |

| Recorded result | Successful draw #1 | Failed draw #19 |
|---|---:|---:|
| Serialized sampled choice | `{"starter_id": 1}` | `{"starter_id": 5}` |
| Nominally feasible after refinement | Yes | No |
| Simulated builds passing, construction / training | 8/8 and 16/16 | Draws skipped after nominal failure |
| Nominal reward | 1.000000 | 0.030789 |
| Certified tier bonus | +0.064286 | 0 |
| V3.1 manufacturing-aware training reward | **1.064286** | **0.030789** |
| Historical continuous-yield scalar, shown for comparison | 1.000000 | 0.001232 |

**Investigator analysis.** The first choice met the nominal constraints and passed every cached training build for the specified profile. It belonged to the certified high tier. The cut's fresh minimum gap was 0.4375. The cap gives a bonus multiplier of 0.45. Six of seven feasible starters were high, so the bonus was 0.45 × (1 − 6/7). The other choice left the refined working f-number at 9.78964, outside the target of 7.18139 ± 1.14902. The nominal near-miss term remained active and the manufacturing bonus was zero. The simulator skipped manufacturing draws for that candidate. Neither observation implies what the model inferred about the candidates.

The raw evidence includes the recorded group and both cached outcomes. The original journal is in the closed-study archive at `outputs/v31/remote/yield/update-004.json` with SHA-256 `d4e03bdd732658638714e64860a5f4b83571c3bd61ac03d098cea76414e4acda`.
