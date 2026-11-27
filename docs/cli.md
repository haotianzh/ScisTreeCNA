# Command-line interface

Installing ScisTreeCNA adds the `scistreecna` command to your `PATH`. The command reads a CSV file, runs the same inference procedure as the Python API, and writes the inferred tree and genotype matrix to disk. It is suitable for individual analyses and batch jobs. Use the [Python API](tutorials/usage.ipynb) if you need the tree object or the total copy-number event mappings.

## Basic usage

```bash
scistreecna --input ./examples/test_data_reads.csv --output test_output
```

This command produces two files:

| File | Contents |
| :--- | :--- |
| `test_output_tree.txt` | Inferred cell lineage tree in Newick format |
| `test_output_genotype.txt` | Called binary genotype matrix as tab-separated integers, with sites as rows and cells as columns |

With `--events` or `--allele-specific`, a third file, `test_output_events.tsv`, lists the mutation and copy-number events on every branch, each with its posterior probability (see [Branch events](#branch-events)).

The CLI accepts both total copy-number input (`ref|alt|cn`) and allele-specific copy-number input (`ref|alt|cn_maj|cn_min`). It detects the format automatically. See the [input-format guide](tutorials/input.ipynb) for details.

## Options

```text
usage: scistreecna [-h] --input INPUT [--output OUTPUT] [--cn-min CN_MIN]
                   [--cn-max CN_MAX] [--ado ADO] [--seq-error SEQ_ERROR]
                   [--af AF] [--max-iter MAX_ITER] [--cn-noise CN_NOISE]
                   [--tree-batch TREE_BATCH] [--node-batch NODE_BATCH]
                   [--verbose] [--allele-specific]
                   [--genotype {final,placement}] [--events]
                   [--event-min-posterior EVENT_MIN_POSTERIOR]
                   [--cn-per-segment CN_PER_SEGMENT]
```

### Input and output

`--input`, `-i`
: Path to the input CSV file. Required.

`--output`, `-o`
: Prefix used for the output files: `{prefix}_tree.txt`, `{prefix}_genotype.txt` and, with `--events` or `--allele-specific`, `{prefix}_events.tsv`. Default: `output`.

### Model parameters

`--cn-min`
: Minimum copy number allowed in the generalized-genotype state space. Must be greater than `0`. Default: `1`.

`--cn-max`
: Maximum copy number allowed in the state space. Default: `5`. Together, `--cn-min` and `--cn-max` determine the number of possible states and the computational cost. See the [performance guide](performance.md).

`--ado`
: Allelic dropout rate. Default: `0.1`.

`--seq-error`
: Sequencing error rate. Default: `0.01`.

`--cn-noise`
: Copy-number noise. Default: `0.05`. For clone-averaged copy numbers, consider increasing this value to approximately `0.5`.

`--af`
: Expected mutant-allele frequency at a heterozygous site. Default: `0.5`.

`--allele-specific`
: Use the allele-specific JSC-AS model, which tracks the two parental copies separately, and write the copy-number events of every branch to `{prefix}_events.tsv`. The input can be total (`ref|alt|cn`) or allele-specific (`ref|alt|cn_maj|cn_min`) copy numbers. With total copy numbers its likelihood is identical to that of the default model; allele-specific copy numbers are needed to tell the two parental copies apart. Disabled by default.

`--genotype`
: How the binary genotype matrix is called. `final`: a cell is mutant if its decoded genotype still contains a mutant copy, so cells that later lost all mutant copies are called wild type. `placement`: every cell below the branch carrying the mutation is called mutant. Default: `final`.

`--events`
: Write the events on every branch and site, with their posterior probabilities, to `{prefix}_events.tsv`. With the default model the events are given in terms of mutant and wild-type copies; with `--allele-specific` the file is always written and the gains and losses of wild-type copies are also assigned to a parental homolog. Disabled by default.

`--event-min-posterior`
: Used with `--events` or `--allele-specific`. Only events whose posterior probability is at least this value are written to `{prefix}_events.tsv`. Default: `0` (all events are written).

`--cn-per-segment`
: Path to a text file with one segment id per line, one line per site, in the same order as the rows of the input file. Sites with the same id share one copy-number call (for example, SNVs in the same called segment). The copy number of each segment is then used for its first site only and set to missing for the others, so the same call is not counted several times. Recommended when several SNVs fall in one copy-number segment. Not set by default.

### Search and performance

`--max-iter`
: Maximum number of NNI local-search iterations. A value of `0` runs the search until convergence. Default: `0`.

`--tree-batch`
: Number of candidate trees evaluated together on the GPU. Larger values can improve speed but require more GPU memory. Default: `64`.

`--node-batch`
: Retained for API compatibility; it has no effect in the current implementation. Default: `64`.

`--verbose`
: Print local-search progress. Disabled by default.

:::{note}
The default `--tree-batch` value of `64` is conservative. Larger GPUs may support higher values and faster inference. Use `estimate_batch_sizes` to select a value that fits in memory, as described in the [performance guide](performance.md).
:::

## Branch events

```bash
scistreecna --input reads.csv --output out --events                                  # JSC model
scistreecna --input reads_allele_specific.csv --output out --allele-specific         # JSC-AS model
```

Both commands write `out_events.tsv`, with one row per event and the columns:

| Column | Contents |
| :--- | :--- |
| `branch_to_node` | Node at the lower end of the branch on which the event occurs |
| `cells_below` | Cells below that branch, comma-separated |
| `site` | Site name |
| `event` | Event type (below) |
| `copies` | Number of copies gained or lost |
| `state_parent`, `state_child` | Decoded states at the two ends of the branch: `(g0, g1)` = (wild-type copies, mutant copies) for the JSC model, `(c_M, c_O, g1)` = (copies of the homolog carrying the mutation, copies of the other homolog, mutant copies) for the JSC-AS model |
| `posterior` | Posterior probability that an event of this type occurs on this branch at this site |

The events come from the most likely states of all nodes. The posterior adds up all states that are consistent with the data, so it shows how certain each event is. On simulated data, events with posterior at least 0.9 were correct about 90% of the time. Lower values were less reliable when the copy-number noise was larger than `--cn-noise` assumes. Single-copy changes on the branch to a single cell are often noise in the copy-number calls; a filter such as `--event-min-posterior 0.8` removes most of them.

Event types:

| Event | Model | Meaning |
| :--- | :--- | :--- |
| `PM` | both | The point mutation |
| `mut+`, `mut-` | both | Gain or loss of a mutant copy |
| `wt+`, `wt-` | JSC | Gain or loss of a wild-type copy (the parental homolog is not resolved) |
| `M+`, `M-` | JSC-AS | Gain or loss of a wild-type copy of the parental homolog that carries the mutation |
| `O+`, `O-` | JSC-AS | Gain or loss of a copy of the other parental homolog |
| `LOHmut` | both | Loss of all mutant copies |
| `U` | both | Copy-number change while no mutant copy is present (before the mutation, or after all mutant copies are lost). For JSC-AS this includes changes of the major/minor split at the same total copy number |

The two models describe the same process at different resolutions: each JSC-AS state corresponds to one JSC state, and with total copy numbers the two models give the same posterior for every JSC event. `M±` and `O±` need allele-specific copy numbers (`ref|alt|cn_maj|cn_min`); from total copy numbers the parental homolog of a wild-type gain or loss cannot be determined, so use `--events` (JSC) for total copy-number data.

## Errors and exit status

The command exits with a nonzero status if the input file is missing or invalid, or if inference fails. The error is printed to the console without a stack trace. To obtain a full stack trace for debugging, run `scistreecna.infer` through the Python API.