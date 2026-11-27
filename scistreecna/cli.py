import argparse
import sys
import os
import numpy as np
from .scistreecna import infer, console
from . import util

def main():
    """Console entry point for the `scistreecna` command.

    Parses CLI args, loads a reads CSV via util.read_csv, runs scistreecna.infer
    with the given hyperparameters, and writes `{prefix}_tree.txt` (Newick) and
    `{prefix}_genotype.txt` (tab-separated integer genotype matrix). Returns 0 on
    success; exits non-zero on missing input or load/inference errors.
    """
    parser = argparse.ArgumentParser(
        description="CLI for ScisTreeCNA inference."
    )

    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Path to input reads file (.csv format, see https://github.com/haotianzh/ScisTreeCNA/blob/main/examples/test_data_reads.csv)"
    )
    parser.add_argument(
        "--output", "-o",
        default="output",
        help="Prefix for output files. Saves as {prefix}_tree.txt and {prefix}_genotype.txt (default: 'output')"
    )   

    # --- Hyperparameters (matching your infer function defaults) ---
    parser.add_argument("--cn-min", type=int, default=1, help="Minimum copy number")
    parser.add_argument("--cn-max", type=int, default=5, help="Maximum copy number")
    parser.add_argument("--ado", type=float, default=0.1, help="Allelic dropout rate")
    parser.add_argument("--seq-error", type=float, default=0.01, help="Sequencing error rate")
    parser.add_argument("--af", type=float, default=0.5, help="Allele Frequency")
    parser.add_argument("--max-iter", type=int, default=0, help="Maximal iteration")
    parser.add_argument("--cn-noise", type=float, default=0.05, help="Copy number noise")
    parser.add_argument("--tree-batch", type=int, default=64, help="Tree batch size")
    parser.add_argument("--node-batch", type=int, default=64, help="Node batch size")
    parser.add_argument("--verbose", action="store_true", default=False, help="Enable verbose output")
    parser.add_argument("--allele-specific", action="store_true", default=False,
                        help="Use the allele-specific JSC-AS model (input may be ref|alt|cn or ref|alt|cn_maj|cn_min); "
                             "writes {prefix}_events.tsv with homolog-resolved copy-number events per branch and site")
    parser.add_argument("--genotype", choices=["final", "placement"], default="final",
                        help="Genotype definition: 'final' (mutant copies present in the decoded genotype) or "
                             "'placement' (all cells below the mutation branch)")
    parser.add_argument("--events", action="store_true", default=False,
                        help="Write {prefix}_events.tsv with the copy-number and mutation events on every branch and "
                             "site and their posterior probabilities (always on with --allele-specific)")
    parser.add_argument("--event-min-posterior", type=float, default=0.0,
                        help="Write only events whose posterior probability is at least this value "
                             "(default 0: all events of the most likely ancestral states)")
    parser.add_argument("--cn-per-segment", default=None,
                        help="Optional file with one segment id per site (same order as the input rows); the copy number "
                             "of a segment is then attached to one site per segment")

    args = parser.parse_args()

    # 1. Load Data
    if not os.path.exists(args.input):
        console.print(f"Error: Input file '{args.input}' not found.")
        sys.exit(1)
    try:
        reads, cell_names, site_names = util.read_csv(args.input)
    except Exception as e:
        console.print(f"Error loading .csv: {e}")
        sys.exit(1)

    segments = None
    if args.cn_per_segment:
        segments = [line.strip() for line in open(args.cn_per_segment) if line.strip()]
        if len(segments) != reads.shape[0]:
            console.print(f"Error: {len(segments)} segment ids for {reads.shape[0]} sites.")
            sys.exit(1)

    # 3. Run Inference
    # We pass the parsed arguments into your existing infer function
    try:
        tree, geno = infer(
            reads=reads,
            cell_names=cell_names,
            cn_min=args.cn_min,
            cn_max=args.cn_max,
            ado=args.ado,
            seq_error=args.seq_error,
            af=args.af,
            max_iter=args.max_iter,
            cn_noise=args.cn_noise,
            tree_batch_size=args.tree_batch,
            node_batch_size=args.node_batch,
            verbose=args.verbose,
            model="jsc-as" if args.allele_specific else "jsc",
            genotype=args.genotype,
            segments=segments,
        )
    except Exception as e:
        console.print(f"Error during inference: {e}")
        sys.exit(1)

    # Construct filenames based on prefix
    tree_output_path = f"{args.output}_tree.txt"
    geno_output_path = f"{args.output}_genotype.txt"

    # Save Tree
    try:
        with open(tree_output_path, "w") as f:
            # Assuming the tree object has a __str__ representation (like Newick)
            # If your tree object needs a specific .write() method, change this line.
            f.write(str(tree)) 
        console.print(f"Tree saved to {tree_output_path}")
    except Exception as e:
        console.print(f"Failed to save tree: {e}")

    # Save branch events (JSC or JSC-AS)
    if args.events or args.allele_specific:
        try:
            from .scistreecna import map_events
            ann = map_events(reads, tree, model="jsc-as" if args.allele_specific else "jsc",
                             cell_names=cell_names, site_names=site_names,
                             cn_min=args.cn_min, cn_max=args.cn_max, ado=args.ado,
                             seq_error=args.seq_error, af=args.af, cn_noise=args.cn_noise)
            ev_path = f"{args.output}_events.tsv"
            with open(ev_path, "w") as f:
                f.write("branch_to_node\tcells_below\tsite\tevent\tcopies\tstate_parent\tstate_child\tposterior\n")
                for nd in util.TraversalGenerator()(ann):
                    below = ",".join(sorted(lf.name for lf in nd.get_leaves()))
                    for site, evs in nd.site_events.items():
                        par = nd.parent.site_states.get(site, "") if not nd.is_root() else ""
                        for e, k in evs:
                            p = nd.site_posterior[site][e]
                            if p >= args.event_min_posterior:
                                f.write(f"{nd.name}\t{below}\t{site}\t{e}\t{k}\t{par}\t{nd.site_states[site]}\t{p:.3f}\n")
            console.print(f"Branch events saved to {ev_path}")
        except Exception as e:
            console.print(f"Failed to map branch events: {e}")

    # Save Genotype
    try:
        # Saving as integer matrix in text format
        np.savetxt(geno_output_path, geno, fmt='%d', delimiter='\t')
        console.print(f"Genotype saved to {geno_output_path}")
    except Exception as e:
        console.print(f"Failed to save genotype: {e}")

    return 0

if __name__ == "__main__":
    sys.exit(main())