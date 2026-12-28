import os
from .. import simulate
from .. import util


def write_to_dice(reads, output_file="dice_input.tsv"):
    """
    Converts the reads matrix to the DICE input format.

    Parameters:
        reads (numpy.ndarray): (n_sites, n_cells, 3) = (ref, alt, total CN), or (n_sites, n_cells, 4) =
                               (ref, alt, cn_major, cn_minor). With 4 channels the "CN states" column holds
                               the allele-specific pair "major,minor" (DICE's default, allele-specific mode);
                               with 3 channels it holds the total copy number (DICE's -t mode).
        output_file (str): Path to the output file for DICE input.
    """
    n_sites, n_cells, k = reads.shape
    chrom = "chr_1"  # Assign a random chromosome name
    start = 0
    end = 1000000  # Arbitrary interval size

    with open(output_file, "w") as f:
        # DICE expects one row per (cell, genomic bin) with its CN state
        f.write("CELL\tchrom\tstart\tend\tCN states\n")
        for site in range(n_sites):
            for cell in range(n_cells):
                cell_name = f"leaf{cell}"
                if k == 4:
                    cn_state = f"{int(reads[site, cell, 2])},{int(reads[site, cell, 3])}"
                else:
                    cn_state = int(reads[site, cell, 2])  # total copy number
                f.write(f"{cell_name}\t{chrom}\t{start}\t{end}\t{cn_state}\n")
            # Advance the genomic interval so each site maps to a distinct bin
            start += 1000000
            end += 1000000


def infer_dice_tree(
    reads,
    executable,
    tempfile="dice_tmp",
    cell_names=None,
):
    """Run the external DICE binary on copy-number profiles to infer a tree (baseline).

    Writes reads to DICE's TSV input format, invokes the DICE `executable` with a
    balanced minimum-evolution (balME) model, and parses its Newick output. With
    allele-specific input (4 channels) DICE runs in its allele-specific mode (distance
    summed over the major and minor copy-number profiles); with total copy numbers
    (3 channels) it runs with -t.

    Args:
        reads: array (n_sites, n_cells, 3) or (n_sites, n_cells, 4); only the CN columns are used.
            Missing copy numbers (-1) must be filled in by the caller.
        executable: path to the DICE binary (must exist).
        tempfile: prefix for the temporary input file / output directory.
        cell_names: leaf labels; defaults to integer cell indices.

    Returns:
        The inferred tree with leaves relabeled to cell_names.
    """
    assert os.path.exists(executable), "DICE not found."
    n_cells = reads.shape[1]
    write_to_dice(reads, output_file=f'{tempfile}_input.tsv')
    # Invoke DICE: -t = total copy numbers (omitted for allele-specific input), -m balME =
    # balanced minimum evolution tree
    total_flag = "" if reads.shape[2] == 4 else " -t"
    out_nwk = f"{tempfile}/standard_root_balME_tree.nwk"
    if os.path.exists(out_nwk):
        os.remove(out_nwk)  # never read the tree of an earlier run
    os.system(f"{executable} -i {tempfile}_input.tsv{total_flag} -o {tempfile} -m balME")
    # DICE writes the rooted balME tree as a Newick file in the output directory
    with open(out_nwk, "r") as f:
        dice_nwk = f.readline().strip()
    dice_tree = util.from_newick(dice_nwk)
    # Map DICE's "leaf<i>" labels back to integer cell indices, then to cell_names
    dice_name_map = {f"leaf{i}": str(i) for i in range(n_cells)}
    dice_tree = util.relabel(dice_tree, name_map=dice_name_map)
    if cell_names is None:
        cell_names = util.get_default_cell_names(n_cells)
    tree = util.relabel(
        dice_tree, name_map={str(i): name for i, name in enumerate(cell_names)}
    )
    return tree
