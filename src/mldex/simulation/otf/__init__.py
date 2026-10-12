# MLDEx - On-the-fly descriptor encoders
#
# Part of: MLDEx, a factorial benchmark of machine-learning-guided directed evolution
#          across protein fitness landscapes.
#          https://github.com/Zadak-H/mldex
# Cite:    SinhaRoy, R.; Tauber, A.; Kuenze, G. Evaluating the Generalizability of
#          Machine-Learning-Guided Directed Evolution Across Protein Fitness
#          Landscapes. 2026. See CITATION.cff.
# License: MIT

"""On-the-fly descriptor encoders.

VENDORED, NOT REWRITTEN. This is the predecessor's `Code/src/generate_encodings.py`, cut to
the one_hot / BLOSUM / Georgiev branches and left otherwise byte-identical. The migrated
package imported it as `src.generate_encodings`, a path that exists only in the old
repository, so on the cluster every one of those encodings failed with ModuleNotFoundError
and was silently recorded as a skip -- nine representation levels counting the site: and
delta: variants built on Georgiev.

It is copied rather than reimplemented on purpose. These encodings are levels of a factorial
whose published results were produced by exactly this code; a cleaner reimplementation would
be a different level wearing the same name, and any small difference in padding, ordering or
matrix orientation would be invisible in the outputs and fatal to the comparison.

The PLM branches are NOT vendored: mldex.simulation.embeddings and .extras implement those.
"""

import numpy as np
from typing import Literal, Optional

from . import blosum_tables as bl
from . import georgiev_tables as gg


def generate_sequence_encodings(method: Literal[
    "one_hot", "georgiev", "blosum45", "blosum50", "blosum62", "blosum80",
    "blosum90", "esmc_300m", "esmc_600m", "prost_t5"],
                                sequences: list, esm_batch_size: Optional[int] = None,
                                return_per_residue: bool = False) -> list:
    """
    create one hot encodings from AA sequences. Size of OHE and BLOSUM tensors is determined by the longest sequence in the list.

    For the PLM branches (ESMC, ProtT5), `return_per_residue=True` returns the full
    per-residue hidden states (shape (L, hidden_dim)) instead of the mean-pooled vector.
    Default False preserves the existing mean-pooled behaviour for every caller.
    """

    # define default tensor length as the length of the longest sequence
    tensor_length = max([len(sequence) for sequence in sequences])

    """ georgiev encoding """

    if method == "georgiev":
        encodings = []
        for sequence in sequences:
            sequence = list(sequence)
            amino_acids = "ACDEFGHIKLMNPQRSTVWY"
            encoding = []
            for aa in sequence:
                gg_vector = []
                for parameter in gg.GEORGIEV_PARAMETERS:
                    gg_vector.append(parameter[aa])
                encoding.append(gg_vector)
            encodings.append(np.array(encoding))

        return encodings
    """ one hot encoding """

    if method == "one_hot":
        encodings = []
        for sequence in sequences:
            sequence = list(sequence)
            amino_acids = "ACDEFGHIKLMNPQRSTVWY"
            aa_enumerated = {aa: i for i, aa in enumerate(amino_acids)}

            # encoding = [[0 for j in range(20)] for j in range(tensor_length)]  # list of lists format
            encoding = np.zeros((len(sequence), 20))  # numpy array format
            i = 0
            for aa in sequence:
                encoding[i][aa_enumerated[aa]] = 1
                i += 1
            encodings.append(np.array(encoding))

        return encodings

    """ blosum encodings """

    if method in ["blosum45", "blosum50", "blosum62", "blosum80", "blosum90"]:

        bl_matrices = [bl.blosum_45, bl.blosum_50, bl.blosum_62, bl.blosum_80, bl.blosum_90]
        blosum = bl_matrices[["blosum45", "blosum50", "blosum62", "blosum80", "blosum90"].index(method)]

        encodings = []
        for sequence in sequences:
            amino_acids = "ACDEFGHIKLMNPQRSTVWY"
            aa_enumerated = {i: aa for i, aa in enumerate(amino_acids)}

            # encoding = [[0 for j in range(20)] for j in range(tensor_length)]  # list of lists format
            encoding = np.zeros((len(sequence), 20))  # numpy array format

            i = 0
            for aa_seq in sequence:

                for aa_num in aa_enumerated:
                    encoding[i][aa_num] = blosum[aa_seq][aa_enumerated[aa_num]]
                i += 1
            encodings.append(np.array(encoding))

        return encodings

    ''' ESM encodings '''
