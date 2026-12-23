"""Classical SWSSB transition tables on a pair and a triple."""

import numpy as np


def _local_populations():
    absorb = np.zeros((4, 4))
    # The occupation of the left site becomes left XOR right; right is cleared.
    absorb[[0, 2, 2, 0], np.arange(4)] = 1
    scramble = np.zeros((8, 8))
    for sector in ([0], [1, 2, 4, 7], [3, 5, 6]):
        scramble[np.ix_(sector, sector)] = 1 / len(sector)
    return absorb, scramble


ABSORB, SCRAMBLE = _local_populations()
