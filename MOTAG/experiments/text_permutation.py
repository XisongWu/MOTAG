"""One label-independent permutation for the complete three-block text bundle."""
import numpy as np


def permute_core_text(text, mask, seed):
    if text.ndim != 3 or text.shape[1] < 3 or mask.shape != text.shape[:2]:
        raise ValueError('Expected text [N,C,D], mask [N,C], C >= 3')
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError('Permutation seed must be an integer in [0,2**32)')
    permutation = np.random.RandomState(int(seed)).permutation(len(text))
    shuffled, shuffled_mask = text.copy(), mask.copy()
    shuffled[:, :3] = text[permutation, :3]
    shuffled_mask[:, :3] = mask[permutation, :3]
    return shuffled, shuffled_mask, permutation
