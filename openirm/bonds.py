"""Maturity-ordered bond positions for a batch of simulation paths."""

import numpy as np


def use_maturity_vectors(paths, term):
    """Choose one layout for pricing and both portfolios for this batch."""
    # Each vector operation has a fixed cost. Short batches favor a single
    # matrix reduction. Above 128 survivors NumPy also splits the reduction
    # recursively, so leave those wide ladders to its native implementation.
    return term - 1 <= 128 and paths >= (512 if term <= 16 else 1024)


def _column_value(faces, prices):
    """Match the grouping of a contiguous NumPy sum across maturities.

    Changing reduction order can alter later trades. For 8 to 128 terms,
    accumulate eight lanes, combine them pairwise, then add the remainder.
    Each operand is a vector across paths. Only products are modified.
    """
    count = len(faces)
    if count < 8:
        value = faces[0] * prices[0]
        tail = 1
    else:
        lanes = [faces[j] * prices[j] for j in range(8)]
        tail = count - count % 8
        for j in range(8, tail):
            lanes[j % 8] += faces[j] * prices[j]
        a, b, c, d, e, f, g, h = lanes
        value = ((a + b) + (c + d)) + ((e + f) + (g + h))
    for j in range(tail, count):
        value += faces[j] * prices[j]
    return value


class BondLadder:
    """One held or issued portfolio, shortest remaining maturity first."""

    def __init__(self, opening, paths):
        self._vectors = use_maturity_vectors(paths, len(opening) + 1)
        if self._vectors:
            self.columns = [np.full(paths, face) for face in opening]
        else:
            self.columns = np.tile(opening, (paths, 1)).T

    def roll(self, trade):
        """Settle the shortest position at par and retain the new face amounts."""
        if self._vectors:
            redeemed = self.columns.pop(0)
            self.columns.append(trade)
        else:
            redeemed = self.columns[0]
            self.columns = np.column_stack((self.columns.T[:, 1:], trade)).T
        return redeemed

    def value(self, prices):
        """Mark survivors. The last quoted price is for the next new trade."""
        if self._vectors:
            return _column_value(self.columns, prices.T)
        return (self.columns.T * prices[:, :-1]).sum(axis=1)

    def closing(self):
        """Expose the same path-by-maturity shape for both layouts."""
        if self._vectors:
            return np.column_stack(self.columns)
        return self.columns.T
