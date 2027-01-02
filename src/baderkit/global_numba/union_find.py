# -*- coding: utf-8 -*-

import numpy as np
from numba import njit


###############################################################################
# Root Finding Methods
###############################################################################
@njit(cache=True, inline="always")
def find_root(parent, x):
    """Find root with partial path compression"""
    while x != parent[x]:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


@njit(cache=True, inline="always")
def find_root_with_shift1(parent, offset, x):
    """Find root with partial compression and accumulate offset for periodic cycle counting"""
    y = x

    # Path-halving loop: compress path by setting parent[y] = parent[parent[y]]
    # and updating offset[y] to remain consistent.
    while parent[y] != y and parent[parent[y]] != parent[y]:
        p = parent[y]
        offset[y, 0] += offset[p, 0]
        offset[y, 1] += offset[p, 1]
        offset[y, 2] += offset[p, 2]
        parent[y] = parent[p]
        y = parent[y]

    # Final climb to accumulate the cumulative offset; path is now short.
    ox = np.int8(0)
    oy = np.int8(0)
    oz = np.int8(0)
    y = x
    while parent[y] != y:
        ox = np.int8(ox + offset[y, 0])
        oy = np.int8(oy + offset[y, 1])
        oz = np.int8(oz + offset[y, 2])
        y = parent[y]

    offset_new = np.empty(3, dtype=np.int8)
    offset_new[0] = ox
    offset_new[1] = oy
    offset_new[2] = oz
    return y, offset_new


###############################################################################
# Union Methods
###############################################################################
@njit(cache=True, inline="always")
def union(parents, x, y):
    """Create union between two points"""
    rx = find_root(parents, x)
    ry = find_root(parents, y)
    parents[rx] = ry


@njit(cache=True, inline="always")
def union_with_shift1(parent, offset, a, b, shift):
    """Create union between two points and accumulate shift needed to calculate cycles around periodic boundaries"""
    ra, shifta = find_root_with_shift1(parent, offset, a)
    rb, shiftb = find_root_with_shift1(parent, offset, b)

    if ra == rb:
        return

    parent[ra] = rb
    offset[ra, 0] = np.int8(shift[0] + shiftb[0] - shifta[0])
    offset[ra, 1] = np.int8(shift[1] + shiftb[1] - shifta[1])
    offset[ra, 2] = np.int8(shift[2] + shiftb[2] - shifta[2])
