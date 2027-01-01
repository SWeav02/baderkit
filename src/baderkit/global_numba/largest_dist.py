# -*- coding: utf-8 -*-

import numpy as np
from scipy.spatial import Voronoi, cKDTree


def generate_supercell(frac_coords, lattice):
    """Generate 3x3x3 periodic images."""
    shifts = np.array(
        [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
        dtype=np.float64,
    )
    return ((frac_coords[None, :, :] + shifts[:, None, :]) @ lattice).reshape(-1, 3)


def wrap_to_unit_cell(cart_coords, lattice):
    """Map Cartesian coords back to unit cell (fractional in [0,1))."""
    inv_lat = np.linalg.inv(lattice)
    frac = cart_coords @ inv_lat
    frac_wrapped = frac % 1.0
    return frac_wrapped @ lattice


def largest_empty_sphere(lattice, frac_coords):
    """
    Find the point farthest from any lattice point (periodic).

    Returns:
        max_dist: radius of largest empty sphere
        best_point: Cartesian coordinates of that point
    """
    # Step 1: central + neighbors
    all_points = generate_supercell(frac_coords, lattice)

    # Step 2: Voronoi tessellation
    vor = Voronoi(all_points)

    # Step 3: KDTree for nearest neighbor queries
    tree = cKDTree(all_points)

    # Step 4: vectorized wrap + query for all Voronoi vertices
    inv_lat = np.linalg.inv(lattice)
    wrapped = ((vor.vertices @ inv_lat) % 1.0) @ lattice
    dists, _ = tree.query(wrapped)

    best_idx = int(np.argmax(dists))
    return float(dists[best_idx]), wrapped[best_idx]
