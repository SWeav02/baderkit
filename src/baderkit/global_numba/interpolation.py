# -*- coding: utf-8 -*-
import math

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from baderkit.global_numba.basic import wrap_point

###############################################################################
# Nearest point interpolation
###############################################################################


@njit(inline="always", cache=True, fastmath=True)
def interp_nearest(i, j, k, data, is_frac=True):
    nx, ny, nz = data.shape
    if is_frac:
        i = i * nx
        j = j * ny
        k = k * nz
    ix = int(round(i)) % nx
    iy = int(round(j)) % ny
    iz = int(round(k)) % nz
    return data[ix, iy, iz]


###############################################################################
# Linear interpolation
###############################################################################


@njit(inline="always", cache=True, fastmath=True)
def interp_linear(i, j, k, data, is_frac=True):
    nx, ny, nz = data.shape
    if is_frac:
        i = i * nx
        j = j * ny
        k = k * nz

    ri_raw = math.floor(i)
    rj_raw = math.floor(j)
    rk_raw = math.floor(k)

    # Compute fractional offsets BEFORE wrapping indices (fixes negative coords)
    di = i - ri_raw
    dj = j - rj_raw
    dk = k - rk_raw

    ri, rj, rk = wrap_point(
        int(ri_raw) % nx, int(rj_raw) % ny, int(rk_raw) % nz, nx, ny, nz
    )
    ri1 = ri + 1 if ri + 1 < nx else 0
    rj1 = rj + 1 if rj + 1 < ny else 0
    rk1 = rk + 1 if rk + 1 < nz else 0

    om_di = 1.0 - di
    om_dj = 1.0 - dj
    om_dk = 1.0 - dk

    return (
        om_di * om_dj * om_dk * data[ri, rj, rk]
        + di * om_dj * om_dk * data[ri1, rj, rk]
        + om_di * dj * om_dk * data[ri, rj1, rk]
        + om_di * om_dj * dk * data[ri, rj, rk1]
        + di * dj * om_dk * data[ri1, rj1, rk]
        + di * om_dj * dk * data[ri1, rj, rk1]
        + om_di * dj * dk * data[ri, rj1, rk1]
        + di * dj * dk * data[ri1, rj1, rk1]
    )


###############################################################################
# Cubic spline interpolation
###############################################################################


@njit(cache=True, inline="always", fastmath=True)
def _bspline_weights_1d(d):
    """Exact cubic B-spline weights for fractional offset d in [0, 1)."""
    inv6 = 1.0 / 6.0
    omd = 1.0 - d
    d2 = d * d
    w0 = omd * omd * omd * inv6
    w1 = (4.0 - 6.0 * d2 + 3.0 * d2 * d) * inv6
    w2 = (4.0 - 6.0 * omd * omd + 3.0 * omd * omd * omd) * inv6
    w3 = d2 * d * inv6
    return w0, w1, w2, w3


@njit(cache=True, fastmath=True)
def interp_spline(i, j, k, data, is_frac=True):
    nx, ny, nz = data.shape
    if is_frac:
        i = i * nx
        j = j * ny
        k = k * nz

    ri_f = math.floor(i)
    rj_f = math.floor(j)
    rk_f = math.floor(k)
    di = i - ri_f
    dj = j - rj_f
    dk = k - rk_f

    ri = int(ri_f)
    rj = int(rj_f)
    rk = int(rk_f)

    wx0, wx1, wx2, wx3 = _bspline_weights_1d(di)
    wy0, wy1, wy2, wy3 = _bspline_weights_1d(dj)
    wz0, wz1, wz2, wz3 = _bspline_weights_1d(dk)

    x0 = (ri - 1) % nx
    x1 = ri % nx
    x2 = (ri + 1) % nx
    x3 = (ri + 2) % nx
    y0 = (rj - 1) % ny
    y1 = rj % ny
    y2 = (rj + 1) % ny
    y3 = (rj + 2) % ny
    z0 = (rk - 1) % nz
    z1 = rk % nz
    z2 = (rk + 1) % nz
    z3 = (rk + 2) % nz

    # Outer x, middle y, inner z (C-contiguous cache-friendly, zero heap allocs!)
    xs = (x0, x1, x2, x3)
    wxs = (wx0, wx1, wx2, wx3)
    ys = (y0, y1, y2, y3)
    wys = (wy0, wy1, wy2, wy3)

    val = 0.0
    for ix in range(4):
        xi = xs[ix]
        wx = wxs[ix]
        sx = 0.0
        for iy in range(4):
            yj = ys[iy]
            wy = wys[iy]
            sz = (
                wz0 * data[xi, yj, z0]
                + wz1 * data[xi, yj, z1]
                + wz2 * data[xi, yj, z2]
                + wz3 * data[xi, yj, z3]
            )
            sx += wy * sz
        val += wx * sx
    return val


###############################################################################
# Methods to interpolate points depending on requested method
###############################################################################


@njit(cache=True)
def interpolate_point(point, method, data, is_frac=True):
    i, j, k = point
    if method == 0:
        return interp_nearest(i, j, k, data, is_frac)
    elif method == 1:
        return interp_linear(i, j, k, data, is_frac)
    return interp_spline(i, j, k, data, is_frac)


@njit(cache=True)
def _interpolate_points_serial(points, method, data, is_frac):
    n = len(points)
    out = np.empty(n, dtype=np.float64)
    if method == "nearest":
        for p in range(n):
            out[p] = interp_nearest(
                points[p, 0], points[p, 1], points[p, 2], data, is_frac
            )
    elif method == "linear":
        for p in range(n):
            out[p] = interp_linear(
                points[p, 0], points[p, 1], points[p, 2], data, is_frac
            )
    else:
        for p in range(n):
            out[p] = interp_spline(
                points[p, 0], points[p, 1], points[p, 2], data, is_frac
            )
    return out


@njit(parallel=True, cache=True)
def _interpolate_points_parallel(points, method, data, is_frac):
    n = len(points)
    out = np.empty(n, dtype=np.float64)
    if method == "nearest":
        for p in prange(n):
            out[p] = interp_nearest(
                points[p, 0], points[p, 1], points[p, 2], data, is_frac
            )
    elif method == "linear":
        for p in prange(n):
            out[p] = interp_linear(
                points[p, 0], points[p, 1], points[p, 2], data, is_frac
            )
    else:
        for p in prange(n):
            out[p] = interp_spline(
                points[p, 0], points[p, 1], points[p, 2], data, is_frac
            )
    return out


@njit(cache=True)
def interpolate_points(points, method, data, is_frac=True):
    if len(points) < 1024:
        return _interpolate_points_serial(points, method, data, is_frac)
    return _interpolate_points_parallel(points, method, data, is_frac)


@njit(cache=True)
def linear_slice(
    data,
    p1: NDArray[float],
    p2: NDArray[float],
    n: int = 100,
    is_frac=True,
    method="cubic",
):
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    x0, y0, z0 = p1[0], p1[1], p1[2]
    inv = 1.0 / (n - 1) if n > 1 else 0.0
    dx = (p2[0] - x0) * inv
    dy = (p2[1] - y0) * inv
    dz = (p2[2] - z0) * inv
    if method == "nearest":
        for p in range(n):
            out[p] = interp_nearest(
                x0 + p * dx, y0 + p * dy, z0 + p * dz, data, is_frac
            )
    elif method == "linear":
        for p in range(n):
            out[p] = interp_linear(x0 + p * dx, y0 + p * dy, z0 + p * dz, data, is_frac)
    else:
        for p in range(n):
            out[p] = interp_spline(x0 + p * dx, y0 + p * dy, z0 + p * dz, data, is_frac)
    return out


###############################################################################
# Gradient and Hessian
###############################################################################


@njit(cache=True, fastmath=True)
def spline_grad_and_hess(coord, data, h=0.25):
    """
    Compute both gradient and Hessian of a spline-interpolated scalar field
    with respect to grid coordinates (i, j, k), minimizing redundant interpolations.
    """
    i, j, k = coord

    h2 = 2.0 * h
    hh = h * h
    hh4 = 4.0 * hh

    f0 = interp_spline(i, j, k, data, False)
    f02 = f0 * 2.0

    fxp = interp_spline(i + h, j, k, data, False)
    fxm = interp_spline(i - h, j, k, data, False)
    fyp = interp_spline(i, j + h, k, data, False)
    fym = interp_spline(i, j - h, k, data, False)
    fzp = interp_spline(i, j, k + h, data, False)
    fzm = interp_spline(i, j, k - h, data, False)

    gx = (fxp - fxm) / h2
    gy = (fyp - fym) / h2
    gz = (fzp - fzm) / h2

    f_xx = (fxp - f02 + fxm) / hh
    f_yy = (fyp - f02 + fym) / hh
    f_zz = (fzp - f02 + fzm) / hh

    f_xy = (
        interp_spline(i + h, j + h, k, data, False)
        - interp_spline(i + h, j - h, k, data, False)
        - interp_spline(i - h, j + h, k, data, False)
        + interp_spline(i - h, j - h, k, data, False)
    ) / hh4

    f_xz = (
        interp_spline(i + h, j, k + h, data, False)
        - interp_spline(i + h, j, k - h, data, False)
        - interp_spline(i - h, j, k + h, data, False)
        + interp_spline(i - h, j, k - h, data, False)
    ) / hh4

    f_yz = (
        interp_spline(i, j + h, k + h, data, False)
        - interp_spline(i, j + h, k - h, data, False)
        - interp_spline(i, j - h, k + h, data, False)
        + interp_spline(i, j - h, k - h, data, False)
    ) / hh4

    grad = np.empty(3, dtype=np.float64)
    grad[0] = gx
    grad[1] = gy
    grad[2] = gz

    H = np.empty((3, 3), dtype=np.float64)
    H[0, 0] = f_xx
    H[1, 1] = f_yy
    H[2, 2] = f_zz
    H[0, 1] = H[1, 0] = f_xy
    H[0, 2] = H[2, 0] = f_xz
    H[1, 2] = H[2, 1] = f_yz

    return grad, H
