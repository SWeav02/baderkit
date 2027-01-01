import numpy as np
from scipy.fft import irfftn, rfftn

from baderkit.toolkit.grid import Grid


def get_derivatives_fft(rho, lattice):
    """Calculate squared gradient magnitude and Laplacian via real-to-complex 3D FFT."""
    reciprocal = 2.0 * np.pi * np.linalg.inv(lattice).T

    nx, ny, nz = rho.shape
    kx = np.fft.fftfreq(nx, d=1.0 / nx)[:, None, None]
    ky = np.fft.fftfreq(ny, d=1.0 / ny)[None, :, None]
    kz = np.fft.rfftfreq(nz, d=1.0 / nz)[None, None, :]

    rho_g = rfftn(rho, workers=-1)
    rshape = rho_g.shape
    buf = np.empty(rshape, dtype=rho_g.dtype)
    g2_buf = np.zeros(rshape, dtype=np.float64)

    grad_sq = np.zeros((nx, ny, nz), dtype=np.float64)
    for c in range(3):
        gc = kx * reciprocal[0, c] + ky * reciprocal[1, c] + kz * reciprocal[2, c]
        g2_buf += gc * gc
        np.multiply(rho_g, 1j * gc, out=buf)
        comp = irfftn(buf, s=(nx, ny, nz), workers=-1)
        grad_sq += comp * comp

    np.multiply(rho_g, -g2_buf, out=buf)
    laplacian = irfftn(buf, s=(nx, ny, nz), workers=-1)

    return grad_sq, laplacian


def calculate_elf_qe(
    rho,
    tau,
    lattice,
    spin,
):
    """Calculate ELF using QE method"""
    grad_rho_sq, laplacian = get_derivatives_fft(
        rho=rho,
        lattice=lattice,
    )

    pi_sq = np.pi**2

    tau_corr = laplacian / 2

    tau_bos = 0.25 * (grad_rho_sq / rho)

    if not spin:
        dh = 0.2 / pi_sq * (3 * pi_sq * rho) ** (5.0 / 3.0)
    else:
        dh = 0.2 / pi_sq * (6 * pi_sq * rho) ** (5.0 / 3.0)

    dh[rho <= 0.0] = 0.0

    D = (tau + tau_corr - tau_bos) / np.maximum(dh, 1e-08)

    # ELF = 1 / (1 + d^2)
    return 1.0 / (1.0 + D * D)


def compute_elf_from_grid(
    charge_grid,
    ked_grid,
    spin=True,
):
    """
    ELF from BaderKit charge grids.
    """
    ANG_TO_BOHR = 1.88973

    lattice = charge_grid.matrix

    lattice_bohr = lattice * ANG_TO_BOHR

    volume_bohr3 = abs(np.linalg.det(lattice_bohr))

    # convert to charge density in a.u.
    rho = charge_grid.total / volume_bohr3
    tau = ked_grid.total / volume_bohr3

    # calculate elf
    elf = calculate_elf_qe(rho=rho, tau=tau, lattice=lattice_bohr, spin=spin)

    # get Grid object
    elf_grid = Grid(
        structure=charge_grid.structure,
        data={"total": elf},
        data_type="elf",
        source_format=charge_grid.source_format,
    )

    return elf_grid
