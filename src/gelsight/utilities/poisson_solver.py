from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F


def _dct_matrix(n: int, device: torch.device) -> torch.Tensor:
    """Orthonormal DCT-II matrix (n, n)."""
    k = torch.arange(n, dtype=torch.float64)[:, None]
    matrix = torch.cos(torch.pi * k * (torch.arange(n, dtype=torch.float64) + 0.5) / n) * (2.0 / n) ** 0.5
    matrix[0] /= 2.0**0.5
    return matrix.float().to(device)


@lru_cache(maxsize=8)
def _precompute(height: int, width: int, device: torch.device):
    """DCT matrices and eigenvalues of the Laplacian."""
    angle_y = torch.pi * torch.arange(height, device=device) / height
    angle_x = torch.pi * torch.arange(width, device=device) / width
    eig = 2.0 * torch.cos(angle_x)[None, :] + 2.0 * torch.cos(angle_y)[:, None] - 4.0
    eig[0, 0] = 1.0
    return _dct_matrix(height, device), _dct_matrix(width, device), eig


def poisson_dct_neumann(gx, gy):
    """
    Integrate gradients to a surface: least squares solution of the Poisson equation with Neumann boundary
    conditions, solved with a DCT.

    Args:
        gx (np.ndarray | torch.Tensor): gradient per pixel step along the columns, shape (..., H, W)
        gy (np.ndarray | torch.Tensor): gradient per pixel step along the rows, shape (..., H, W)

    Returns:
        np.ndarray | torch.Tensor: surface with zero mean, in pixel units for dimensionless gradients. Tensors are
        processed on their device and returned as tensor, arrays are processed on the CPU.
    """
    assert gx.shape == gy.shape, "gx and gy must have the same shape"
    as_numpy = isinstance(gx, np.ndarray)
    if as_numpy:
        gx, gy = (torch.from_numpy(np.ascontiguousarray(g)).float() for g in (gx, gy))
    rows, cols, eig = _precompute(gx.shape[-2], gx.shape[-1], gx.device)

    # height differences between neighboring pixels
    dx = 0.5 * (gx[..., :, 1:] + gx[..., :, :-1])
    dy = 0.5 * (gy[..., 1:, :] + gy[..., :-1, :])
    div = torch.diff(F.pad(dx, (1, 1)), dim=-1) + torch.diff(F.pad(dy, (0, 0, 1, 1)), dim=-2)

    coeff = rows @ div @ cols.T / eig
    coeff[..., 0, 0] = 0.0
    surface = rows.T @ coeff @ cols
    return surface.numpy() if as_numpy else surface
