# -*- coding: utf-8 -*-
"""HyperGCL components (Zhang et al., KDD 2025; arXiv:2310.18209),
re-implemented from the paper. Self-contained, torch only.

Two pieces:

1. ``isotropy_loss`` -- the Gaussian-isotropy (outer-shell) anti-collapse
   regularizer: pull the tangent-space feature distribution toward an
   isotropic zero-mean Gaussian,

       D(Sigma, mu) = -1/2 logdet(Sigma) + 1/2 (tr(Sigma) - d) + ||mu||^2 .

2. ``proj`` (norm-clip) -- the implicit-hyperbolic parameterization: treat a
   Euclidean encoder output as a Poincare-ball point by clipping only at the
   boundary (identity in the interior, so gradients stay clean), then score /
   regularize in hyperbolic geometry via ``dist`` / ``logmap0``.

Poincare ops follow the Ganea/Chami HGCN conventions, numerically stabilized
for float32 (norm clamping + atanh argument clamping).

Typical use (curvature c, Euclidean encoder output z, weight lam):

    z_h  = proj(z, c)                      # norm-clip onto the ball
    tan  = logmap0(z_h, c)                 # tangent space at the origin
    loss = task_loss + lam * isotropy_loss(tan)

Config we used when running this as a baseline: lam = 0.1, regularizer batch
4096 points, c = teacher curvature (1.0 for a Euclidean teacher), Adam.
"""

import torch

EPS = 1e-5
MIN_NORM = 1e-15
MAX_TANH_ARG = 15.0  # tanh / atanh saturate well before this in float32


# ---------------------------------------------------------------------------
# 1. Gaussian-isotropy (outer-shell) anti-collapse regularizer
# ---------------------------------------------------------------------------

def isotropy_loss(tan: torch.Tensor) -> torch.Tensor:
    """Pull the tangent-space feature distribution toward an isotropic
    zero-mean Gaussian (prevents dimensional collapse).

        D(Sigma, mu) = -1/2 logdet(Sigma) + 1/2 (tr(Sigma) - d) + ||mu||^2

    ``tan``: [N, d] tangent-space features (e.g. ``logmap0(proj(z, c), c)``).
    """
    d = tan.shape[1]
    mu = tan.mean(0)
    cen = tan - mu
    Sigma = (cen.t() @ cen) / tan.shape[0]
    Sigma = Sigma + 1e-3 * torch.eye(d, device=tan.device, dtype=tan.dtype)
    logdet = torch.linalg.slogdet(Sigma)[1]
    return -0.5 * logdet + 0.5 * (torch.trace(Sigma) - d) + (mu * mu).sum()


# ---------------------------------------------------------------------------
# 2. Norm-clip implicit-hyperbolic parameterization + Poincare ops
# ---------------------------------------------------------------------------

def proj(x: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """Norm-clip projection onto the open Poincare ball of curvature ``c``:
    identity for interior points, points with norm >= 1/sqrt(c) pulled to a
    thin shell just inside the boundary."""
    norm = x.norm(dim=-1, p=2, keepdim=True).clamp(min=MIN_NORM)
    max_norm = (1.0 / (c ** 0.5)) - EPS
    cond = norm > max_norm
    projected = x / norm * max_norm
    return torch.where(cond, projected, x)


def expmap0(v: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """Exponential map at the origin: exp_0(v) = tanh(sqrt(c)||v||) v / (sqrt(c)||v||)."""
    sqrt_c = c ** 0.5
    v_norm = v.norm(dim=-1, p=2, keepdim=True).clamp(min=MIN_NORM)
    arg = (sqrt_c * v_norm).clamp(max=MAX_TANH_ARG)
    out = torch.tanh(arg) * v / (sqrt_c * v_norm)
    return proj(out, c)


def logmap0(x: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """Logarithm map at the origin: log_0(x) = atanh(sqrt(c)||x||) x / (sqrt(c)||x||)."""
    sqrt_c = c ** 0.5
    x_norm = x.norm(dim=-1, p=2, keepdim=True).clamp(min=MIN_NORM)
    arg = (sqrt_c * x_norm).clamp(max=1.0 - EPS)
    return torch.atanh(arg) * x / (sqrt_c * x_norm)


def mobius_add(x: torch.Tensor, y: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """Mobius addition x (+)_c y (Ganea et al. 2018, Eq. 2)."""
    x2 = (x * x).sum(dim=-1, keepdim=True)
    y2 = (y * y).sum(dim=-1, keepdim=True)
    xy = (x * y).sum(dim=-1, keepdim=True)
    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    denom = 1 + 2 * c * xy + (c ** 2) * x2 * y2
    return num / denom.clamp(min=MIN_NORM)


def dist(x: torch.Tensor, y: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """Poincare distance d_M(x, y) = 2/sqrt(c) atanh(sqrt(c) ||-x (+)_c y||)."""
    sqrt_c = c ** 0.5
    diff = mobius_add(-x, y, c)
    diff_norm = diff.norm(dim=-1, p=2).clamp(min=MIN_NORM)
    arg = (sqrt_c * diff_norm).clamp(max=1.0 - EPS)
    return 2.0 / sqrt_c * torch.atanh(arg)


if __name__ == "__main__":
    # smoke test: collapsed features get a large penalty, isotropic ones a small one
    torch.manual_seed(0)
    iso = torch.randn(4096, 50)
    collapsed = torch.randn(4096, 1) * torch.randn(1, 50)
    z = torch.randn(8, 50) * 3.0
    z_h = proj(z, 1.0)
    print("isotropic  :", float(isotropy_loss(iso)))
    print("collapsed  :", float(isotropy_loss(collapsed)))
    print("max norm after norm-clip:", float(z_h.norm(dim=-1).max()), "(ball radius 1)")
    print("poincare dist sample    :", float(dist(z_h[0:1], z_h[1:2], 1.0)))
