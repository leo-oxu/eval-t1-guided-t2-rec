"""Classical reconstructions in PyTorch (GPU or CPU, batched over slices).

Forward model, the same one MoDL uses (4 coils, 1D Cartesian mask):

    y = A x = M F S x        x : [..., S, H, W] complex image
                             y : [..., S, C, H, W] k-space

with ``S`` the ESPIRiT maps, ``F`` the centred orthonormal 2D FFT (identical
to ``t1t2.fft.fft2c``) and ``M`` the phase-encode mask. Because the maps
satisfy sum_c |S_c|^2 = 1 and ``F`` is orthonormal, ||A|| <= 1.

FISTA-TV solves

    min_x  0.5 ||A x - y||^2 + lam * TV(x)

with isotropic TV of the complex image, using the monotone variant of FISTA
(MFISTA). The TV proximal step has no closed form; it is solved by the fast
gradient projection (FGP) dual method of Beck & Teboulle (2009),
warm-started across outer iterations.

``lam`` may be a list of values: they are all solved at once in one batch,
which is how the lambda sweep stays fast on a Colab GPU.

Used by notebook 03 (zero-filled, FISTA-TV), ``t1t2.modl`` (``SenseOp``) and
``t1t2.experiments``.
"""

from __future__ import annotations

import math

import numpy as np
import torch

DIMS = (-2, -1)


# --------------------------------------------------------------------------
# FFT and forward model
# --------------------------------------------------------------------------
def fft2c(x: torch.Tensor) -> torch.Tensor:
    """Image -> k-space over the last two dims (centred, orthonormal)."""
    return torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(x, dim=DIMS), norm="ortho"), dim=DIMS)


def ifft2c(k: torch.Tensor) -> torch.Tensor:
    """k-space -> image over the last two dims (centred, orthonormal)."""
    return torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(k, dim=DIMS), norm="ortho"), dim=DIMS)


class SenseOp:
    """A = M F S and its adjoint.

    maps : [S, C, H, W] complex
    mask : [W] (phase-encode mask) or anything that broadcasts to [S, C, H, W]
    Images may carry extra leading dims (e.g. one per lambda): [..., S, H, W].
    """

    def __init__(self, maps: torch.Tensor, mask: torch.Tensor):
        self.maps = maps
        self.mask = mask.to(device=maps.device, dtype=maps.real.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """A x: image [..., S, H, W] -> k-space [..., S, C, H, W]."""
        return fft2c(self.maps * x.unsqueeze(-3)) * self.mask

    def adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """A^H y: k-space [..., S, C, H, W] -> image [..., S, H, W]."""
        return (self.maps.conj() * ifft2c(y * self.mask)).sum(-3)

    def normal(self, x: torch.Tensor) -> torch.Tensor:
        """A^H A x."""
        return self.adjoint(self.forward(x))

    def lipschitz(self) -> float:
        """Upper bound on ||A^H A||: the largest sum_c |S_c|^2 over pixels
        (exactly 1 for ESPIRiT maps; slightly off after float16 storage)."""
        return float((self.maps.abs() ** 2).sum(-3).max())


def rss(coil_images: torch.Tensor) -> torch.Tensor:
    """Root-sum-of-squares over the coil axis: [..., C, H, W] -> [..., H, W]."""
    return torch.sqrt((coil_images.abs() ** 2).sum(-3))


def zero_filled_rss(kspace: torch.Tensor) -> torch.Tensor:
    """[..., C, H, W] undersampled k-space -> [..., H, W] RSS magnitude
    (diagnostics only; the zero-filled baseline is ``zero_filled_sense``)."""
    return rss(ifft2c(kspace))


def zero_filled_sense(kspace: torch.Tensor, maps: torch.Tensor) -> torch.Tensor:
    """The zero-filled baseline |A^H y|: SENSE combination of the undersampled
    k-space [..., C, H, W] (zero off the mask) with the maps -> [..., H, W] magnitude.
    Same as ``coils.sense_magnitude`` and ``evaluate.undersample(...)["zf"]``."""
    return (maps.conj() * ifft2c(kspace)).sum(-3).abs()


# --------------------------------------------------------------------------
# total variation
# --------------------------------------------------------------------------
def grad2d(x: torch.Tensor) -> torch.Tensor:
    """Forward differences along H and W (zero at the last row / column).
    [..., H, W] -> [2, ..., H, W]."""
    dh = torch.zeros_like(x)
    dv = torch.zeros_like(x)
    dh[..., :-1, :] = x[..., 1:, :] - x[..., :-1, :]
    dv[..., :, :-1] = x[..., :, 1:] - x[..., :, :-1]
    return torch.stack([dh, dv])


def grad2d_adj(p: torch.Tensor) -> torch.Tensor:
    """Exact adjoint of ``grad2d`` (minus the divergence). [2, ..., H, W] -> [..., H, W]."""
    ph, pv = p[0], p[1]
    out = torch.zeros_like(ph)
    out[..., :-1, :] -= ph[..., :-1, :]
    out[..., 1:, :] += ph[..., :-1, :]
    out[..., :, :-1] -= pv[..., :, :-1]
    out[..., :, 1:] += pv[..., :, :-1]
    return out


def tv(x: torch.Tensor) -> torch.Tensor:
    """Isotropic TV, summed over the last two dims: [..., H, W] -> [...]."""
    g = grad2d(x)
    return torch.sqrt((g.abs() ** 2).sum(0)).sum(DIMS)


def _project_unit_ball(p: torch.Tensor) -> torch.Tensor:
    norm = torch.sqrt((p.abs() ** 2).sum(0, keepdim=True))
    return p / torch.clamp(norm, min=1.0)


def tv_prox(b: torch.Tensor, mu, n_iter: int = 10, p0: torch.Tensor | None = None):
    """argmin_x 0.5 ||x - b||^2 + mu * TV(x), by FGP on the dual.

    ``mu`` is a float or a tensor broadcastable to ``b`` (one value per lambda).
    Returns (x, p); pass ``p`` back as ``p0`` to warm-start the next call.
    """
    mu = torch.as_tensor(mu, dtype=b.real.dtype, device=b.device)
    p = torch.zeros((2,) + b.shape, dtype=b.dtype, device=b.device) if p0 is None else p0
    r, t = p, 1.0
    step = 1.0 / (8.0 * mu)                         # ||grad2d||^2 <= 8
    for _ in range(n_iter):
        p_new = _project_unit_ball(r + step * grad2d(b - mu * grad2d_adj(r)))
        t_new = (1.0 + math.sqrt(1.0 + 4.0 * t * t)) / 2.0
        r = p_new + ((t - 1.0) / t_new) * (p_new - p)
        p, t = p_new, t_new
    return b - mu * grad2d_adj(p), p


# --------------------------------------------------------------------------
# FISTA-TV
# --------------------------------------------------------------------------
def slice_objective(op: SenseOp, x: torch.Tensor, y: torch.Tensor, lam) -> torch.Tensor:
    """0.5 ||A x - y||^2 + lam TV(x) of every slice: [..., S, H, W] -> [..., S].

    ``lam`` is a float or a tensor broadcastable to [..., S] (e.g. [L, 1])."""
    data = 0.5 * (op.forward(x) - y).abs().pow(2).sum((-3, -2, -1))
    return data + torch.as_tensor(lam, dtype=data.dtype, device=data.device) * tv(x)


def objective(op: SenseOp, x: torch.Tensor, y: torch.Tensor, lam) -> torch.Tensor:
    """The objective summed over slices: [..., S, H, W] -> [...]. With a list of
    L lambdas and x of shape [L, S, H, W], returns one value per lambda."""
    lam = torch.as_tensor(lam, dtype=x.real.dtype, device=x.device)
    return slice_objective(op, x, y, lam.reshape(-1, 1) if lam.ndim else lam).sum(-1)


def fista_tv(y: torch.Tensor, maps: torch.Tensor, mask: torch.Tensor, lam,
             n_iter: int = 100, n_inner: int = 10, monotone: bool = True,
             callback=None) -> torch.Tensor:
    """FISTA for 0.5 ||A x - y||^2 + lam TV(x).

    y    : [S, C, H, W] complex undersampled k-space (zero off the mask)
    maps : [S, C, H, W] complex coil maps
    mask : [W] phase-encode mask
    lam  : float -> returns [S, H, W]; sequence of L floats -> returns [L, S, H, W]
           (all values solved together in one batch)
    monotone : use MFISTA (Beck & Teboulle 2009): an iterate is only accepted
           if it lowers the objective of its slice. The TV prox is inexact
           (``n_inner`` dual steps), and plain FISTA lets those errors build
           up through the momentum: for large lam its objective climbs back up
           after a few dozen iterations. MFISTA does not, at the cost of one
           extra objective evaluation per iteration.
    callback(k, x) is called after every iteration (e.g. to track convergence).
    Starts from A^H y; step size 1 / ||A^H A||.
    """
    op = SenseOp(maps, mask)
    batched = np.ndim(lam) > 0
    lam_t = torch.as_tensor(lam, dtype=maps.real.dtype, device=maps.device)
    if batched:
        lam_t = lam_t.reshape(-1, 1, 1, 1)          # broadcasts over [L, S, H, W]
    lam_s = lam_t[..., 0, 0] if batched else lam_t  # broadcasts over [L, S]
    step = 1.0 / op.lipschitz()
    mu = step * lam_t

    aty = op.adjoint(y)
    x = aty.expand((len(lam),) + aty.shape).clone() if batched else aty.clone()
    z, t, p = x, 1.0, None
    fx = slice_objective(op, x, y, lam_s) if monotone else None
    for k in range(n_iter):
        u, p = tv_prox(z - step * (op.normal(z) - aty), mu, n_inner, p)
        t_new = (1.0 + math.sqrt(1.0 + 4.0 * t * t)) / 2.0
        if monotone:
            fu = slice_objective(op, u, y, lam_s)
            x_new = torch.where((fu <= fx)[..., None, None], u, x)
            fx = torch.minimum(fu, fx)
            z = x_new + (t / t_new) * (u - x_new) + ((t - 1.0) / t_new) * (x_new - x)
        else:
            x_new = u
            z = x_new + ((t - 1.0) / t_new) * (x_new - x)
        x, t = x_new, t_new
        if callback is not None:
            callback(k, x)
    return x


# --------------------------------------------------------------------------
# numpy convenience wrappers (take a case from t1t2.evaluate.undersample)
# --------------------------------------------------------------------------
def to_torch(a: np.ndarray, device) -> torch.Tensor:
    """NumPy array -> tensor on ``device`` (same dtype)."""
    return torch.from_numpy(np.ascontiguousarray(a)).to(device)


def fista_tv_case(case: dict, lam, device="cpu", **kw) -> np.ndarray:
    """Run FISTA-TV on one case; returns the magnitude [S, H, W] (or [L, S, H, W])."""
    x = fista_tv(to_torch(case["kspace"], device), to_torch(case["maps"], device),
                 to_torch(case["mask"], device), lam, **kw)
    return x.abs().cpu().numpy()
