"""Lie-algebra maps of SE(3): ``exp``/``log``, ``hat``/``vee``, ``adjoint``, and left/right Jacobians.

Tangent vectors are ``(..., 6)`` arrays ``[ω, ρ]``: rotation first, then translation. ``exp`` and ``log`` apply the
SO(3) left Jacobian ``J_l(ω)`` and its inverse to the translation without forming the 3x3 matrix. The 6x6 SE(3) left
Jacobian and its inverse are block lower-triangular with diagonal blocks ``J_l(ω)`` (or ``J_l(ω)⁻¹``) and off-diagonal
block ``D(J_l(ω))[ρ]`` (or ``D(J_l(ω)⁻¹)[ρ]``), whose ``θ``-derivative coefficients switch to their series in ``θ²``
below ``θ = 1`` where the closed forms would lose ``O(eps/θ⁴)`` to cancellation.
"""

from types import ModuleType
from typing import Any

from jaxtyping import Float

from nanomanifold import SO3
from nanomanifold.common import get_namespace
from nanomanifold.SO3.lie import _WINDOW_CAP, _apply, _left_jacobian_coeffs, _left_jacobian_inv_coeff, _matrix, _series
from nanomanifold.SO3.primitives.quaternion import QuaternionConvention

# Taylor coefficients in θ² of A₁ = 2·dA/d(θ²), B₁ = 2·dB/d(θ²) and C₁ = 2·dC/d(θ²); exact to float64 eps on θ ≤ 1.
_A1 = (
    -1 / 12,
    1 / 180,
    -1 / 6720,
    1 / 453600,
    -1 / 47900160,
    1 / 7264857600,
    -1 / 1494484992000,
    1 / 400148356608000,
    -1 / 135161222676480000,
)
_B1 = (
    -1 / 60,
    1 / 1260,
    -1 / 60480,
    1 / 4989600,
    -1 / 622702080,
    1 / 108972864000,
    -1 / 25406244864000,
    1 / 7602818775552000,
    -1 / 2838385676206080000,
)
_C1 = (
    1 / 360,
    1 / 7560,
    1 / 201600,
    1 / 5987520,
    691 / 130767436800,
    1 / 6227020800,
    3617 / 762187345920000,
    43867 / 319318388573184000,
    174611 / 44603203483238400000,
    77683 / 705055001969590272000,
)


def exp(xi: Float[Any, "... 6"], *, convention: QuaternionConvention = "wxyz", xp: ModuleType | None = None) -> Float[Any, "... 7"]:
    """Map se(3) tangent vectors ``[ω, ρ]`` ``(..., 6)`` to transforms ``(..., 7)``: ``[SO3.exp(ω), J_l(ω) ρ]``."""
    if xp is None:
        xp = get_namespace(xi)

    omega = xi[..., :3]
    rho = xi[..., 3:6]

    A, B = _left_jacobian_coeffs(xp.sum(omega * omega, axis=-1, keepdims=True), xp)
    t = _apply(omega, A, B, rho, xp)

    return xp.concatenate([SO3.exp(omega, convention=convention, xp=xp), t], axis=-1)


def log(T: Float[Any, "... 7"], *, convention: QuaternionConvention = "wxyz", xp: ModuleType | None = None) -> Float[Any, "... 6"]:
    """Map transforms ``(..., 7)`` to se(3) tangent vectors ``[ω, ρ]`` ``(..., 6)``: ``[SO3.log(q), J_l(ω)⁻¹ t]``."""
    if xp is None:
        xp = get_namespace(T)

    omega = SO3.log(T[..., :4], convention=convention, xp=xp)
    t = T[..., 4:7]

    C = _left_jacobian_inv_coeff(xp.sum(omega * omega, axis=-1, keepdims=True), xp)
    rho = _apply(omega, -0.5, C, t, xp)

    return xp.concatenate([omega, rho], axis=-1)


def hat(xi: Float[Any, "... 6"], *, xp: ModuleType | None = None) -> Float[Any, "... 4 4"]:
    """4x4 matrices ``[[SO3.hat(ω), ρ], [0, 0]]`` ``(..., 4, 4)`` of tangent vectors ``[ω, ρ]`` ``(..., 6)``."""
    if xp is None:
        xp = get_namespace(xi)
    top = xp.concatenate([SO3.hat(xi[..., :3], xp=xp), xi[..., 3:6, None]], axis=-1)  # (..., 3, 4)
    return xp.concatenate([top, xp.zeros_like(top[..., :1, :])], axis=-2)


def vee(Xi: Float[Any, "... 4 4"], *, xp: ModuleType | None = None) -> Float[Any, "... 6"]:
    """Inverse of ``hat``: the tangent vectors ``[ω, ρ]`` ``(..., 6)`` of se(3) matrices ``(..., 4, 4)``."""
    if xp is None:
        xp = get_namespace(Xi)
    return xp.concatenate([SO3.vee(Xi[..., :3, :3], xp=xp), Xi[..., :3, 3]], axis=-1)


def adjoint(T: Float[Any, "... 7"], *, convention: QuaternionConvention = "wxyz", xp: ModuleType | None = None) -> Float[Any, "... 6 6"]:
    """6x6 adjoint matrices ``[[R, 0], [hat(t) @ R, R]]`` ``(..., 6, 6)`` transforming se(3) tangents ``[ω, ρ]``."""
    if xp is None:
        xp = get_namespace(T)
    R = SO3.to_rotmat(T[..., :4], convention=convention, xp=xp)
    t_hat = SO3.hat(T[..., 4:7], xp=xp)
    return _block_lower(R, t_hat @ R, xp)


def left_jacobian(xi: Float[Any, "... 6"], *, xp: ModuleType | None = None) -> Float[Any, "... 6 6"]:
    """Left Jacobian ``J_l(ξ)`` ``(..., 6, 6)`` of SE(3), so ``exp(ξ + δξ) ≈ exp(J_l(ξ) δξ) @ exp(ξ)``."""
    if xp is None:
        xp = get_namespace(xi)

    omega = xi[..., :3]
    rho = xi[..., 3:6]
    theta_sq = xp.sum(omega * omega, axis=-1, keepdims=True)
    A, B = _left_jacobian_coeffs(theta_sq, xp)
    J = _matrix(omega, A, B, xp)

    # Q = D(J_l(ω))[ρ] = A·ρ̂ + B·(ω̂ρ̂ + ρ̂ω̂) + (ω·ρ)·(A₁·ω̂ + B₁·ω̂²).
    # Above _WINDOW_CAP, A and B are already in their closed forms, so A₁ and B₁ reuse them directly.
    small = theta_sq < _WINDOW_CAP**2
    safe_sq = xp.where(small, xp.ones_like(theta_sq), theta_sq)
    theta = xp.sqrt(safe_sq)
    A1 = xp.where(small, _series(theta_sq, _A1), (xp.sin(theta) / theta - 2.0 * A) / safe_sq)
    B1 = xp.where(small, _series(theta_sq, _B1), (A - 3.0 * B) / safe_sq)

    W = SO3.hat(omega, xp=xp)
    P = SO3.hat(rho, xp=xp)
    dot = xp.sum(omega * rho, axis=-1, keepdims=True)
    Q = A[..., None] * P + B[..., None] * (W @ P + P @ W) + (dot * A1)[..., None] * W + (dot * B1)[..., None] * (W @ W)
    return _block_lower(J, Q, xp)


def right_jacobian(xi: Float[Any, "... 6"], *, xp: ModuleType | None = None) -> Float[Any, "... 6 6"]:
    """Right Jacobian ``J_r(ξ) = J_l(-ξ)`` ``(..., 6, 6)`` of SE(3), so ``exp(ξ + δξ) ≈ exp(ξ) @ exp(J_r(ξ) δξ)``."""
    return left_jacobian(-xi, xp=xp)


def left_jacobian_inv(xi: Float[Any, "... 6"], *, xp: ModuleType | None = None) -> Float[Any, "... 6 6"]:
    """Inverse left Jacobian ``J_l(ξ)⁻¹`` ``(..., 6, 6)`` of SE(3); nonsingular for ``|ω| < 2π``."""
    if xp is None:
        xp = get_namespace(xi)

    omega = xi[..., :3]
    rho = xi[..., 3:6]
    theta_sq = xp.sum(omega * omega, axis=-1, keepdims=True)
    C = _left_jacobian_inv_coeff(theta_sq, xp)
    J_inv = _matrix(omega, -0.5, C, xp)

    # Q_inv = D(J_l(ω)⁻¹)[ρ] = -ρ̂/2 + C·(ω̂ρ̂ + ρ̂ω̂) + (ω·ρ)·C₁·ω̂².
    # Above _WINDOW_CAP, C is already in its closed form, so C₁ reuses it directly.
    small = theta_sq < _WINDOW_CAP**2
    safe_sq = xp.where(small, xp.ones_like(theta_sq), theta_sq)
    sin_half = xp.sin(xp.sqrt(safe_sq) / 2.0)
    C1 = xp.where(small, _series(theta_sq, _C1), (0.25 / (sin_half * sin_half) - 1.0 / safe_sq - C) / safe_sq)

    W = SO3.hat(omega, xp=xp)
    P = SO3.hat(rho, xp=xp)
    dot = xp.sum(omega * rho, axis=-1, keepdims=True)
    Q_inv = -0.5 * P + C[..., None] * (W @ P + P @ W) + (dot * C1)[..., None] * (W @ W)
    return _block_lower(J_inv, Q_inv, xp)


def right_jacobian_inv(xi: Float[Any, "... 6"], *, xp: ModuleType | None = None) -> Float[Any, "... 6 6"]:
    """Inverse right Jacobian ``J_r(ξ)⁻¹ = J_l(-ξ)⁻¹`` ``(..., 6, 6)`` of SE(3); nonsingular for ``|ω| < 2π``."""
    return left_jacobian_inv(-xi, xp=xp)


def _block_lower(diag: Any, off: Any, xp: ModuleType) -> Any:
    """Assemble the 6x6 block lower-triangular matrix ``[[diag, 0], [off, diag]]``."""
    top = xp.concatenate([diag, xp.zeros_like(diag)], axis=-1)
    bottom = xp.concatenate([off, diag], axis=-1)
    return xp.concatenate([top, bottom], axis=-2)
