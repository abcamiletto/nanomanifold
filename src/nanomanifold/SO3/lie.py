"""Lie-algebra maps of SO(3): ``exp``/``log``, ``hat``/``vee``, ``adjoint``, and left/right Jacobians.

The left Jacobian ``J_l(w) = I + A·ŵ + B·ŵ²`` and its inverse ``J_l⁻¹(w) = I - ŵ/2 + C·ŵ²`` have coefficients that
are functions of ``θ = |w|``. Closed forms such as ``(θ - sin θ)/θ³`` lose about ``eps/θ²`` relative to cancellation,
and their gradients more, so below a window the coefficients come from their series in ``θ²``, truncated after ``θ⁸``.
The first dropped term is at most ``6.4e-9·θ¹⁰`` relative (the inverse coefficient's), so the series is exact to
machine precision up to ``θ = (eps / 6.4e-9)^(1/10)``, which is 0.18 rad in float64. The window is capped at 1 rad:
float32 gains nothing past it, and float16 would need the coefficients it underflows to subnormals.
"""

from types import ModuleType
from typing import Any

from jaxtyping import Float

from nanomanifold import common
from nanomanifold.common import get_namespace

from .convert import from_axis_angle, to_axis_angle, to_rotmat
from .primitives.quaternion import QuaternionConvention

# Taylor coefficients in θ² of A = Σ (-θ²)ᵏ/(2k+2)! and B = Σ (-θ²)ᵏ/(2k+3)!.
_A = (1 / 2, -1 / 24, 1 / 720, -1 / 40320, 1 / 3628800)
_B = (1 / 6, -1 / 120, 1 / 5040, -1 / 362880, 1 / 39916800)
# Taylor coefficients in θ² of C = Σ |B₂ₖ₊₂|·θ²ᵏ/(2k+2)!, B the Bernoulli numbers.
_C = (1 / 12, 1 / 720, 1 / 30240, 1 / 1209600, 1 / 47900160)
# Maximum series window (rad); SE3.lie relies on A, B, C being in their closed forms above this cap.
_WINDOW_CAP = 1.0


def exp(w: Float[Any, "... 3"], *, convention: QuaternionConvention = "wxyz", xp: ModuleType | None = None) -> Float[Any, "... 4"]:
    """Map so(3) tangent vectors ``(..., 3)`` to quaternions ``(..., 4)``; the same as ``from_axis_angle``."""
    return from_axis_angle(w, convention=convention, xp=xp)


def log(q: Float[Any, "... 4"], *, convention: QuaternionConvention = "wxyz", xp: ModuleType | None = None) -> Float[Any, "... 3"]:
    """Map quaternions ``(..., 4)`` to so(3) tangent vectors ``(..., 3)`` of norm ``<= π``; the same as ``to_axis_angle``."""
    return to_axis_angle(q, convention=convention, xp=xp)


def hat(w: Float[Any, "... 3"], *, xp: ModuleType | None = None) -> Float[Any, "... 3 3"]:
    """Skew-symmetric matrices ``(..., 3, 3)`` of vectors ``(..., 3)``, so that ``hat(w) @ p == cross(w, p)``."""
    if xp is None:
        xp = get_namespace(w)
    w1, w2, w3 = w[..., 0], w[..., 1], w[..., 2]
    zero = xp.zeros_like(w1)
    rows = [[zero, -w3, w2], [w3, zero, -w1], [-w2, w1, zero]]
    return xp.stack([xp.stack(row, axis=-1) for row in rows], axis=-2)


def vee(W: Float[Any, "... 3 3"], *, xp: ModuleType | None = None) -> Float[Any, "... 3"]:
    """Inverse of ``hat``: the vectors ``(..., 3)`` of skew-symmetric matrices ``(..., 3, 3)``."""
    if xp is None:
        xp = get_namespace(W)
    return xp.stack([W[..., 2, 1], W[..., 0, 2], W[..., 1, 0]], axis=-1)


def adjoint(q: Float[Any, "... 4"], *, convention: QuaternionConvention = "wxyz", xp: ModuleType | None = None) -> Float[Any, "... 3 3"]:
    """3x3 adjoint matrices ``(..., 3, 3)`` of rotations ``(..., 4)``; the same as ``to_rotmat``."""
    return to_rotmat(q, convention=convention, xp=xp)


def left_jacobian(w: Float[Any, "... 3"], *, xp: ModuleType | None = None) -> Float[Any, "... 3 3"]:
    """Left Jacobian ``J_l(w)`` ``(..., 3, 3)`` of SO(3), so ``exp(w + dw) ≈ exp(J_l(w) dw) @ exp(w)``."""
    if xp is None:
        xp = get_namespace(w)
    A, B = _left_jacobian_coeffs(xp.sum(w * w, axis=-1, keepdims=True), xp)
    return _matrix(w, A, B, xp)


def right_jacobian(w: Float[Any, "... 3"], *, xp: ModuleType | None = None) -> Float[Any, "... 3 3"]:
    """Right Jacobian ``J_r(w) = J_l(-w)`` ``(..., 3, 3)`` of SO(3), so ``exp(w + dw) ≈ exp(w) @ exp(J_r(w) dw)``."""
    return left_jacobian(-w, xp=xp)


def left_jacobian_inv(w: Float[Any, "... 3"], *, xp: ModuleType | None = None) -> Float[Any, "... 3 3"]:
    """Inverse left Jacobian ``J_l(w)⁻¹`` ``(..., 3, 3)`` of SO(3); nonsingular for ``|w| < 2π``."""
    if xp is None:
        xp = get_namespace(w)
    C = _left_jacobian_inv_coeff(xp.sum(w * w, axis=-1, keepdims=True), xp)
    return _matrix(w, -0.5, C, xp)


def right_jacobian_inv(w: Float[Any, "... 3"], *, xp: ModuleType | None = None) -> Float[Any, "... 3 3"]:
    """Inverse right Jacobian ``J_r(w)⁻¹ = J_l(-w)⁻¹`` ``(..., 3, 3)`` of SO(3); nonsingular for ``|w| < 2π``."""
    return left_jacobian_inv(-w, xp=xp)


def _small_angle(theta_sq: Any, xp: ModuleType) -> tuple[Any, Any, Any]:
    """Return the series-window mask, ``safe_sq`` and ``θ`` (both set to 1 inside the window), each ``(..., 1)``.

    Closed forms divided by ``safe_sq`` or ``θ`` stay finite in the masked branch, gradients included.
    """
    eps = common.safe_eps(theta_sq.dtype, xp, scale=1.0)
    window = min((eps / 6.4e-9) ** 0.1, _WINDOW_CAP)
    small = theta_sq < window**2
    safe_sq = xp.where(small, xp.ones_like(theta_sq), theta_sq)
    return small, safe_sq, xp.sqrt(safe_sq)


def _series(theta_sq: Any, coefficients: tuple[float, ...]) -> Any:
    """Evaluate ``Σₖ coefficients[k]·θ^(2k)`` by Horner's rule."""
    result = coefficients[-1]
    for c in coefficients[-2::-1]:
        result = c + theta_sq * result
    return result


def _left_jacobian_coeffs(theta_sq: Any, xp: ModuleType) -> tuple[Any, Any]:
    """Return ``(A, B)`` of ``J_l(w) = I + A·ŵ + B·ŵ²``, each of shape ``(..., 1)``."""
    # A = (1 - cos θ)/θ² written as 2·sin²(θ/2)/θ², free of cancellation.
    small, safe_sq, theta = _small_angle(theta_sq, xp)
    A = xp.where(small, _series(theta_sq, _A), 2.0 * xp.sin(theta / 2.0) ** 2 / safe_sq)
    B = xp.where(small, _series(theta_sq, _B), (theta - xp.sin(theta)) / (safe_sq * theta))
    return A, B


def _left_jacobian_inv_coeff(theta_sq: Any, xp: ModuleType) -> Any:
    """Return ``C`` of ``J_l(w)⁻¹ = I - ŵ/2 + C·ŵ²``, of shape ``(..., 1)``."""
    # C = (1 - (θ/2)·cot(θ/2))/θ², nonsingular through θ = π where sin(θ/2) = 1.
    small, safe_sq, theta = _small_angle(theta_sq, xp)
    cot_half = xp.cos(theta / 2.0) / xp.sin(theta / 2.0)
    return xp.where(small, _series(theta_sq, _C), (1.0 - 0.5 * theta * cot_half) / safe_sq)


def _matrix(w: Any, a: Any, b: Any, xp: ModuleType) -> Any:
    """Build ``I + a·ŵ + b·ŵ²`` of shape ``(..., 3, 3)`` for ``a``, ``b`` broadcastable to ``(..., 1)``."""
    # Multiply on the (..., 3) vector before unpacking components so NumPy 1.x never sees a 0-D scalar * Python float.
    aw = a * w
    bw = b * w
    x, y, z = w[..., 0], w[..., 1], w[..., 2]
    ax, ay, az = aw[..., 0], aw[..., 1], aw[..., 2]
    bx, by, bz = bw[..., 0], bw[..., 1], bw[..., 2]
    xx, yy, zz = bx * x, by * y, bz * z
    xy, xz, yz = bx * y, bx * z, by * z
    one = xp.ones_like(x)
    rows = (
        (one - (yy + zz), xy - az, xz + ay),
        (xy + az, one - (xx + zz), yz - ax),
        (xz - ay, yz + ax, one - (xx + yy)),
    )
    return xp.stack([xp.stack(row, axis=-1) for row in rows], axis=-2)


def _apply(w: Any, a: Any, b: Any, v: Any, xp: ModuleType) -> Any:
    """Return ``(I + a·ŵ + b·ŵ²) v = v + w × (a·v + b·(w × v))`` for ``a``, ``b`` broadcastable to ``(..., 1)``.

    Two cross products instead of the 3x3 matrix: no ``hat``, identity or batched ``matmul``. Adding ``v`` last keeps
    small angles more accurate than the matrix; near π the matrix is ~0.3 ulp better at p99, in every dtype.
    """
    return v + common.cross(w, a * v + b * common.cross(w, v, xp), xp)
