import numpy as np
import pytest
from conftest import ATOL, TEST_BATCH_DIMS, TEST_PRECISIONS, random_quaternion

from nanomanifold import SE3, SO3

TEST_ANGLES = [0.0, 1e-9, 1e-5, 1e-3, 0.1, 0.175, 0.18, 0.185, 0.19, 0.5, 1.0, 2.0, np.pi - 1e-3, np.pi]
JACOBIANS = [SO3.left_jacobian, SO3.right_jacobian, SO3.left_jacobian_inv, SO3.right_jacobian_inv]
JACOBIAN_IDS = ["J_l", "J_r", "J_l_inv", "J_r_inv"]


def _tangents_at(angles, precision=64):
    axes = np.random.randn(len(angles), 3)
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    return (np.asarray(angles)[:, None] * axes).astype(f"float{precision}")


@pytest.mark.parametrize("batch_dims", [*TEST_BATCH_DIMS, (0,)])
@pytest.mark.parametrize("precision", TEST_PRECISIONS)
@pytest.mark.parametrize("fn", JACOBIANS, ids=JACOBIAN_IDS)
def test_jacobian_zero_vector(batch_dims, precision, fn):
    dtype = np.dtype(f"float{precision}")
    zero = np.zeros(batch_dims + (3,), dtype=dtype)

    J = fn(zero)

    assert J.shape == batch_dims + (3, 3)
    assert J.dtype == dtype
    assert np.allclose(J, np.broadcast_to(np.eye(3, dtype=dtype), batch_dims + (3, 3)), atol=ATOL[precision])


@pytest.mark.parametrize("precision", [*TEST_PRECISIONS, 64])
def test_jacobian_identities(precision):
    phi = _tangents_at(TEST_ANGLES, precision=precision)
    eye = np.broadcast_to(np.eye(3, dtype=phi.dtype), phi.shape[:-1] + (3, 3))
    atol = {16: 2e-2, 32: 1e-5, 64: 1e-12}[precision]

    Jl = SO3.left_jacobian(phi)
    Jr = SO3.right_jacobian(phi)
    Jl_inv = SO3.left_jacobian_inv(phi)
    Jr_inv = SO3.right_jacobian_inv(phi)
    R = SO3.to_rotmat(SO3.exp(phi))

    assert Jl.dtype == phi.dtype
    assert Jl_inv.dtype == phi.dtype
    assert SO3.left_jacobian(phi[-2]).dtype == phi.dtype
    assert SO3.left_jacobian_inv(phi[-2]).dtype == phi.dtype
    assert np.allclose(Jl @ Jl_inv, eye, atol=atol)
    assert np.allclose(Jl_inv @ Jl, eye, atol=atol)
    assert np.allclose(Jr @ Jr_inv, eye, atol=atol)
    assert np.allclose(Jr_inv @ Jr, eye, atol=atol)

    assert np.allclose(Jr, SO3.left_jacobian(-phi), atol=atol)
    assert np.allclose(Jr, np.swapaxes(Jl, -1, -2), atol=atol)
    assert np.allclose(Jr_inv, SO3.left_jacobian_inv(-phi), atol=atol)
    assert np.allclose(Jr_inv, np.swapaxes(Jl_inv, -1, -2), atol=atol)
    assert np.allclose(R @ Jr, Jl, atol=atol)


def test_jacobian_finite_differences():
    """Verify exp(phi + dphi) @ exp(phi)^-1 ≈ exp(J_l(phi) dphi) and exp(phi)^-1 @ exp(phi + dphi) ≈ exp(J_r(phi) dphi)."""
    angles = [0.0, 1e-9, 1e-5, 1e-2, 0.175, 0.18, 0.185, 0.5, 1.0, 2.0, np.pi - 1e-3]
    phi = _tangents_at(angles, precision=64)
    eps = 1e-7

    Jl = SO3.left_jacobian(phi)
    Jr = SO3.right_jacobian(phi)
    q = SO3.exp(phi)
    q_inv = SO3.inverse(q)

    Jl_fd = np.zeros_like(Jl)
    Jr_fd = np.zeros_like(Jr)
    for k in range(3):
        d = np.zeros_like(phi)
        d[..., k] = eps
        q_plus = SO3.exp(phi + d)
        q_minus = SO3.exp(phi - d)

        Jl_fd[..., :, k] = (SO3.log(SO3.multiply(q_plus, q_inv)) - SO3.log(SO3.multiply(q_minus, q_inv))) / (2 * eps)
        Jr_fd[..., :, k] = (SO3.log(SO3.multiply(q_inv, q_plus)) - SO3.log(SO3.multiply(q_inv, q_minus))) / (2 * eps)

    assert np.allclose(Jl, Jl_fd, atol=1e-7)
    assert np.allclose(Jr, Jr_fd, atol=1e-7)


def test_left_jacobian_consistent_with_se3_exp_log():
    phi = _tangents_at(TEST_ANGLES, precision=64)
    rho = np.random.randn(*phi.shape)
    xi = np.concatenate([phi, rho], axis=-1)

    T = SE3.exp(xi)
    assert np.allclose(T[..., 4:7], (SO3.left_jacobian(phi) @ rho[..., None])[..., 0], atol=1e-12)
    assert np.allclose((SO3.left_jacobian_inv(phi) @ T[..., 4:7, None])[..., 0], rho, atol=1e-12)


def test_jacobian_beyond_pi():
    """J_l and J_r are entire functions and remain finite and accurate past π."""
    phi = _tangents_at([np.pi + 0.5, 2 * np.pi, 3 * np.pi], precision=64)
    Jl = SO3.left_jacobian(phi)
    Jr = SO3.right_jacobian(phi)
    R = SO3.to_rotmat(SO3.exp(phi))

    assert np.all(np.isfinite(Jl))
    assert np.all(np.isfinite(Jr))
    assert np.allclose(Jr, np.swapaxes(Jl, -1, -2), atol=1e-12)
    assert np.allclose(R @ Jr, Jl, atol=1e-12)


@pytest.mark.parametrize("batch_dims", TEST_BATCH_DIMS)
@pytest.mark.parametrize("precision", TEST_PRECISIONS)
def test_adjoint_identities(batch_dims, precision):
    q1 = random_quaternion(batch_dims=batch_dims, precision=precision)
    q2 = random_quaternion(batch_dims=batch_dims, precision=precision)
    w = np.random.randn(*batch_dims, 3).astype(f"float{precision}")
    atol = ATOL[precision] * 5

    Ad1 = SO3.adjoint(q1)
    Ad2 = SO3.adjoint(q2)

    assert Ad1.shape == batch_dims + (3, 3)
    assert Ad1.dtype == q1.dtype
    assert np.allclose(Ad1, SO3.to_rotmat(q1), atol=atol)
    assert np.allclose(SO3.adjoint(SO3.multiply(q1, q2)), Ad1 @ Ad2, atol=atol)
    assert np.allclose(SO3.adjoint(SO3.inverse(q1)), np.swapaxes(Ad1, -1, -2), atol=atol)
    assert np.allclose(SO3.hat((Ad1 @ w[..., None])[..., 0]), Ad1 @ SO3.hat(w) @ np.swapaxes(Ad1, -1, -2), atol=atol)


@pytest.mark.parametrize("fn", JACOBIANS, ids=JACOBIAN_IDS)
def test_float32_gradients_match_float64_and_gradcheck_at_zero(fn):
    torch = pytest.importorskip("torch")
    phi_np = _tangents_at(TEST_ANGLES, precision=64)
    weights = np.random.randn(len(TEST_ANGLES), 3, 3)

    grads = []
    for dtype in (torch.float32, torch.float64):
        phi = torch.tensor(phi_np, dtype=dtype, requires_grad=True)
        (fn(phi) * torch.tensor(weights, dtype=dtype)).sum().backward()
        assert torch.isfinite(phi.grad).all()
        grads.append(phi.grad.double().numpy())
    assert np.allclose(*grads, atol=1e-5)

    phi_zero = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(fn, (phi_zero,), eps=1e-6, atol=1e-6)
