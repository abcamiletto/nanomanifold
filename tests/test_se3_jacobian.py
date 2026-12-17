import numpy as np
import pytest
from conftest import ATOL, TEST_BATCH_DIMS, TEST_PRECISIONS, identity_se3, random_se3

from nanomanifold import SE3, SO3

TEST_ANGLES = [0.0, 1e-9, 1e-5, 1e-3, 0.1, 0.175, 0.18, 0.185, 0.19, 0.5, 0.99, 1.0, 1.01, 2.0, np.pi - 1e-3, np.pi]
JACOBIANS = [SE3.left_jacobian, SE3.right_jacobian, SE3.left_jacobian_inv, SE3.right_jacobian_inv]
JACOBIAN_IDS = ["J_l", "J_r", "J_l_inv", "J_r_inv"]


def _tangents_at(angles, precision=64):
    axes = np.random.randn(len(angles), 3)
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    omega = np.asarray(angles)[:, None] * axes
    rho = np.random.randn(len(angles), 3)
    return np.concatenate([omega, rho], axis=-1).astype(f"float{precision}")


@pytest.mark.parametrize("batch_dims", [*TEST_BATCH_DIMS, (0,)])
@pytest.mark.parametrize("precision", TEST_PRECISIONS)
def test_adjoint_identities(batch_dims, precision):
    dtype = np.dtype(f"float{precision}")
    eye = np.broadcast_to(np.eye(6, dtype=dtype), batch_dims + (6, 6))
    atol = ATOL[precision] * 5

    Ad_id = SE3.adjoint(identity_se3(batch_dims=batch_dims, precision=precision))
    assert Ad_id.shape == batch_dims + (6, 6)
    assert Ad_id.dtype == dtype
    assert np.allclose(Ad_id, eye, atol=atol)

    T1 = random_se3(batch_dims=batch_dims, precision=precision)
    T2 = random_se3(batch_dims=batch_dims, precision=precision)
    Ad1 = SE3.adjoint(T1)
    Ad2 = SE3.adjoint(T2)

    assert np.allclose(SE3.adjoint(SE3.multiply(T1, T2)), Ad1 @ Ad2, atol=atol * 5)
    assert np.allclose(Ad1 @ SE3.adjoint(SE3.inverse(T1)), eye, atol=atol * 5)


def test_adjoint_hat_conjugation_and_exp():
    """Verify hat(Ad(T) @ xi) == M(T) @ hat(xi) @ M(T)^-1 and T @ exp(xi) @ T^-1 == exp(Ad(T) @ xi)."""
    T = random_se3(batch_dims=(8,), precision=64)
    xi = 0.4 * np.random.randn(8, 6)

    ad_xi = (SE3.adjoint(T) @ xi[..., None])[..., 0]
    M = SE3.to_matrix(T)
    M_inv = SE3.to_matrix(SE3.inverse(T))

    assert np.allclose(SE3.hat(ad_xi), M @ SE3.hat(xi) @ M_inv, atol=1e-12)
    assert np.allclose(
        SE3.to_matrix(SE3.multiply(SE3.multiply(T, SE3.exp(xi)), SE3.inverse(T))),
        SE3.to_matrix(SE3.exp(ad_xi)),
        atol=1e-12,
    )


@pytest.mark.parametrize("batch_dims", [*TEST_BATCH_DIMS, (0,)])
@pytest.mark.parametrize("precision", TEST_PRECISIONS)
@pytest.mark.parametrize("fn", JACOBIANS, ids=JACOBIAN_IDS)
def test_jacobian_zero_vector(batch_dims, precision, fn):
    dtype = np.dtype(f"float{precision}")
    zero = np.zeros(batch_dims + (6,), dtype=dtype)

    J = fn(zero)

    assert J.shape == batch_dims + (6, 6)
    assert J.dtype == dtype
    assert np.allclose(J, np.broadcast_to(np.eye(6, dtype=dtype), batch_dims + (6, 6)), atol=ATOL[precision])


@pytest.mark.parametrize("precision", [*TEST_PRECISIONS, 64])
def test_jacobian_identities(precision):
    xi = _tangents_at(TEST_ANGLES, precision=precision)
    eye = np.broadcast_to(np.eye(6, dtype=xi.dtype), xi.shape[:-1] + (6, 6))
    atol = {16: 3e-2, 32: 1e-5, 64: 1e-12}[precision]

    Jl = SE3.left_jacobian(xi)
    Jr = SE3.right_jacobian(xi)
    Jl_inv = SE3.left_jacobian_inv(xi)
    Jr_inv = SE3.right_jacobian_inv(xi)
    Ad = SE3.adjoint(SE3.exp(xi))

    assert Jl.dtype == xi.dtype
    assert Jl_inv.dtype == xi.dtype
    assert SE3.left_jacobian(xi[-2]).dtype == xi.dtype
    assert SE3.left_jacobian_inv(xi[-2]).dtype == xi.dtype
    assert np.allclose(Jl @ Jl_inv, eye, atol=atol)
    assert np.allclose(Jl_inv @ Jl, eye, atol=atol)
    assert np.allclose(Jr @ Jr_inv, eye, atol=atol)
    assert np.allclose(Jr_inv @ Jr, eye, atol=atol)

    assert np.allclose(Jr, SE3.left_jacobian(-xi), atol=atol)
    assert np.allclose(Jr_inv, SE3.left_jacobian_inv(-xi), atol=atol)
    assert np.allclose(Ad @ Jr, Jl, atol=atol)

    # Block structure matches [omega, rho] ordering: [[J_so3, 0], [Q, J_so3]] and Q_inv == -J_so3^-1 @ Q @ J_so3^-1.
    J_so3 = SO3.left_jacobian(xi[..., :3])
    J_so3_inv = SO3.left_jacobian_inv(xi[..., :3])
    assert np.allclose(Jl[..., :3, :3], J_so3, atol=atol)
    assert np.allclose(Jl[..., 3:, 3:], J_so3, atol=atol)
    assert np.allclose(Jl[..., :3, 3:], 0.0, atol=atol)
    assert np.allclose(Jl_inv[..., 3:, :3], -(J_so3_inv @ Jl[..., 3:, :3] @ J_so3_inv), atol=atol)


def test_jacobian_beyond_pi():
    """SE(3) J_l and J_r are entire functions and satisfy Ad(exp(xi)) @ J_r == J_l past π."""
    xi = _tangents_at([np.pi + 0.5, 2 * np.pi, 3 * np.pi], precision=64)
    Jl = SE3.left_jacobian(xi)
    Jr = SE3.right_jacobian(xi)
    Ad = SE3.adjoint(SE3.exp(xi))

    assert np.all(np.isfinite(Jl))
    assert np.all(np.isfinite(Jr))
    assert np.allclose(Ad @ Jr, Jl, atol=1e-11)


def test_jacobian_finite_differences():
    """Verify exp(xi + dxi) @ exp(xi)^-1 ≈ exp(J_l(xi) dxi) and exp(xi)^-1 @ exp(xi + dxi) ≈ exp(J_r(xi) dxi)."""
    angles = [0.0, 1e-9, 1e-5, 1e-2, 0.175, 0.18, 0.185, 0.5, 0.99, 1.0, 1.01, 2.0, np.pi - 1e-3]
    xi = _tangents_at(angles, precision=64)
    eps = 1e-7

    Jl = SE3.left_jacobian(xi)
    Jr = SE3.right_jacobian(xi)
    T = SE3.exp(xi)
    T_inv = SE3.inverse(T)

    Jl_fd = np.zeros_like(Jl)
    Jr_fd = np.zeros_like(Jr)
    for k in range(6):
        d = np.zeros_like(xi)
        d[..., k] = eps
        T_plus = SE3.exp(xi + d)
        T_minus = SE3.exp(xi - d)

        Jl_fd[..., :, k] = (SE3.log(SE3.multiply(T_plus, T_inv)) - SE3.log(SE3.multiply(T_minus, T_inv))) / (2 * eps)
        Jr_fd[..., :, k] = (SE3.log(SE3.multiply(T_inv, T_plus)) - SE3.log(SE3.multiply(T_inv, T_minus))) / (2 * eps)

    assert np.allclose(Jl, Jl_fd, atol=1e-6)
    assert np.allclose(Jr, Jr_fd, atol=1e-6)


@pytest.mark.parametrize("fn", JACOBIANS, ids=JACOBIAN_IDS)
def test_float32_gradients_match_float64_and_gradcheck_at_zero(fn):
    torch = pytest.importorskip("torch")
    xi_np = _tangents_at(TEST_ANGLES, precision=64)
    weights = np.random.randn(len(TEST_ANGLES), 6, 6)

    grads = []
    for dtype in (torch.float32, torch.float64):
        xi = torch.tensor(xi_np, dtype=dtype, requires_grad=True)
        (fn(xi) * torch.tensor(weights, dtype=dtype)).sum().backward()
        assert torch.isfinite(xi.grad).all()
        grads.append(xi.grad.double().numpy())
    assert np.allclose(*grads, atol=1e-4)

    xi_zero = torch.zeros(6, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(fn, (xi_zero,), eps=1e-6, atol=1e-6)
