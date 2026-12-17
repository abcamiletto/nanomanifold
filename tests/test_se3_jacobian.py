import numpy as np
import pytest
from conftest import ATOL, identity_se3, jax_x64, random_se3

from nanomanifold import SE3, SO3
from nanomanifold.common import get_namespace_by_name

TEST_ANGLES = [0.0, 1e-9, 1e-5, 1e-3, 0.1, 0.175, 0.18, 0.185, 0.19, 0.5, 0.99, 1.0, 1.01, 2.0, np.pi - 1e-3, np.pi]
BATCH_SHAPES = [(), (0,), (2, 3)]


def _tangents_for_angles(angles, precision=64):
    rng = np.random.default_rng(0)
    axes = rng.normal(size=(len(angles), 3))
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    omega = np.asarray(angles)[:, None] * axes
    rho = rng.normal(size=(len(angles), 3))
    return np.concatenate([omega, rho], axis=-1).astype(f"float{precision}")


def _bounded_se3_tangents(batch_dims, precision, seed=0):
    """Random se(3) tangents with ``|ω| <= π`` (away from the 2π inverse singularity)."""
    rng = np.random.default_rng(seed)
    axes = rng.normal(size=(*batch_dims, 3))
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    angles = rng.uniform(0.0, np.pi, size=(*batch_dims, 1))
    rho = rng.normal(size=(*batch_dims, 3))
    return np.concatenate([angles * axes, rho], axis=-1).astype(f"float{precision}")


@pytest.mark.parametrize("batch_dims", BATCH_SHAPES)
@pytest.mark.parametrize("precision", [16, 32, 64])
def test_se3_adjoint_identity_and_group_properties(batch_dims, precision):
    dtype = np.dtype(f"float{precision}")
    atol = {16: 5e-2, 32: 1e-5, 64: 1e-12}[precision]

    T_id = identity_se3(batch_dims=batch_dims, precision=precision)
    Ad_id = SE3.adjoint(T_id)
    assert Ad_id.shape == batch_dims + (6, 6)
    assert Ad_id.dtype == dtype
    assert np.allclose(Ad_id, np.broadcast_to(np.eye(6, dtype=dtype), batch_dims + (6, 6)), atol=atol)

    T1 = random_se3(batch_dims=batch_dims, precision=precision)
    T2 = random_se3(batch_dims=batch_dims, precision=precision)
    Ad1 = SE3.adjoint(T1)
    Ad2 = SE3.adjoint(T2)

    assert np.allclose(SE3.adjoint(SE3.multiply(T1, T2)), Ad1 @ Ad2, atol=atol * 10)
    assert np.allclose(Ad1 @ SE3.adjoint(SE3.inverse(T1)), np.broadcast_to(np.eye(6, dtype=dtype), batch_dims + (6, 6)), atol=atol * 10)


def test_se3_adjoint_hat_conjugation_and_exp():
    """Verify hat(Ad(T) @ xi) == M(T) @ hat(xi) @ M(T)^-1 and T @ exp(xi) @ T^-1 == exp(Ad(T) @ xi)."""
    T = random_se3(batch_dims=(8,), precision=64)
    xi = 0.4 * np.random.default_rng(4).normal(size=(8, 6))

    Ad = SE3.adjoint(T)
    ad_xi = (Ad @ xi[..., None])[..., 0]

    M = SE3.to_matrix(T)
    M_inv = SE3.to_matrix(SE3.inverse(T))
    assert np.allclose(SE3.hat(ad_xi), M @ SE3.hat(xi) @ M_inv, atol=1e-12)

    lhs = SE3.to_matrix(SE3.multiply(SE3.multiply(T, SE3.exp(xi)), SE3.inverse(T)))
    rhs = SE3.to_matrix(SE3.exp(ad_xi))
    assert np.allclose(lhs, rhs, atol=1e-12)


def test_se3_adjoint_supports_xyzw():
    T = random_se3(batch_dims=(8,), precision=64)
    T_xyzw = np.concatenate([SO3.to_quat(T[..., :4], convention="xyzw"), T[..., 4:7]], axis=-1)
    assert np.allclose(SE3.adjoint(T_xyzw, convention="xyzw"), SE3.adjoint(T), atol=1e-12)


@pytest.mark.parametrize("batch_dims", BATCH_SHAPES)
@pytest.mark.parametrize("precision", [16, 32, 64])
@pytest.mark.parametrize(
    "fn",
    [SE3.left_jacobian, SE3.right_jacobian, SE3.left_jacobian_inv, SE3.right_jacobian_inv],
    ids=["J_l", "J_r", "J_l_inv", "J_r_inv"],
)
def test_se3_jacobian_shapes_dtypes_and_zero(batch_dims, precision, fn):
    dtype = np.dtype(f"float{precision}")
    zero = np.zeros(batch_dims + (6,), dtype=dtype)
    J = fn(zero)

    assert J.shape == batch_dims + (6, 6)
    assert J.dtype == dtype
    expected = np.broadcast_to(np.eye(6, dtype=dtype), batch_dims + (6, 6))
    assert np.allclose(J, expected, atol=ATOL[precision])


@pytest.mark.parametrize("precision", [16, 32, 64])
def test_se3_jacobian_identities(precision):
    xi = _tangents_for_angles(TEST_ANGLES, precision=precision)
    eye = np.broadcast_to(np.eye(6, dtype=xi.dtype), xi.shape[:-1] + (6, 6))
    atol = {16: 3e-2, 32: 1e-5, 64: 1e-12}[precision]

    Jl = SE3.left_jacobian(xi)
    Jr = SE3.right_jacobian(xi)
    Jl_inv = SE3.left_jacobian_inv(xi)
    Jr_inv = SE3.right_jacobian_inv(xi)
    Ad = SE3.adjoint(SE3.exp(xi))

    assert np.allclose(Jl @ Jl_inv, eye, atol=atol)
    assert np.allclose(Jl_inv @ Jl, eye, atol=atol)
    assert np.allclose(Jr @ Jr_inv, eye, atol=atol)
    assert np.allclose(Jr_inv @ Jr, eye, atol=atol)

    assert np.allclose(Jr, SE3.left_jacobian(-xi), atol=atol)
    assert np.allclose(Jr_inv, SE3.left_jacobian_inv(-xi), atol=atol)
    assert np.allclose(Ad @ Jr, Jl, atol=atol)

    # Block structure matches [omega, rho] ordering: [[J_so3, 0], [Q, J_so3]] and Q_inv == -J_so3^-1 @ Q @ J_so3^-1
    J_so3 = SO3.left_jacobian(xi[..., :3])
    J_so3_inv = SO3.left_jacobian_inv(xi[..., :3])
    assert np.allclose(Jl[..., :3, :3], J_so3, atol=atol)
    assert np.allclose(Jl[..., 3:, 3:], J_so3, atol=atol)
    assert np.allclose(Jl[..., :3, 3:], 0.0, atol=atol)
    assert np.allclose(Jl_inv[..., 3:, :3], -(J_so3_inv @ Jl[..., 3:, :3] @ J_so3_inv), atol=atol)


def test_se3_jacobian_unbatched_preserves_float32():
    """Unbatched inputs must not promote float32/float16 to float64 via NumPy 1.x scalar arithmetic."""
    for dtype in (np.float16, np.float32):
        xi = np.array([0.3, -0.5, 0.7, 1.0, -2.0, 0.5], dtype=dtype)
        for fn in (SE3.left_jacobian, SE3.right_jacobian, SE3.left_jacobian_inv, SE3.right_jacobian_inv):
            out = fn(xi)
            assert out.shape == (6, 6)
            assert out.dtype == dtype


def test_se3_left_jacobian_beyond_pi():
    """SE(3) J_l and J_r are entire functions and remain finite and satisfy Ad(exp(xi)) @ J_r == J_l past π."""
    xi = _tangents_for_angles([np.pi + 0.5, 2 * np.pi, 3 * np.pi], precision=64)
    Jl = SE3.left_jacobian(xi)
    Jr = SE3.right_jacobian(xi)
    Ad = SE3.adjoint(SE3.exp(xi))

    assert np.all(np.isfinite(Jl))
    assert np.all(np.isfinite(Jr))
    assert np.allclose(Ad @ Jr, Jl, atol=1e-11)


def test_se3_jacobian_finite_differences():
    """Verify exp(xi + dxi) @ exp(xi)^-1 ≈ exp(J_l(xi) dxi) and exp(xi)^-1 @ exp(xi + dxi) ≈ exp(J_r(xi) dxi)."""
    angles = [0.0, 1e-9, 1e-5, 1e-2, 0.175, 0.18, 0.185, 0.5, 0.99, 1.0, 1.01, 2.0, np.pi - 1e-3]
    xi = _tangents_for_angles(angles, precision=64)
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

        left_plus = SE3.log(SE3.multiply(T_plus, T_inv))
        left_minus = SE3.log(SE3.multiply(T_minus, T_inv))
        Jl_fd[..., :, k] = (left_plus - left_minus) / (2 * eps)

        right_plus = SE3.log(SE3.multiply(T_inv, T_plus))
        right_minus = SE3.log(SE3.multiply(T_inv, T_minus))
        Jr_fd[..., :, k] = (right_plus - right_minus) / (2 * eps)

    assert np.allclose(Jl, Jl_fd, atol=1e-6)
    assert np.allclose(Jr, Jr_fd, atol=1e-6)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("precision", [32, 64])
@pytest.mark.parametrize("batch_dims", BATCH_SHAPES)
def test_se3_jacobians_and_adjoint_across_backends(backend, precision, batch_dims):
    with jax_x64(backend == "jax" and precision == 64):
        xp = get_namespace_by_name(backend)
        dtype = getattr(xp, f"float{precision}")
        xi_np = _bounded_se3_tangents(batch_dims, precision=precision, seed=5)
        xi = xp.asarray(xi_np, dtype=dtype)
        for fn in (SE3.left_jacobian, SE3.right_jacobian, SE3.left_jacobian_inv, SE3.right_jacobian_inv):
            out = fn(xi)
            assert out.shape == batch_dims + (6, 6)
            assert np.asarray(out).dtype == np.dtype(f"float{precision}")
            assert np.allclose(np.asarray(out), fn(xi_np), atol=1e-5 if precision == 32 else 1e-12)

        T_np = random_se3(batch_dims=batch_dims, precision=precision)
        T = xp.asarray(T_np, dtype=dtype)
        ad = SE3.adjoint(T)
        assert ad.shape == batch_dims + (6, 6)
        assert np.asarray(ad).dtype == np.dtype(f"float{precision}")
        assert np.allclose(np.asarray(ad), SE3.adjoint(T_np), atol=1e-5 if precision == 32 else 1e-12)


@pytest.mark.parametrize(
    "fn",
    [SE3.left_jacobian, SE3.right_jacobian, SE3.left_jacobian_inv, SE3.right_jacobian_inv],
    ids=["J_l", "J_r", "J_l_inv", "J_r_inv"],
)
def test_se3_jacobian_torch_gradients_at_zero_and_nonzero(fn):
    torch = pytest.importorskip("torch")
    xi_np = _tangents_for_angles(TEST_ANGLES, precision=64)
    weights = np.random.default_rng(2).normal(size=(len(TEST_ANGLES), 6, 6))

    grads = []
    for dtype in (torch.float32, torch.float64):
        xi = torch.tensor(xi_np, dtype=dtype, requires_grad=True)
        (fn(xi) * torch.tensor(weights, dtype=dtype)).sum().backward()
        assert xi.grad is not None
        assert torch.isfinite(xi.grad).all()
        grads.append(xi.grad.double().numpy())
    assert np.allclose(*grads, atol=1e-4)

    xi_zero = torch.zeros(6, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(fn, (xi_zero,), eps=1e-6, atol=1e-6)
    xi_batch = torch.tensor(xi_np, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(fn, (xi_batch,), eps=1e-6, atol=1e-5)


@pytest.mark.parametrize(
    "fn",
    [SE3.left_jacobian, SE3.right_jacobian, SE3.left_jacobian_inv, SE3.right_jacobian_inv],
    ids=["J_l", "J_r", "J_l_inv", "J_r_inv"],
)
def test_se3_jacobian_jax_gradients_at_zero_and_nonzero(fn):
    jax = pytest.importorskip("jax")
    torch = pytest.importorskip("torch")
    xi_np = _tangents_for_angles(TEST_ANGLES, precision=64)
    weights = np.random.default_rng(3).normal(size=(len(TEST_ANGLES), 6, 6))

    xi_t = torch.tensor(xi_np, dtype=torch.float64, requires_grad=True)
    (fn(xi_t) * torch.tensor(weights, dtype=torch.float64)).sum().backward()
    torch_grad = xi_t.grad.numpy()

    with jax_x64():
        jnp = jax.numpy
        w_j = jnp.asarray(weights)
        jax_grad = np.asarray(jax.grad(lambda x: jnp.sum(fn(x) * w_j))(jnp.asarray(xi_np)))

    assert np.isfinite(jax_grad).all()
    assert np.allclose(jax_grad, torch_grad, atol=1e-11)
