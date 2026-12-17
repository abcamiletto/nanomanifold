import numpy as np
import pytest
from conftest import ATOL, jax_x64, random_quaternion

from nanomanifold import SE3, SO3
from nanomanifold.common import get_namespace_by_name

TEST_ANGLES = [0.0, 1e-9, 1e-5, 1e-3, 0.1, 0.175, 0.18, 0.185, 0.19, 0.5, 1.0, 2.0, np.pi - 1e-3, np.pi]
BATCH_SHAPES = [(), (0,), (2, 3)]


def _tangents_for_angles(angles, precision=64):
    rng = np.random.default_rng(0)
    axes = rng.normal(size=(len(angles), 3))
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    return (np.asarray(angles)[:, None] * axes).astype(f"float{precision}")


def _bounded_so3_tangents(batch_dims, precision, seed=0):
    """Random so(3) tangent vectors with norms uniformly in ``[0, π]`` (away from the 2π inverse singularity)."""
    rng = np.random.default_rng(seed)
    axes = rng.normal(size=(*batch_dims, 3))
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    angles = rng.uniform(0.0, np.pi, size=(*batch_dims, 1))
    return (angles * axes).astype(f"float{precision}")


@pytest.mark.parametrize("batch_dims", BATCH_SHAPES)
@pytest.mark.parametrize("precision", [16, 32, 64])
@pytest.mark.parametrize(
    "fn",
    [SO3.left_jacobian, SO3.right_jacobian, SO3.left_jacobian_inv, SO3.right_jacobian_inv],
    ids=["J_l", "J_r", "J_l_inv", "J_r_inv"],
)
def test_so3_jacobian_shapes_dtypes_and_zero(batch_dims, precision, fn):
    dtype = np.dtype(f"float{precision}")
    zero = np.zeros(batch_dims + (3,), dtype=dtype)
    J = fn(zero)

    assert J.shape == batch_dims + (3, 3)
    assert J.dtype == dtype
    expected = np.broadcast_to(np.eye(3, dtype=dtype), batch_dims + (3, 3))
    assert np.allclose(J, expected, atol=ATOL[precision])


@pytest.mark.parametrize("precision", [16, 32, 64])
def test_so3_jacobian_identities(precision):
    phi = _tangents_for_angles(TEST_ANGLES, precision=precision)
    eye = np.broadcast_to(np.eye(3, dtype=phi.dtype), phi.shape[:-1] + (3, 3))
    atol = {16: 2e-2, 32: 1e-5, 64: 1e-12}[precision]

    Jl = SO3.left_jacobian(phi)
    Jr = SO3.right_jacobian(phi)
    Jl_inv = SO3.left_jacobian_inv(phi)
    Jr_inv = SO3.right_jacobian_inv(phi)
    R = SO3.to_rotmat(SO3.exp(phi))

    assert np.allclose(Jl @ Jl_inv, eye, atol=atol)
    assert np.allclose(Jl_inv @ Jl, eye, atol=atol)
    assert np.allclose(Jr @ Jr_inv, eye, atol=atol)
    assert np.allclose(Jr_inv @ Jr, eye, atol=atol)

    assert np.allclose(Jr, SO3.left_jacobian(-phi), atol=atol)
    assert np.allclose(Jr, np.swapaxes(Jl, -1, -2), atol=atol)
    assert np.allclose(Jr_inv, SO3.left_jacobian_inv(-phi), atol=atol)
    assert np.allclose(Jr_inv, np.swapaxes(Jl_inv, -1, -2), atol=atol)
    assert np.allclose(R @ Jr, Jl, atol=atol)


def test_so3_jacobian_unbatched_preserves_float32():
    """Unbatched inputs must not promote float32/float16 to float64 via NumPy 1.x scalar arithmetic."""
    for dtype in (np.float16, np.float32):
        phi = np.array([0.3, -0.5, 0.7], dtype=dtype)
        for fn in (SO3.left_jacobian, SO3.right_jacobian, SO3.left_jacobian_inv, SO3.right_jacobian_inv):
            out = fn(phi)
            assert out.shape == (3, 3)
            assert out.dtype == dtype


def test_so3_jacobian_finite_differences():
    """Verify exp(phi + dphi) @ exp(phi)^-1 ≈ exp(J_l(phi) dphi) and exp(phi)^-1 @ exp(phi + dphi) ≈ exp(J_r(phi) dphi)."""
    # Exclude exact π where SO3.log has a cut for the perturbed rotation, include π - 1e-3.
    angles = [0.0, 1e-9, 1e-5, 1e-2, 0.175, 0.18, 0.185, 0.5, 1.0, 2.0, np.pi - 1e-3]
    phi = _tangents_for_angles(angles, precision=64)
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

        # Central finite difference in the tangent space via log(exp(phi + d) @ exp(phi)^-1)
        left_plus = SO3.log(SO3.multiply(q_plus, q_inv))
        left_minus = SO3.log(SO3.multiply(q_minus, q_inv))
        Jl_fd[..., :, k] = (left_plus - left_minus) / (2 * eps)

        right_plus = SO3.log(SO3.multiply(q_inv, q_plus))
        right_minus = SO3.log(SO3.multiply(q_inv, q_minus))
        Jr_fd[..., :, k] = (right_plus - right_minus) / (2 * eps)

    assert np.allclose(Jl, Jl_fd, atol=1e-7)
    assert np.allclose(Jr, Jr_fd, atol=1e-7)


def test_so3_left_jacobian_consistent_with_se3_exp_log():
    rng = np.random.default_rng(1)
    phi = _tangents_for_angles(TEST_ANGLES, precision=64)
    rho = rng.normal(size=phi.shape)
    xi = np.concatenate([phi, rho], axis=-1)

    T = SE3.exp(xi)
    t_expected = (SO3.left_jacobian(phi) @ rho[..., None])[..., 0]
    assert np.allclose(T[..., 4:7], t_expected, atol=1e-12)

    rho_recovered = (SO3.left_jacobian_inv(phi) @ T[..., 4:7, None])[..., 0]
    assert np.allclose(rho_recovered, rho, atol=1e-12)


def test_so3_left_jacobian_beyond_pi():
    """J_l and J_r are entire functions and remain finite and accurate past π."""
    phi = _tangents_for_angles([np.pi + 0.5, 2 * np.pi, 3 * np.pi], precision=64)
    Jl = SO3.left_jacobian(phi)
    Jr = SO3.right_jacobian(phi)
    R = SO3.to_rotmat(SO3.exp(phi))

    assert np.all(np.isfinite(Jl))
    assert np.all(np.isfinite(Jr))
    assert np.allclose(Jr, np.swapaxes(Jl, -1, -2), atol=1e-12)
    assert np.allclose(R @ Jr, Jl, atol=1e-12)


def test_so3_adjoint_identities():
    q1 = random_quaternion(batch_dims=(5,), precision=64)
    q2 = random_quaternion(batch_dims=(5,), precision=64)
    w = np.random.default_rng(4).normal(size=(5, 3))

    Ad1 = SO3.adjoint(q1)
    Ad2 = SO3.adjoint(q2)
    assert np.allclose(Ad1, SO3.to_rotmat(q1), atol=1e-12)
    assert np.allclose(SO3.adjoint(SO3.multiply(q1, q2)), Ad1 @ Ad2, atol=1e-12)
    assert np.allclose(SO3.adjoint(SO3.inverse(q1)), np.swapaxes(Ad1, -1, -2), atol=1e-12)
    assert np.allclose(SO3.hat((Ad1 @ w[..., None])[..., 0]), Ad1 @ SO3.hat(w) @ np.swapaxes(Ad1, -1, -2), atol=1e-12)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("precision", [32, 64])
@pytest.mark.parametrize("batch_dims", BATCH_SHAPES)
def test_so3_jacobians_across_backends_and_batches(backend, precision, batch_dims):
    with jax_x64(backend == "jax" and precision == 64):
        xp = get_namespace_by_name(backend)
        dtype = getattr(xp, f"float{precision}")
        phi_np = _bounded_so3_tangents(batch_dims, precision=precision, seed=5)
        phi = xp.asarray(phi_np, dtype=dtype)
        for fn in (SO3.left_jacobian, SO3.right_jacobian, SO3.left_jacobian_inv, SO3.right_jacobian_inv):
            out = fn(phi)
            assert out.shape == batch_dims + (3, 3)
            assert np.asarray(out).dtype == np.dtype(f"float{precision}")
            assert np.allclose(np.asarray(out), fn(phi_np), atol=1e-5 if precision == 32 else 1e-12)


@pytest.mark.parametrize(
    "fn",
    [SO3.left_jacobian, SO3.right_jacobian, SO3.left_jacobian_inv, SO3.right_jacobian_inv],
    ids=["J_l", "J_r", "J_l_inv", "J_r_inv"],
)
def test_so3_jacobian_torch_gradients_at_zero_and_nonzero(fn):
    torch = pytest.importorskip("torch")
    phi_np = _tangents_for_angles(TEST_ANGLES, precision=64)
    weights = np.random.default_rng(2).normal(size=(len(TEST_ANGLES), 3, 3))

    # Finite & matching float32 vs float64 across all angles including 0 and π
    grads = []
    for dtype in (torch.float32, torch.float64):
        phi = torch.tensor(phi_np, dtype=dtype, requires_grad=True)
        (fn(phi) * torch.tensor(weights, dtype=dtype)).sum().backward()
        assert phi.grad is not None
        assert torch.isfinite(phi.grad).all()
        grads.append(phi.grad.double().numpy())
    assert np.allclose(*grads, atol=1e-5)

    # Exact gradcheck at zero and nonzero points
    phi_zero = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(fn, (phi_zero,), eps=1e-6, atol=1e-6)
    phi_batch = torch.tensor(phi_np, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(fn, (phi_batch,), eps=1e-6, atol=1e-5)


@pytest.mark.parametrize(
    "fn",
    [SO3.left_jacobian, SO3.right_jacobian, SO3.left_jacobian_inv, SO3.right_jacobian_inv],
    ids=["J_l", "J_r", "J_l_inv", "J_r_inv"],
)
def test_so3_jacobian_jax_gradients_at_zero_and_nonzero(fn):
    jax = pytest.importorskip("jax")
    torch = pytest.importorskip("torch")
    phi_np = _tangents_for_angles(TEST_ANGLES, precision=64)
    weights = np.random.default_rng(3).normal(size=(len(TEST_ANGLES), 3, 3))

    phi_t = torch.tensor(phi_np, dtype=torch.float64, requires_grad=True)
    (fn(phi_t) * torch.tensor(weights, dtype=torch.float64)).sum().backward()
    torch_grad = phi_t.grad.numpy()

    with jax_x64():
        jnp = jax.numpy
        w_j = jnp.asarray(weights)
        jax_grad = np.asarray(jax.grad(lambda x: jnp.sum(fn(x) * w_j))(jnp.asarray(phi_np)))

    assert np.isfinite(jax_grad).all()
    assert np.allclose(jax_grad, torch_grad, atol=1e-12)
