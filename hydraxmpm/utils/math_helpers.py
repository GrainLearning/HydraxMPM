# Copyright (c) 2024, Retiefasuarus
# SPDX-License-Identifier: BSD-3-Clause
#
# Part of HydraxMPM: https://github.com/GrainLearning/HydraxMPM

# -*- coding: utf-8 -*-

import jax
import jax.numpy as jnp

from jaxtyping import Float, Array
from typing import Any, Tuple


def get_spin_tensor(L):
    """Get the Spin Tensor W"""
    return 0.5 * (L - L.T)


def get_sym_tensor(L):
    """Get the Rate of Deformation D"""
    return 0.5 * (L + L.T)


def get_jaumann_increment(tensor, W, dt):
    """
    Rotates a tensor by the spin W over timestep dt.
    """
    return tensor + (W @ tensor - tensor @ W) * dt


def inv_3x3_robust(m, gradient_clip_val=1e6):
    """Inverts a 3x3 matrix using universal robust scalar inverse."""
    a, b, c = m[0, 0], m[0, 1], m[0, 2]
    d, e, f = m[1, 0], m[1, 1], m[1, 2]
    g, h, i = m[2, 0], m[2, 1], m[2, 2]

    A = e * i - f * h
    B = -(d * i - f * g)
    C = d * h - e * g
    D = -(b * i - c * h)
    E = a * i - c * g
    F = -(a * h - b * g)
    G = b * f - c * e
    H = -(a * f - c * d)
    I_ = a * e - b * d

    det = a * A + b * B + c * C
    inv_det = safe_inv_scalar_clamped(det, gradient_clip_val)

    inv = jnp.array([[A, D, G], [B, E, H], [C, F, I_]]) * inv_det
    return inv


def get_double_contraction(A, B):
    """ "
    Computes tensor double contraction A:B = trace(A@ B.T)

    Rank-agnostic: works for single tensors or stacks (3,3), (N,3,3), (B,T,3,3) etc
    """
    return jnp.einsum("...ij,...ij->...", A, B)


def get_pressure(stress):
    """Get compression positive pressure from the cauchy stress tensor.

    Rank-agnostic: works for single tensors or stacks (3,3), (N,3,3), (B,T,3,3) etc.


    $$
    p = \\mathrm{trace} ( \\boldsymbol \\sigma ) / \\mathrm{dim}
    $$

    """
    # axis1=-2, axis2=-1 takes last two dimensions as stress tensor 3x3
    return (1 / 3) * jnp.trace(stress, axis1=-2, axis2=-1)


def get_dev_stress(stress, pressure=None):
    """Get deviatoric part of the cauchy stress tensor.
    (compression positive)
    $$
    \\boldsymbol s = \\boldsymbol \\sigma - p \\mathbf{I}
    $$

    Rank-agnostic: works for single tensors or stacks (3,3), (N,3,3), (B,T,3,3) etc.

    Args:
        stress: cauchy stress tensor
        pressure: pressure. Defaults to None.
        dim: dimension. Defaults to 3.

    Returns:
        deviatoric stress tensor
    """
    if pressure is None:
        pressure = get_pressure(stress)

    # Expand pressure to broadcast against stress (...,1,1) dimension
    # to match (...,3,3)
    p_expanded = pressure[..., None, None]

    return stress - jnp.eye(3) * p_expanded


def get_J2(stress=None, dev_stress=None, pressure=None):
    """
    Get the second invariant of the deviatoric stress tensor.

    J2 = 0.5 * s_ij * s_ji
    """
    if dev_stress is None:
        if stress is None:
            raise ValueError("Must provide either 'stress' or 'dev_stress'")
        dev_stress = get_dev_stress(stress, pressure)
    #  trace(s @ s.T) that preserves the leading dimension
    return 0.5 * get_double_contraction(dev_stress, dev_stress)


def get_q_vm(stress=None, dev_stress=None, pressure=None):
    """Get the scalar trx shear stress from the Cauchy stress tensor.

    $$
    q = \\sqrt{3/2 J_2}
    $$
    where  $J_2 = \\frac{1}{2} \\mathrm{trace} ( \\boldsymbol s     \\boldsymbol s^T)$
    is the second invariant of the deviatoric stress tensor.

    Args:
        stress: cauchy stress tensor. Defaults to None.
        dev_stress: deviatoric stress tensor. Defaults to None.
        pressure: input pressure. Defaults to None.
        dim: dimension. Defaults to 3.

    Returns:
        scalar von-Mises shear stress
    """

    J2 = get_J2(stress, dev_stress, pressure)
    return jnp.sqrt(3 * J2)


def get_scalar_shear_stress(stress, dev_stress, pressure):
    """
    Get shear stress tau = sqrt(J2).
    """
    J2 = get_J2(stress=stress, dev_stress=dev_stress, pressure=pressure)
    return jnp.sqrt(J2)


def get_volumetric_strain(strain):
    "Get compressive positive volumetric strain."
    return jnp.trace(strain, axis1=-2, axis2=-1)


def get_hencky_strain(F):
    """Get Hencky strain from the deformation gradient.

    Do Singular Value Decomposition (SVD) of the deformation gradient $F$ to get the
    singular values, left stretch tensor $U$ and right stretch tensor $V^T$. After, take
    the matrix logarithm of the singular values to get the Hencky strain.

    issues with forward mode AD.
    https://github.com/jax-ml/jax/issues/2011

    Args:
        F (chex.Array): deformation gradient

    Returns:
        Tuple[chex.Array, chex.Array, chex.Array]: strain tensor, left stretch tensor,
        right stretch tensor
    """
    u, s, vh = jnp.linalg.svd(F, full_matrices=False)

    # avoid log(0) numerical issues
    s = jnp.clip(s, 1e-12, None)

    # principal Strains
    # note, here we have compression positive!
    log_s = -jnp.log(s)

    # rotate back to global frame
    # Spatial Hencky Strain: eps = U @ diag(ln(s)) @ U.T
    # rank agnostic  jnp.diag(log_s), then u @ eps_principal @ u.T
    eps_spatial = jnp.einsum("...ik,...k,...jk->...ij", u, log_s, u)

    return eps_spatial


def get_strain_rate_tensor(L):
    """Get strain rate tensor from velocity gradient."""
    L_T = jnp.swapaxes(L, -1, -2)
    # rank_agnostic symmpetric part
    return 0.5 * (L + L_T)


def get_shear_strain_vm(strain=None, dev_strain=None):
    """
    Get the scalar von-Mises equivalent shear strain.

    This is the work-conjugate variable to the von-Mises shear stress q.

    $$
    \\varepsilon_q = \\sqrt{\\frac{2}{3} \\mathbf{e} : \\mathbf{e}}
    $$
    where $\\mathbf{e}$ is the deviatoric strain tensor.

    Args:
        strain: Hencky (or small) strain tensor. Shape (..., 3, 3).
        dev_strain: Deviatoric strain tensor. Shape (..., 3, 3).

    Returns:
        Scalar equivalent shear strain. Shape (...,).
    """
    if dev_strain is None:
        if strain is None:
            raise ValueError("Must provide either 'strain' or 'dev_strain'")
        dev_strain = get_dev_strain(strain)

    # Double contraction e:e (rank agnostic)
    # This is equivalent to sum(e_ij * e_ij)
    e_contraction = jnp.einsum("...ij,...ij->...", dev_strain, dev_strain)

    return jnp.sqrt((2.0 / 3.0) * (e_contraction) + 1e-16)


def get_dev_strain(strain, vol_strain=None):
    """
    Get deviatoric strain tensor (Rank Agnostic).

    e = eps - (tr(eps)/3) * I
    """
    # Calculate trace over the last two dimensions (matrix dims)
    if vol_strain is None:
        vol_strain = get_volumetric_strain(strain)

    return strain - (vol_strain[..., None, None] / 3.0) * jnp.eye(3)


# --------------------------------------------------------------
# Stack Aliases (Backward Compatibility)
# --------------------------------------------------------------


def get_double_contraction_stack(A_stack, B_stack):
    return get_double_contraction(A_stack, B_stack)


def get_pressure_stack(stress_stack):
    return get_pressure(stress_stack)


def get_dev_stress_stack(stress_stack, pressure_stack=None):
    return get_dev_stress(stress_stack, pressure_stack)


def get_q_vm_stack(stress_stack, dev_stress_stack=None, pressure_stack=None):
    return get_q_vm(
        stress=stress_stack, dev_stress=dev_stress_stack, pressure=pressure_stack
    )


def get_J2_stack(stress_stack, dev_stress_stack=None, pressure_stack=None):
    return get_J2(
        stress=stress_stack, dev_stress=dev_stress_stack, pressure=pressure_stack
    )


def get_scalar_shear_stress_stack(
    stress_stack, dev_stress_stack=None, pressure_stack=None
):
    return get_scalar_shear_stress(
        stress=stress_stack, dev_stress=dev_stress_stack, pressure=pressure_stack
    )


def get_scalar_shear_stress_stack(
    stress_stack, dev_stress_stack=None, pressure_stack=None
):
    return get_scalar_shear_stress(
        stress=stress_stack, dev_stress=dev_stress_stack, pressure=pressure_stack
    )


def get_volumetric_strain_stack(strain_stack):
    return get_volumetric_strain(strain_stack)


def get_hencky_strain_stack(F_stack):
    """Vectorized version of get Hencky strain."""
    if F_stack is None:
        return None

    # Optional: Check if the array is empty to avoid JAX errors
    if hasattr(F_stack, "shape") and (0 in F_stack.shape):
        return jnp.zeros_like(F_stack)

    vmap_get_hencky = jax.vmap(get_hencky_strain)
    return vmap_get_hencky(F_stack)


def get_dev_strain_stack(strain_stack):
    """Get deviatoric strain from a stack of strain tensors."""
    # This was calling itself recursively; change to call the rank-agnostic function
    return get_dev_strain(strain_stack)


def get_strain_rate_tensor_stack(L_stack):
    """Get strain rate tensor from a stack of velocity gradients."""
    return get_strain_rate_tensor(L_stack)


def get_shear_strain_vm_stack(strain_stack, dev_strain_stack=None):
    return get_shear_strain_vm(strain_stack, dev_strain_stack)


# --------------------------------------------------------------
# TODO_CODE_CLEANUP migrate other helper functions
# --------------------------------------------------------------


def get_scalar_shear_strain(
    strain=None, dev_strain=None, volumetric_strain=None, dim=3
):
    """Get scalar shear strain gamma = sqrt(1/2 trace(e_dev @ e_dev.T))."""
    if dev_strain is None:
        dev_strain = get_dev_strain(strain, volumetric_strain, dim)

    return jnp.sqrt(0.5 * jnp.trace(dev_strain @ dev_strain.T))


def get_scalar_shear_strain_stack(
    strain_stack: jax.Array, dev_strain_stack=None, volumetric_strain_stack=None, dim=3
):
    """Get scalar shear strain from a stack of strain tensors."""
    vmap_get_scalar_shear_strain = jax.vmap(
        get_scalar_shear_strain, in_axes=(0, 0, 0, None)
    )

    return vmap_get_scalar_shear_strain(
        strain_stack, dev_strain_stack, volumetric_strain_stack, dim
    )


def get_KE(mass, velocity):
    """Get kinetic energy."""
    return 0.5 * mass * jnp.dot(velocity, velocity)


def get_KE_stack(masses, velocities):
    """Get kinetic energy from a stack of masses and velocities."""
    vmap_get_KE = jax.vmap(get_KE, in_axes=(0, 0))
    return vmap_get_KE(masses, velocities)


def get_inertial_number(pressure, dgamma_dt, grain_diameter, grain_density):
    """Get inertial number (e.g., mu(I) rheology).

    Microscopic pressure time scale over macroscopic shear rate timescale

    I=Tp/T_dot_gamma

    Args:
        pressure: hydrostatic pressure
        dgamma_dt: scalar shear strain rate
        grain_diameter: particle diameter
        grain_density: particle density [kg/m^3]
    """
    # Add small value to pressure to avoid sqrt(0) and division by zero
    p_safe = jnp.maximum(pressure, 1e-6)
    return (dgamma_dt * grain_diameter) / jnp.sqrt(p_safe / grain_density)


def get_inertial_number_stack(pressure_stack, dgamma_dt_stack, grain_diameter, grain_density):
    """Get the inertial number from a stack of pressures and shear strain rates."""
    vmap_get_inertial_number = jax.vmap(get_inertial_number, in_axes=(0, 0, None, None))
    return vmap_get_inertial_number(
        pressure_stack,
        dgamma_dt_stack,
        grain_diameter,
        grain_density,
    )


def get_plastic_strain(
    strain,
    elastic_strain,
):
    """Get the plastic strain from additive decomposition."""
    return strain - elastic_strain


def get_plastic_strain_stack(strain_stack, elastic_strain_stack):
    """Get the plastic strain from a stack of strain tensors."""
    vmap_get_plastic_strain = jax.vmap(get_plastic_strain, in_axes=(0, 0))
    return vmap_get_plastic_strain(strain_stack, elastic_strain_stack)


def get_small_strain(F):
    """Get small strain tensor from deformation gradient."""
    return 0.5 * (F.T + F) - jnp.eye(3)


def get_small_strain_stack(F_stack):
    """Get small strain tensor from a stack of deformation gradients."""
    vmap_get_small_strain = jax.vmap(get_small_strain)
    return vmap_get_small_strain(F_stack)


def phi_to_e(phi):
    """Solid volume fraction to void ratio."""
    v = 1.0 / phi
    return v - 1


def phi_to_e_stack(phi_stack):
    """Vectorized version of [phi_to_e][utils.math_helpers.phi_to_e]
    for a stack of solid volume fractions."""
    vmap_phi_to_e = jax.vmap(phi_to_e)
    return vmap_phi_to_e(phi_stack)


def e_to_phi(e):
    """
    Convert void ratio to solid volume fraction, assuming gradients are zero.
    $$
    \\phi = \\frac{1}{1+e}
    $$
    where $e$ is the void ratio and $\\phi$ is the volume fraction.

    Args:
        e: void ratio

    Returns:
        (jnp.float32): solid volume fraction
    """
    v = 1.0 + e
    return 1.0 / v


def e_to_phi_stack(e_stack):
    """Vectorized version of [e_to_phi][utils.math_helpers.e_to_phi]
    for a solid volume fraction.

    Args:
        e_stack (chex.Array): void ratio stack

    Returns:
        (jnp.float32): solid volume fraction stack
    """
    vmap_e_to_phi = jax.vmap(e_to_phi)
    return vmap_e_to_phi(e_stack)


def get_sym_tensor(A):
    """Get symmetric part of a tensor.

    $$
    B = \\frac{1}{2}(A + A^T)
    $$

    Args:
        A (chex.Array): input tensor

    Returns:
        chex.Array: Symmetric part of the tensor
    """
    return 0.5 * (A + A.T)


def get_sym_tensor_stack(A_stack):
    """Vectorized version of [get_sym_tensor][utils.math_helpers.get_sym_tensor]
    for a stack of tensors.

    Args:
        A_stack (chex.Array): stack of input tensors

    Returns:
        (chex.Array): stack of symmetric tensors.
    """
    vmap_get_sym_tensor = jax.vmap(get_sym_tensor)
    return vmap_get_sym_tensor(A_stack)


def get_skew_tensor(A):
    """Get skew-symmetric part of a tensor.

    $$
    B = \\frac{1}{2}(A - A^T)
    $$

    Args:
        A (chex.Array): input tensor

    Returns:
        (chex.Array): Skew-symmetric part of the tensor
    """
    return 0.5 * (A - A.T)


def get_skew_tensor_stack(A_stack):
    """Vectorized version of  [get_skew_tensor][utils.math_helpers.get_skew_tensor]
    for a stack of tensors.

    Args:
        A_stack (chex.Array): stack of input tensors

    Returns:
        (chex.Array): stack of symmetric tensors.
    """
    vmap_get_skew_tensor = jax.vmap(get_skew_tensor)
    return vmap_get_skew_tensor(A_stack)


def get_phi_from_L(L, phi_prev, dt):
    """Get solid volume fraction from velocity gradient using the mass balance.

    Args:
        L (chex.Array): velocity gradient
        phi_prev (jnp.float32): previous solid volume fraction
        dt (jnp.float32): time step

    Returns:
        jnp.float32: Solid volume fraction
    """
    deps = get_sym_tensor(L) * dt
    deps_v = get_volumetric_strain(deps)
    phi_next = phi_prev / (1.0 - deps_v)
    return phi_next


def get_e_from_bulk_density(absolute_density, bulk_density):
    """Get void ratio from absolute and bulk density."""
    return absolute_density / bulk_density


def get_phi_from_bulk_density(absolute_density, bulk_density):
    """Get solid volume fraction from absolute and bulk density."""
    e = get_e_from_bulk_density(absolute_density, bulk_density)
    return e_to_phi(e)


def get_phi_from_bulk_density_stack(absolute_density_stack, bulk_density_stack):
    """Get volume fraction from a stack of absolute and bulk densities.

    See [get_phi_from_bulk_density][utils.math_helpers.get_phi_from_bulk_density] for
    more details.
    """
    vmap_get_phi_from_bulk_density = jax.vmap(
        get_phi_from_bulk_density, in_axes=(None, 0)
    )
    return vmap_get_phi_from_bulk_density(absolute_density_stack, bulk_density_stack)


def precondition_from_lithostatic(
    density_ref_stack: Float[Array, "num_points"],
    depth_stack: Float[Array, "num_points"],
    gravity,
    slope_angle_deg: float = 0.0,
    k0=0.5,
):
    """
    Initializes the state of the model based on lithostatic lithostatic gravity loading and input density.
    """

    theta = jnp.radians(slope_angle_deg)

    # calculate vertical stress (lithostatic)
    # sigma_v = rho_ref * g * z
    sigma_v_stack = density_ref_stack * gravity * depth_stack * jnp.cos(theta)

    tau_stack = density_ref_stack * gravity * depth_stack * jnp.sin(theta)

    # calculate horizontal stress (K0 assumption)
    sigma_h_stack = k0 * sigma_v_stack

    # convert to invariants (p, q)
    # assuming triaxial symmetry (sigma_x = sigma_y = sigma_h)
    p_stack = (sigma_v_stack + 2.0 * sigma_h_stack) / 3.0

    q_stack = jnp.sqrt((sigma_v_stack - sigma_h_stack) ** 2 + 3.0 * tau_stack**2)

    return p_stack, q_stack


def reconstruct_stress_from_triaxial(
    p_stack,
    q_stack,
):
    """
    Reconstructs the stress tensor from triaxial stress invariants (p, q).
    """
    p_stack = p_stack
    q_stack = q_stack

    sig_v = p_stack + (2.0 / 3.0) * q_stack
    sig_h = p_stack - (1.0 / 3.0) * q_stack

    def make_tensor(sv, sh):
        return jnp.diag(jnp.array([sh, sh, sv]))  # Assuming Z is vertical

    stress_ref_stack = jax.vmap(make_tensor)(sig_v, sig_h)

    return stress_ref_stack


def safe_inv_scalar_clamped(d, gradient_clip_val=1e6):
    """
    Computes 1/d with gradient clipping.
    Works for both Forward (jacfwd) and Reverse (grad) modes automatically.
    """
    # 1. Primal Safety: Avoid division by zero
    d_safe = d + 1e-20 * jnp.where(d >= 0, 1.0, -1.0)
    inv_d = 1.0 / d_safe

    # 2. Gradient Clipping Trick so the derivative does not explode.
    true_grad = -1.0 / (d_safe * d_safe)

    grad_mag = jnp.abs(true_grad)
    scale = jnp.minimum(1.0, gradient_clip_val / (grad_mag + 1e-12))

    effective_grad = true_grad * scale

    # 3. Construct the output with modified gradients
    # Use stop_gradient to treat 'effective_grad' as a constant slope.
    # Formula: y = x * m + (y_true - x * m)
    # Value: y_true
    # Derivative: m
    slope = jax.lax.stop_gradient(effective_grad)
    res = d * slope + jax.lax.stop_gradient(inv_d - d * slope)

    return res


def inv_2x2_robust(m, gradient_clip_val=1e6):
    """
    Inverts a 2x2 matrix using the universal robust scalar inverse.
    """
    a, b = m[0, 0], m[0, 1]
    c, d = m[1, 0], m[1, 1]

    det = a * d - b * c

    # Use the safe scalar inverse for the determinant
    inv_det = safe_inv_scalar_clamped(det, gradient_clip_val)

    inv = jnp.array([[d, -b], [-c, a]]) * inv_det
    return inv


def safe_norm(x, eps=1e-12, axis=None, keepdims=False):
    """
    Computes euclidean norm safely for AutoDiff.
    Prevents NaN gradients when x is the zero vector.
    """
    return jnp.sqrt(jnp.sum(x**2, axis=axis, keepdims=keepdims) + eps)


def quaternion_rotate(q, v):
    """
    Rotate vector v by quaternion q.
    q: [w, x, y, z]
    v: [x, y, z]
    """
    q_vec = q[1:]
    uv = jnp.cross(q_vec, v)
    uuv = jnp.cross(q_vec, uv)
    return v + 2 * (q[0] * uv + uuv)


def quaternion_inv(q):
    """Inverse of unit quaternion."""
    return jnp.array([q[0], -q[1], -q[2], -q[3]])


def rotation_2d(theta, v):
    """Returns a 2D rotation matrix for angle theta."""
    c, s = jnp.cos(theta), jnp.sin(theta)
    x_new = c * v[0] - s * v[1]
    y_new = s * v[0] + c * v[1]
    return jnp.stack([x_new, y_new])


def rotation_2d_inv(theta, v):
    """Returns the inverse 2D rotation matrix for angle theta."""
    c, s = jnp.cos(theta), jnp.sin(theta)
    x_new = c * v[0] + s * v[1]
    y_new = -s * v[0] + c * v[1]
    return jnp.stack([x_new, y_new])


def integrate_quaternion(q, w, dt):
    """
    Integrates a unit quaternion with an angular velocity vector.

    """
    # create quaternion from angular velocity: [0, wx, wy, wz]
    w_quat = jnp.concatenate([jnp.array([0.0]), w])

    # Quaternion multiplication: dq/dt = 0.5 * w_quat * q

    # q_new = q + 0.5 * w_quat * q * dt
    # Explicit multiplication for w_quat * q
    # w_quat = [0, bx, by, bz], q = [aw, ax, ay, az]
    bx, by, bz = w
    aw, ax, ay, az = q

    dq = (
        0.5
        * dt
        * jnp.array(
            [
                -bx * ax - by * ay - bz * az,
                bx * aw + by * az - bz * ay,
                -bx * az + by * aw + bz * ax,
                bx * ay - by * ax + bz * aw,
            ]
        )
    )

    q_new = q + dq

    # Normalize to prevent drift
    return q_new / (jnp.linalg.norm(q_new) + 1e-12)


def rotate_2d_update(theta, omega, dt):
    return theta + omega * dt
