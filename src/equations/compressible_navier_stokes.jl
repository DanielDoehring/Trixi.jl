
# Compressible Navier-Stokes equations
abstract type AbstractCompressibleNavierStokesDiffusion{NDIMS, NVARS, GradientVariables} <:
              AbstractEquationsParabolic{NDIMS, NVARS, GradientVariables} end

# This enables "forwarded" accesses to e.g.`equations_parabolic.gamma` of the "underlying" `equations_hyperbolic`
# while keeping direct access to parabolic-specific fields like `mu` or `kappa`.
@inline function Base.getproperty(equations_parabolic::AbstractCompressibleNavierStokesDiffusion,
                                  field::Symbol)
    if field === :gamma || field === :inv_gamma_minus_one
        return getproperty(getfield(equations_parabolic, :equations_hyperbolic), field)
    else
        return getfield(equations_parabolic, field)
    end
end

# Provide property names for e.g. tab-completion by combining
# the names from the underlying hyperbolic equations with the fields of this parabolic part.
@inline function Base.propertynames(equations_parabolic::AbstractCompressibleNavierStokesDiffusion,
                                    private::Bool = false)
    names_hyp = (:gamma, :inv_gamma_minus_one)
    names_para = fieldnames(typeof(equations_parabolic))
    names_hyp_para = (names_hyp..., names_para...)

    return names_hyp_para
end

# TODO: can we generalize this to V(R)-MHD?
"""
    struct BoundaryConditionNavierStokesWall

Creates a wall-type boundary conditions for the compressible Navier-Stokes equations, see
[`CompressibleNavierStokesDiffusion1D`](@ref), [`CompressibleNavierStokesDiffusion2D`](@ref), and
[`CompressibleNavierStokesDiffusion3D`](@ref).
The fields `boundary_condition_velocity` and `boundary_condition_heat_flux` are intended
to be boundary condition types such as the [`NoSlip`](@ref) velocity boundary condition and the
[`Adiabatic`](@ref) or [`Isothermal`](@ref) heat boundary condition.
"""
struct BoundaryConditionNavierStokesWall{V, H}
    boundary_condition_velocity::V
    boundary_condition_heat_flux::H
end

"""
    struct NoSlip

Use to create a no-slip boundary condition with [`BoundaryConditionNavierStokesWall`](@ref).
The field `boundary_value_function` should be a function with signature
`boundary_value_function(x, t, equations)` and return a `SVector{NDIMS}`
whose entries are the velocity vector at a point `x` and time `t`.
"""
struct NoSlip{F}
    boundary_value_function::F # value of the velocity vector on the boundary
end

"""
    struct Slip

Velocity boundary condition for a free-slip wall or a symmetry plane, to be used with
[`BoundaryConditionNavierStokesWall`](@ref) and the [`Adiabatic`](@ref) heat boundary
condition. In contrast to the [`NoSlip`](@ref) boundary condition, `Slip` does not require
a function to be supplied.

The fluid may slip along the wall, but must not flow through it. Thus, the wall exerts
no shear stress on the fluid:
- In the computation of the gradients, the velocity at the wall is the interior velocity
  without its normal component, i.e.,
  the tangential velocity is preserved and the normal velocity is set to zero.
- In the divergence of the parabolic fluxes, the tangential viscous stresses at the wall vanish,
  while the normal viscous stress is taken from the interior.
  Thus, the normal energy flux is the normal heat flux prescribed by [`Adiabatic`](@ref).

For the hyperbolic part, use the corresponding inviscid boundary condition
[`boundary_condition_slip_wall`](@ref), which permits only tangential velocities.
Together with an [`Adiabatic`](@ref) wall with zero heat flux, the boundary acts as a
symmetry plane of the flow. It can also be used as a reflective wall, i.e., a wall at which
the boundary layer is neglected.

Note that in 1D this degenerates to the [`NoSlip`](@ref) boundary condition with zero
velocity, which must be used instead.

!!! note
    Currently, this (velocity) boundary condition is only implemented for
    the [`P4estMesh`](@ref) and the [`DGMultiMesh`](@ref).
"""
struct Slip end

"""
    struct Isothermal

Used to create a no-slip boundary condition with [`BoundaryConditionNavierStokesWall`](@ref).
The field `boundary_value_function` should be a function with signature
`boundary_value_function(x, t, equations)` and return a scalar value for the
temperature at point `x` and time `t`.
The temperature must be consistent with the definition ``T = p / (R \\rho)``
using the specific gas constant ``R`` of the `equations`, e.g., by computing it
via [`temperature`](@ref).
"""
struct Isothermal{F}
    boundary_value_function::F # value of the temperature on the boundary
end

"""
    struct Adiabatic

Used to create a no-slip boundary condition with [`BoundaryConditionNavierStokesWall`](@ref).
The field `boundary_value_normal_flux_function` should be a function with signature
`boundary_value_normal_flux_function(x, t, equations)` and return a scalar value for the
normal heat flux at point `x` and time `t`.
"""
struct Adiabatic{F}
    boundary_value_normal_flux_function::F # normal heat flux kappa * dT/dn
end

"""
`GradientVariablesPrimitive` is a gradient variable type parameter for the [`CompressibleNavierStokesDiffusion1D`](@ref),
[`CompressibleNavierStokesDiffusion2D`](@ref), and [`CompressibleNavierStokesDiffusion3D`](@ref).
The other available gradient variable type parameter is [`GradientVariablesEntropy`](@ref).
By default, the gradient variables are set to be `GradientVariablesPrimitive`.
"""
struct GradientVariablesPrimitive end

"""
`GradientVariablesEntropy` is a gradient variable type parameter for the [`CompressibleNavierStokesDiffusion1D`](@ref),
[`CompressibleNavierStokesDiffusion2D`](@ref), and [`CompressibleNavierStokesDiffusion3D`](@ref).
The other available gradient variable type parameter is [`GradientVariablesPrimitive`](@ref).

Specifying `GradientVariablesEntropy` uses the entropy variable formulation from
- Hughes, Mallet, Franca (1986)
  A new finite element formulation for computational fluid dynamics: I. Symmetric forms of the
  compressible Euler and Navier-Stokes equations and the second law of thermodynamics.
  [https://doi.org/10.1016/0045-7825(86)90127-1](https://doi.org/10.1016/0045-7825(86)90127-1)

Under `GradientVariablesEntropy`, the Navier-Stokes discretization is provably entropy stable.
"""
struct GradientVariablesEntropy end

"""
    dynamic_viscosity(u, equations)

Wrapper for the dynamic viscosity that calls
`dynamic_viscosity(u, equations.mu, equations)`, which dispatches on the type of
`equations.mu`.
For constant `equations.mu`, i.e., `equations.mu` is of `Real`-type it is returned directly.
In all other cases, `equations.mu` is assumed to be a function with arguments
`u` and `equations` and is called with these arguments.
Note that `u` is assumed to be the "transformed" variables according to [`gradient_variable_transformation`](@ref).
"""
dynamic_viscosity(u, equations) = dynamic_viscosity(u, equations.mu, equations)
dynamic_viscosity(u, mu::Real, equations) = mu
dynamic_viscosity(u, mu::T, equations) where {T} = mu(u, equations)

# Some parts of the code such as the time step computation (`max_diffusivity`)
# only have access to the conservative variables. Since a state-dependent
# viscosity `mu(u, equations)` expects the transformed variables, we need to
# apply the `gradient_variable_transformation` first. This is skipped for a
# constant viscosity to avoid the cost of the transformation.
@inline function dynamic_viscosity_conservative(u, equations)
    return dynamic_viscosity_conservative(u, equations.mu, equations)
end
@inline dynamic_viscosity_conservative(u, mu::Real, equations) = mu
@inline function dynamic_viscosity_conservative(u, mu, equations)
    u_transformed = gradient_variable_transformation(equations)(u, equations)
    return dynamic_viscosity(u_transformed, mu, equations)
end

"""
    prandtl_number(u, equations)

Wrapper for the Prandtl number that calls `prandtl_number(u, equations.Pr, equations)`,
which dispatches on the type of `equations.Pr`.
For constant `equations.Pr`, i.e., `equations.Pr` is of `Real`-type it is returned directly.
In all other cases, `equations.Pr` is assumed to be a function with arguments
`u` and `equations` and is called with these arguments.
Note that `u` is assumed to be the "transformed" variables according to [`gradient_variable_transformation`](@ref).
"""
@inline prandtl_number(u, equations) = prandtl_number(u, equations.Pr, equations)
@inline prandtl_number(u, Pr::Real, equations) = Pr
@inline prandtl_number(u, Pr, equations) = Pr(u, equations)

# Ratio of the thermal conductivity and the dynamic viscosity,
# kappa / mu = c_p / Pr = gamma * R / ((gamma - 1) * Pr),
# for the transformed variables `u`. For a constant Prandtl number,
# this ratio is precomputed in the constructor.
@inline function thermal_conductivity_over_viscosity(u, equations)
    return thermal_conductivity_over_viscosity(u, equations.Pr, equations)
end
@inline function thermal_conductivity_over_viscosity(u, Pr::Real, equations)
    return equations.kappa_over_mu
end
@inline function thermal_conductivity_over_viscosity(u, Pr, equations)
    @unpack gamma, inv_gamma_minus_one, R = equations
    return gamma * inv_gamma_minus_one * R / prandtl_number(u, Pr, equations)
end

# Largest absolute eigenvalue `mu / rho * max(4/3, gamma / Pr)` of the diffusivity
# matrix for the conservative variables `u`, see the docstrings of the
# dimension-specific methods of `max_diffusivity`.
# For a constant Prandtl number, `max(4/3, gamma / Pr)` is precomputed in the
# constructor as `max_visc_cond`.
@inline function max_diffusivity_navier_stokes(u, Pr::Real, equations)
    return dynamic_viscosity_conservative(u, equations) / u[1] * equations.max_visc_cond
end
@inline function max_diffusivity_navier_stokes(u, Pr, equations)
    # Both the viscosity and the Prandtl number expect the transformed variables
    u_transformed = gradient_variable_transformation(equations)(u, equations)
    mu = dynamic_viscosity(u_transformed, equations)
    gamma_over_Pr = equations.gamma / prandtl_number(u_transformed, Pr, equations)
    return mu / u[1] * max(convert(typeof(gamma_over_Pr), 4) / 3, gamma_over_Pr)
end

# Specific heat capacity at constant pressure ``c_p(T)`` and specific gas constant ``R``
# of the gas described by the compressible Navier-Stokes equations.
# For an ideal gas, `c_p = gamma * R / (gamma - 1)` is constant. These are specialized
# for non-ideal equations of state in `nonideal_compressible_navier_stokes.jl`.
@inline function heat_capacity_constant_pressure(T,
                                                 equations::AbstractCompressibleNavierStokesDiffusion)
    @unpack gamma, inv_gamma_minus_one, R = equations
    return gamma * inv_gamma_minus_one * R
end
@inline gas_constant_specific(equations::AbstractCompressibleNavierStokesDiffusion) = equations.R

@doc raw"""
    PrandtlNumberEucken(; factor_internal = 1.32)

Temperature-dependent Prandtl number of a dilute polyatomic gas based on the
Eucken relation of kinetic theory for the thermal conductivity. It can be passed as the
keyword argument `Prandtl` to the compressible Navier-Stokes equations, e.g.,
[`CompressibleNavierStokesDiffusion2D`](@ref).

The thermal conductivity is split into the contributions of the translational and the
internal (rotational and vibrational) degrees of freedom of the molecules,
```math
\kappa = \mu \left( \frac{5}{2} c_{v,\text{tr}} + f_\text{int} c_{v,\text{int}} \right)
       = \mu \left( \frac{15}{4} R + f_\text{int} \left( c_p - \frac{5}{2} R \right) \right),
```
with the specific heat capacities ``c_{v,\text{tr}} = 3/2 R`` and
``c_{v,\text{int}} = c_p - 5/2 R`` and the specific gas constant ``R``.
Thus, the Prandtl number is
```math
\mathrm{Pr} = \frac{c_p \mu}{\kappa}
            = \frac{c_p}{15/4 R + f_\text{int} \left( c_p - 5/2 R \right)}.
```
The factor `factor_internal` ``f_\text{int}`` determines the variant of the model:
- ``f_\text{int} = 1`` yields the original Eucken relation
  ``\kappa = \mu \left( c_p + 5/4 R \right)``, which is also known as the kinetic
  theory model for the thermal conductivity in some CFD codes.
- ``f_\text{int} = 1.32 \approx \rho D / \mu`` (default) yields the modified Eucken relation
  of Hirschfelder, which accounts for the transport of internal energy by self-diffusion.

For a gas with constant heat capacity ``c_p`` (e.g., [`CompressibleEulerEquations2D`](@ref)),
the Prandtl number is constant, e.g., ``\mathrm{Pr} = 4 \gamma / (9 \gamma - 5)`` for
``f_\text{int} = 1``. It becomes temperature-dependent for a thermally perfect gas with
``c_p = c_p(T)`` such as [`ThermallyPerfectGas9PolyFit`](@ref) used with the
[`NonIdealCompressibleEulerEquations2D`](@ref).

References:
- A. Eucken (1913)
  Über das Wärmeleitvermögen, die spezifische Wärme und die innere Reibung der Gase.
  Physikalische Zeitschrift 14, 324-332
- J. O. Hirschfelder, C. F. Curtiss, R. B. Bird (1954)
  Molecular Theory of Gases and Liquids.
  John Wiley & Sons, New York
- J. O. Hirschfelder (1957)
  Heat Conductivity in Polyatomic or Electronically Excited Gases. II
  [DOI: 10.1063/1.1743285](https://doi.org/10.1063/1.1743285)
- B. E. Poling, J. M. Prausnitz, J. P. O'Connell (2001)
  The Properties of Gases and Liquids, 5th edition, Section 10-3.
  McGraw-Hill
"""
struct PrandtlNumberEucken{RealT <: Real}
    factor_internal::RealT
end

PrandtlNumberEucken(; factor_internal = 1.32) = PrandtlNumberEucken(factor_internal)

@inline function (model::PrandtlNumberEucken)(u, equations)
    T = last(convert_transformed_to_velocity_temperature(u, equations))
    c_p = heat_capacity_constant_pressure(T, equations)
    R = gas_constant_specific(equations)
    factor_internal = convert(typeof(c_p), model.factor_internal)

    # kappa / mu = 15/4 R + f_int * (c_p - 5/2 R)
    kappa_over_mu = 15 * R / 4 + factor_internal * (c_p - 5 * R / 2)
    return c_p / kappa_over_mu
end

"""
    have_constant_diffusivity(::AbstractCompressibleNavierStokesDiffusion)

# Returns
- `False()`

Used in parabolic CFL condition computation (see [`StepsizeCallback`](@ref)) to indicate that the
diffusivity is not constant in space and that [`max_diffusivity`](@ref) needs to be computed
at every node in every element.

Also employed in [`linear_structure`](@ref) and [`linear_structure_parabolic`](@ref) to check
if the diffusion term is linear in the variables/constant.
"""
@inline have_constant_diffusivity(::AbstractCompressibleNavierStokesDiffusion) = False()

include("compressible_navier_stokes_1d.jl")
include("compressible_navier_stokes_2d.jl")
include("compressible_navier_stokes_3d.jl")
include("nonideal_compressible_navier_stokes.jl")
