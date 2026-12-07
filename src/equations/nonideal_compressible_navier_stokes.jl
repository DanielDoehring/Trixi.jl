# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# Compressible Navier-Stokes equations for the `NonIdealCompressibleEulerEquations`.
#
# The parabolic terms reuse the `CompressibleNavierStokesDiffusion1D` and
# `CompressibleNavierStokesDiffusion2D` with the following modifications:
# - The temperature is computed from the equation of state instead of `T = p / (R rho)`.
# - The thermal conductivity is `kappa = c_p(T) * mu / Pr` with the specific heat
#   capacity at constant pressure `c_p(T)` of the equation of state.
# - The gas constant `R` of the parabolic equations is set to one. The entropy variables
#   of the `NonIdealCompressibleEulerEquations` are `w = (g - |v|^2 / 2, v, -1) / T`
#   with the specific Gibbs free energy `g`. Thus, the conversions between the
#   entropy variables and the velocity and temperature as well as the wall boundary
#   conditions of the ideal gas case (e.g., `w_last = -1 / (R * T)`) hold with `R = 1`.
#
# Since only the temperature (and not the specific volume) can be recovered efficiently
# from the entropy variables, the heat capacity `c_p` must depend only on the temperature.
# This holds for gases obeying the ideal gas law `p = rho R T`, i.e., for the
# `IdealGas` and thermally perfect gases such as `ThermallyPerfectGas9PolyFit`.

const CompressibleNavierStokesDiffusionNonIdeal1D = CompressibleNavierStokesDiffusion1D{<:Any,
                                                                                        <:Real,
                                                                                        <:Any,
                                                                                        <:NonIdealCompressibleEulerEquations1D}
const CompressibleNavierStokesDiffusionNonIdeal2D = CompressibleNavierStokesDiffusion2D{<:Any,
                                                                                        <:Real,
                                                                                        <:Any,
                                                                                        <:NonIdealCompressibleEulerEquations2D}
const CompressibleNavierStokesDiffusionNonIdeal = Union{CompressibleNavierStokesDiffusionNonIdeal1D,
                                                        CompressibleNavierStokesDiffusionNonIdeal2D}

# Specific gas constant of the equations of state supported by the Navier-Stokes equations
@inline gas_constant_specific(eos::IdealGas) = eos.R
@inline gas_constant_specific(eos::AbstractThermallyPerfectGas) = eos.R_specific

function check_equation_of_state_navier_stokes(eos)
    if !(eos isa Union{IdealGas, AbstractThermallyPerfectGas})
        throw(ArgumentError("The compressible Navier-Stokes equations with the " *
                            "`NonIdealCompressibleEulerEquations` are only implemented " *
                            "for equations of state obeying the ideal gas law, i.e., " *
                            "`IdealGas` and thermally perfect gases such as " *
                            "`ThermallyPerfectGas9PolyFit`."))
    end
    return nothing
end

# Real type of a parameter, which may be a constant or a function of the state.
# `Union{}` is neutral for `promote_type`.
real_type_parameter(parameter::Real) = typeof(parameter)
real_type_parameter(parameter) = Union{}

# Parameters of the constructors of the compressible Navier-Stokes equations for the
# `NonIdealCompressibleEulerEquations`, see the comments at the top of this file.
function parameters_navier_stokes_nonideal(equations, mu, Prandtl)
    eos = equations.equation_of_state
    check_equation_of_state_navier_stokes(eos)

    # The real type is determined by the equation of state and the constant parameters
    RealT = promote_type(typeof(gas_constant_specific(eos)),
                         real_type_parameter(mu), real_type_parameter(Prandtl))
    R = one(RealT)
    Pr = Prandtl isa Real ? convert(RealT, Prandtl) : Prandtl
    # The ratio `kappa / mu = c_p(T) / Pr` and the parabolic time step restriction
    # depend on the temperature and are computed in `thermal_conductivity_over_viscosity`
    # and `max_diffusivity_navier_stokes_nonideal`.
    kappa_over_mu = max_visc_cond = convert(RealT, NaN)

    return R, Pr, kappa_over_mu, max_visc_cond
end

@doc raw"""
    CompressibleNavierStokesDiffusion1D(equations::NonIdealCompressibleEulerEquations1D;
                                        mu, Prandtl,
                                        gradient_variables = GradientVariablesPrimitive())
    CompressibleNavierStokesDiffusion2D(equations::NonIdealCompressibleEulerEquations2D;
                                        mu, Prandtl,
                                        gradient_variables = GradientVariablesPrimitive())

Compressible Navier-Stokes equations for the [`NonIdealCompressibleEulerEquations1D`](@ref)
and [`NonIdealCompressibleEulerEquations2D`](@ref), see
[`CompressibleNavierStokesDiffusion1D`](@ref) and [`CompressibleNavierStokesDiffusion2D`](@ref)
for the ideal gas case.

The temperature ``T`` is computed from the equation of state `equations.equation_of_state`,
and the thermal conductivity of Fourier's law is
```math
\kappa = \frac{c_p(T) \mu}{\mathrm{Pr}}
```
with the temperature-dependent specific heat capacity at constant pressure ``c_p(T)``.
As for the ideal gas case, the dynamic viscosity `mu` and the Prandtl number `Prandtl` can be
constants or functions of the state with signatures `mu(u, equations)` and
`Prandtl(u, equations)`, where `u` are the transformed variables according to
[`gradient_variable_transformation`](@ref). The temperature can be obtained via
`last(Trixi.convert_transformed_to_velocity_temperature(u, equations))`.
A temperature-dependent Prandtl number based on kinetic theory is provided by
[`PrandtlNumberEucken`](@ref).

Currently, only equations of state obeying the ideal gas law ``p = \rho R T`` are supported,
i.e., [`IdealGas`](@ref) and thermally perfect gases such as
[`ThermallyPerfectGas9PolyFit`](@ref), for which ``c_p = c_p(T)`` depends only on the
temperature. Since the temperature is given by the equation of state, there is no
keyword argument `R`.

!!! warning "Experimental code"
    This functionality is experimental and may change in any future release.
"""
function CompressibleNavierStokesDiffusion1D(equations::NonIdealCompressibleEulerEquations1D;
                                             mu, Prandtl,
                                             gradient_variables = GradientVariablesPrimitive())
    R, Pr, kappa_over_mu, max_visc_cond = parameters_navier_stokes_nonideal(equations,
                                                                            mu,
                                                                            Prandtl)

    return CompressibleNavierStokesDiffusion1D{typeof(gradient_variables),
                                               typeof(R), typeof(mu),
                                               typeof(equations),
                                               typeof(Pr)}(R, mu, Pr,
                                                           kappa_over_mu,
                                                           max_visc_cond,
                                                           equations,
                                                           gradient_variables)
end

function CompressibleNavierStokesDiffusion2D(equations::NonIdealCompressibleEulerEquations2D;
                                             mu, Prandtl,
                                             gradient_variables = GradientVariablesPrimitive())
    R, Pr, kappa_over_mu, max_visc_cond = parameters_navier_stokes_nonideal(equations,
                                                                            mu,
                                                                            Prandtl)

    return CompressibleNavierStokesDiffusion2D{typeof(gradient_variables),
                                               typeof(R), typeof(mu),
                                               typeof(equations),
                                               typeof(Pr)}(R, mu, Pr,
                                                           kappa_over_mu,
                                                           max_visc_cond,
                                                           equations,
                                                           gradient_variables)
end

# The keyword argument `R` of the ideal gas case is not available here.
function Base.similar(equations::CompressibleNavierStokesDiffusionNonIdeal1D,
                      ::Type{NewRealT}) where {NewRealT}
    mu = equations.mu isa Real ? convert(NewRealT, equations.mu) : equations.mu
    Prandtl = equations.Pr isa Real ? convert(NewRealT, equations.Pr) : equations.Pr
    return CompressibleNavierStokesDiffusion1D(similar(equations.equations_hyperbolic,
                                                       NewRealT);
                                               mu = mu,
                                               Prandtl = Prandtl,
                                               gradient_variables = equations.gradient_variables)
end

function Base.similar(equations::CompressibleNavierStokesDiffusionNonIdeal2D,
                      ::Type{NewRealT}) where {NewRealT}
    mu = equations.mu isa Real ? convert(NewRealT, equations.mu) : equations.mu
    Prandtl = equations.Pr isa Real ? convert(NewRealT, equations.Pr) : equations.Pr
    return CompressibleNavierStokesDiffusion2D(similar(equations.equations_hyperbolic,
                                                       NewRealT);
                                               mu = mu,
                                               Prandtl = Prandtl,
                                               gradient_variables = equations.gradient_variables)
end

# The temperature is given by the equation of state
@inline function temperature(u, equations::CompressibleNavierStokesDiffusionNonIdeal1D)
    return last(cons2thermo(u, equations.equations_hyperbolic))
end

@inline function temperature(u, equations::CompressibleNavierStokesDiffusionNonIdeal2D)
    return last(cons2thermo(u, equations.equations_hyperbolic))
end

@inline function heat_capacity_constant_pressure(T,
                                                 equations::CompressibleNavierStokesDiffusionNonIdeal)
    return heat_capacity_constant_pressure(T,
                                           equations.equations_hyperbolic.equation_of_state)
end

@inline function gas_constant_specific(equations::CompressibleNavierStokesDiffusionNonIdeal)
    return gas_constant_specific(equations.equations_hyperbolic.equation_of_state)
end

# Ratio of the thermal conductivity and the dynamic viscosity
# kappa / mu = c_p(T) / Pr for the transformed variables `u`
@inline function thermal_conductivity_over_viscosity(u,
                                                     equations::CompressibleNavierStokesDiffusionNonIdeal)
    T = last(convert_transformed_to_velocity_temperature(u, equations))
    c_p = heat_capacity_constant_pressure(T, equations)
    return c_p / prandtl_number(u, equations)
end

# Largest absolute eigenvalue `mu / rho * max(4/3, gamma(T) / Pr)` of the diffusivity
# matrix for the conservative variables `u`, see the docstrings of the
# dimension-specific methods of `max_diffusivity`. Here, the ratio of specific heats
# `gamma(T) = c_p(T) / c_v(T)` with `c_v(T) = c_p(T) - R` replaces the constant `gamma`
# of the ideal gas case, since `kappa / c_v = gamma(T) * mu / Pr`.
@inline function max_diffusivity_navier_stokes_nonideal(u, equations)
    # The viscosity and the Prandtl number expect the transformed variables
    u_transformed = gradient_variable_transformation(equations)(u, equations)
    mu = dynamic_viscosity(u_transformed, equations)
    Pr = prandtl_number(u_transformed, equations)

    T = last(convert_transformed_to_velocity_temperature(u_transformed, equations))
    c_p = heat_capacity_constant_pressure(T, equations)
    c_v = c_p - gas_constant_specific(equations)
    gamma_over_Pr = c_p / (c_v * Pr)

    return mu / u[1] * max(convert(typeof(gamma_over_Pr), 4) / 3, gamma_over_Pr)
end

@inline function max_diffusivity(u,
                                 equations_parabolic::CompressibleNavierStokesDiffusionNonIdeal1D)
    return max_diffusivity_navier_stokes_nonideal(u, equations_parabolic)
end

@inline function max_diffusivity(u,
                                 equations_parabolic::CompressibleNavierStokesDiffusionNonIdeal2D)
    return max_diffusivity_navier_stokes_nonideal(u, equations_parabolic)
end
end # @muladd
