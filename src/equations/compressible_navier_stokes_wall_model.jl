# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

@doc raw"""
    AbstractLawOfTheWall

Abstract supertype of the laws of the wall that can be used as the `law` of the
[`WallModel`](@ref), e.g., [`LawOfTheWallReichardt`](@ref). A law of the wall describes
the velocity ``u^+ = u_\parallel / u_\tau`` parallel to the wall as a function of the wall
distance ``y^+ = y u_\tau / \nu``, both in wall units, i.e., scaled with the friction
velocity ``u_\tau`` and the kinematic viscosity ``\nu``. A subtype `law` must implement
`velocity_plus(y_plus, law)` and its derivative `velocity_plus_derivative(y_plus, law)`.
The wall shear stress then follows from [`Trixi.friction_velocity`](@ref), see
[`Trixi.wall_shear_stress`](@ref).
"""
abstract type AbstractLawOfTheWall end

"""
    friction_velocity(velocity_parallel, wall_distance, kinematic_viscosity, law)

Compute the friction velocity ``u_\\tau`` from the law of the wall `law`, e.g.,
[`LawOfTheWallReichardt`](@ref), for the velocity `velocity_parallel` parallel to the wall
at the distance `wall_distance` from the wall, see [`Trixi.AbstractLawOfTheWall`](@ref).
"""
@inline function friction_velocity(velocity_parallel, wall_distance,
                                   kinematic_viscosity, law::AbstractLawOfTheWall)
    # The law of the wall `u⁺ = u⁺(y⁺)` with `u⁺ = u_parallel / u_tau` and
    # `y⁺ = y * u_tau / nu` implies `y⁺ * u⁺(y⁺) = u_parallel * y / nu`, which is
    # solved for `y⁺` by Newton's method.
    reynolds_number = velocity_parallel * wall_distance / kinematic_viscosity
    if reynolds_number <= 0
        return zero(reynolds_number)
    end

    # Start from the solution for the viscous sublayer `u⁺ = y⁺`. Newton's method
    # converges monotonically after the first step if `y⁺ * u⁺(y⁺)` is increasing
    # and convex, as for `LawOfTheWallReichardt`.
    y_plus = sqrt(reynolds_number)
    tolerance = sqrt(eps(typeof(reynolds_number)))
    for _ in 1:50
        u_plus = velocity_plus(y_plus, law)
        derivative = u_plus + y_plus * velocity_plus_derivative(y_plus, law)
        increment = (y_plus * u_plus - reynolds_number) / derivative
        y_plus -= increment
        if abs(increment) <= tolerance * y_plus
            break
        end
    end

    return y_plus * kinematic_viscosity / wall_distance
end

@doc raw"""
    wall_shear_stress(u_input, velocity_parallel, wall_distance, law, equations)

Magnitude of the wall shear stress ``\tau_w`` of the [`WallModel`](@ref) with the closure
`law`. Here, `u_input` are the transformed variables (see
[`gradient_variable_transformation`](@ref)) at an input point of the wall model with the
distance `wall_distance` from the wall, and `velocity_parallel` is the magnitude of the
velocity parallel to the wall at this input point. The wall shear stress acts against
this velocity.

For a law of the wall `law::AbstractLawOfTheWall` (see
[`Trixi.AbstractLawOfTheWall`](@ref)), the wall shear stress is ``\tau_w = \rho u_\tau^2``
with the friction velocity ``u_\tau`` computed by [`Trixi.friction_velocity`](@ref) from
the density ``\rho`` and the kinematic viscosity ``\nu = \mu / \rho`` at the input point.
Other closures can be used in the `WallModel` by implementing this function for a new
type of `law`.
"""
@inline function wall_shear_stress(u_input, velocity_parallel, wall_distance,
                                   law::AbstractLawOfTheWall, equations)
    rho = density_wall_model(u_input, equations)
    nu = dynamic_viscosity(u_input, equations) / rho
    u_tau = friction_velocity(velocity_parallel, wall_distance, nu, law)
    return rho * u_tau^2
end

@doc raw"""
    WallModel(law = LawOfTheWallReichardt(); input_element = 2)

Wall-stress model for wall-modeled large eddy simulations following
- A. Frère, C. Carton de Wiart, K. Hillewaert, P. Chatelain, G. Winckelmans (2017)
  Application of wall-models to discontinuous Galerkin LES
  [DOI: 10.1063/1.4998977](https://doi.org/10.1063/1.4998977)

Use it as the velocity boundary condition of [`BoundaryConditionNavierStokesWall`](@ref)
with an [`Adiabatic`](@ref) heat boundary condition, together with
[`boundary_condition_slip_wall`](@ref) for the hyperbolic part, e.g.,
```julia
boundary_condition = BoundaryConditionNavierStokesWall(WallModel(),
                                                       Adiabatic((x, t, equations) -> 0.0))
```

Instead of resolving the steep velocity gradients at the wall, the wall is treated as a
slip wall (see [`Slip`](@ref)) and the wall shear stress ``\tau_w`` is prescribed via the
parabolic flux. As for `Slip`, the normal velocity vanishes at the wall (weakly) and the
normal viscous stress is taken from the interior.
The wall shear stress acts against the velocity ``u_\parallel`` parallel to the wall at an input
point with distance ``y`` from the wall. Its magnitude is computed by the closure `law` from
the solution at the input point, see [`Trixi.wall_shear_stress`](@ref).
For a law of the wall (see [`Trixi.AbstractLawOfTheWall`](@ref)) such as the default
[`LawOfTheWallReichardt`](@ref), the friction velocity ``u_\tau = \sqrt{\tau_w / \rho}``
is computed by solving ``u_\parallel / u_\tau = u^+(y u_\tau / \nu)``, where the
density ``\rho`` and the kinematic viscosity ``\nu`` are evaluated at the input point.
Other closures can be used by implementing [`Trixi.wall_shear_stress`](@ref) for them.
The wall model is evaluated at each node and stage without averaging in space or time.

The input points are the nodes of the face of the wall-adjacent element opposite to the
wall, i.e., their wall distance is the height of the wall-adjacent element.
- `input_element = 2` (default): Use the solution of the second element off the wall, i.e.,
  of the neighbor across this face, as recommended by Frère et al. (2017). The wall-adjacent
  element then acts as a buffer element, for which they recommend an even polynomial degree.
  The neighbor must be a conforming neighbor on the same MPI rank. Wall elements with a
  mortar (e.g., from AMR), an MPI interface, or another boundary at this face fall back to
  `input_element = 1` (with a warning that is printed once).
- `input_element = 1`: Use the solution of the wall-adjacent element at the same points.
  This needs no data of other elements, but the input is taken from the element that is
  most affected by the under-resolution of the flow near the wall.

The wall is at rest, so the wall shear stress does no work and the normal energy flux is
the prescribed normal heat flux. The kinetic energy removed by the wall shear stress thus
becomes internal energy, which models the dissipation in the unresolved layer at the wall.

!!! warning "Experimental implementation"
    This is an experimental feature and may change in future releases.
    Currently, it is only implemented for the [`CompressibleNavierStokesDiffusion3D`](@ref)
    equations on a [`P4estMesh`](@ref) in 3D on CPUs and for adiabatic walls.
    The wall model is meant for three-dimensional turbulent flows, in which the resolved
    turbulent fluctuations transport momentum towards the wall.
"""
struct WallModel{Law}
    law::Law
    input_element::Int
    # Buffer for the map from element faces to conforming interfaces. It is updated in
    # each call of `calc_boundary_flux!` to support changes of the mesh.
    # TODO: Re-init actually required? If so, only after AMR I guess
    face_to_interface::Vector{Int}
end

function WallModel(law = LawOfTheWallReichardt(); input_element = 2)
    if !(input_element in (1, 2))
        throw(ArgumentError("`input_element` must be 1 or 2, but it is $input_element"))
    end
    return WallModel(law, input_element, Int[])
end

function Base.show(io::IO, wall_model::WallModel)
    print(io, "WallModel(", wall_model.law, "; input_element = ",
          wall_model.input_element, ")")
    return nothing
end

# The `Divergence` stage needs the solution away from the wall, which is not passed to
# boundary conditions. Thus, it is implemented in specialized methods of
# `calc_boundary_flux!`, see `compressible_navier_stokes_wall_model_3d.jl`.
function (boundary_condition::BoundaryConditionNavierStokesWall{<:WallModel})(flux_inner,
                                                                              u_inner,
                                                                              normal::AbstractVector,
                                                                              x, t,
                                                                              operator_type::Divergence,
                                                                              equations)
    throw(ArgumentError("`WallModel` is only implemented for the `P4estMesh` in 3D on CPUs"))
end
end # @muladd
