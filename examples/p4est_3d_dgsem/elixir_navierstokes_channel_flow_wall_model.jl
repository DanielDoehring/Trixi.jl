using OrdinaryDiffEqSSPRK
using OrdinaryDiffEqCore: PIDController
using Trixi

###############################################################################
# semidiscretization of the compressible Navier-Stokes equations

# Wall-modeled large eddy simulation (WMLES) of the turbulent plane channel flow of
# `elixir_navierstokes_channel_flow.jl` at the friction Reynolds number Re_tau = 5200 with
# the wall-stress model of
# - A. Frère, C. Carton de Wiart, K. Hillewaert, P. Chatelain, G. Winckelmans (2017)
#   Application of wall-models to discontinuous Galerkin LES
#   [DOI: 10.1063/1.4998977](https://doi.org/10.1063/1.4998977)
#
# The steep velocity gradients at the walls are not resolved. Instead, the wall shear stress
# is computed from the law of the wall at the input points of the wall model. As in the
# wall-resolved simulation, the flow is driven by the constant pressure gradient
# dp/dx = -1, i.e., the friction velocity is u_tau = 1 in the statistically steady state
# and Re_tau = 1 / mu. The mean velocity profile can be compared with the DNS data of
# - M. Lee, R. D. Moser (2015)
#   Direct numerical simulation of turbulent channel flow up to Re_tau ≈ 5200
#   [DOI: 10.1017/jfm.2015.268](https://doi.org/10.1017/jfm.2015.268)

reynolds_number_tau_wall_model() = 5200.0

# Same equations as in `elixir_navierstokes_channel_flow.jl`, but with the viscosity
# for `reynolds_number_tau_wall_model()`
equations = CompressibleEulerEquations3D(1.4)
equations_parabolic = CompressibleNavierStokesDiffusion3D(equations,
                                                          mu = 1 /
                                                               reynolds_number_tau_wall_model(),
                                                          Prandtl = 0.72)

# Constants of the law of the wall of Reichardt used by Frère et al. (2017)
kappa() = 0.38
constant_log_law() = 4.1
law_of_the_wall = LawOfTheWallReichardt(kappa = kappa(), C = constant_log_law())

# Mean velocity profile given by the law of the wall with u_tau = 1 superimposed with the
# oblique waves of `elixir_navierstokes_channel_flow.jl` that trigger the transition to
# turbulence. The pressure is chosen such that the Mach number at the center of the
# channel is 0.1, i.e., the flow is nearly incompressible.
function initial_condition_channel_flow_wall_model(x, t,
                                                   equations::CompressibleEulerEquations3D)
    # Perturbed velocity profile of the wall-resolved simulation at `reynolds_number_tau()`
    rho, v1, v2, v3, _ = cons2prim(initial_condition_channel_flow(x, t, equations),
                                   equations)

    # Replace the mean velocity profile of the wall-resolved simulation by the law of the
    # wall at `reynolds_number_tau_wall_model()`
    y_plus_wall_resolved = (1 - abs(x[2])) * reynolds_number_tau()
    v1_mean_wall_resolved = (1 / 0.41 * log(1 + 0.41 * y_plus_wall_resolved) +
                             7.8 * (1 - exp(-y_plus_wall_resolved / 11) -
                              y_plus_wall_resolved / 11 * exp(-y_plus_wall_resolved / 3)))
    y_plus = (1 - abs(x[2])) * reynolds_number_tau_wall_model()
    v1 += Trixi.velocity_plus(y_plus, law_of_the_wall) - v1_mean_wall_resolved

    velocity_center = Trixi.velocity_plus(reynolds_number_tau_wall_model(),
                                          law_of_the_wall)
    p = (velocity_center / 0.1)^2 * rho / equations.gamma

    return prim2cons(SVector(rho, v1, v2, v3, p), equations)
end

# Frère et al. (2017) recommend an even polynomial degree in the elements at the walls.
polydeg = 4

# In contrast to the wall-resolved simulation, the mesh is not clustered towards the walls.
# The elements at the walls have the height delta / 4, which is the wall distance of the
# input points of the wall model, i.e., y_plus = 1300.
trees_per_dimension = (8, 8, 4)
mesh = P4estMesh(trees_per_dimension, polydeg = polydeg,
                 coordinates_min = (0.0, -1.0, 0.0),
                 coordinates_max = (2 * pi, 1.0, 1.0 * pi),
                 periodicity = (true, false, true), initial_refinement_level = 0)

# The wall shear stress of the wall model is imposed via the parabolic fluxes of adiabatic
# walls. As in the wall-resolved simulation, the hyperbolic part uses slip walls.
boundary_condition_wall_model = BoundaryConditionNavierStokesWall(WallModel(law_of_the_wall),
                                                                  Adiabatic((x, t,
                                                                            equations_parabolic) -> 0.0))

# The time is measured in units of delta / u_tau. Use a much longer final time to
# collect turbulence statistics.
tspan = (0.0, 5.0)

trixi_include(@__MODULE__, joinpath(@__DIR__, "elixir_navierstokes_channel_flow.jl"),
              equations = equations, equations_parabolic = equations_parabolic,
              initial_condition = initial_condition_channel_flow_wall_model,
              polydeg = polydeg, mesh = mesh,
              boundary_conditions_parabolic = (; y_neg = boundary_condition_wall_model,
                                               y_pos = boundary_condition_wall_model),
              tspan = tspan)
