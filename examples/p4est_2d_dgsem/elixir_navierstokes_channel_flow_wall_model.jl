using OrdinaryDiffEqSSPRK
using OrdinaryDiffEqCore: PIDController
using Trixi

###############################################################################
# semidiscretization of the compressible Navier-Stokes equations

# Channel flow with the wall-stress model of
# - A. Frère, C. Carton de Wiart, K. Hillewaert, P. Chatelain, G. Winckelmans (2017)
#   Application of wall-models to discontinuous Galerkin LES
#   [DOI: 10.1063/1.4998977](https://doi.org/10.1063/1.4998977)
#
# The domain is (0, 2pi) x (-1, 1) with periodic boundaries in x-direction and walls at
# y = ±1, i.e., the channel half-height is delta = 1. The initial velocity profile is given
# by the law of the wall with the friction velocity u_tau = 1 and the density rho = 1.
# Thus, the wall shear stress of the wall model is initially tau_w = rho * u_tau^2 = 1,
# which decelerates the flow. The friction Reynolds number is
# Re_tau = rho * u_tau * delta / mu = 1 / mu.

reynolds_number_tau() = 5200.0
gamma() = 1.4
prandtl_number() = 0.72
mu() = 1 / reynolds_number_tau()

equations = CompressibleEulerEquations2D(gamma())
equations_parabolic = CompressibleNavierStokesDiffusion2D(equations, mu = mu(),
                                                          Prandtl = prandtl_number())

# Constants of the law of the wall of Reichardt used by Frère et al. (2017)
kappa() = 0.38
constant_log_law() = 4.1

# Velocity parallel to the wall in units of u_tau for the wall distance y_plus in wall
# units, see `LawOfTheWallReichardt`
function velocity_law_of_the_wall(y_plus)
    return log(1 + kappa() * y_plus) / kappa() +
           (constant_log_law() - log(kappa()) / kappa()) *
           (1 - exp(-y_plus / 11) - y_plus / 11 * exp(-y_plus / 3))
end

# Uniform density and pressure. The pressure is chosen such that the Mach number at the
# center of the channel is 0.1, i.e., the flow is nearly incompressible.
rho_reference() = 1.0
mach_number_center() = 0.1
function p_reference()
    velocity_center = velocity_law_of_the_wall(reynolds_number_tau())
    return (velocity_center / mach_number_center())^2 * rho_reference() / gamma()
end

function initial_condition_channel_flow(x, t, equations::CompressibleEulerEquations2D)
    # distance to the closest wall in wall units
    y_plus = (1 - abs(x[2])) * reynolds_number_tau()
    v1 = velocity_law_of_the_wall(y_plus)
    return prim2cons(SVector(rho_reference(), v1, 0.0, p_reference()), equations)
end
initial_condition = initial_condition_channel_flow

# Frère et al. (2017) recommend an even polynomial degree in the elements at the walls.
polydeg = 4
surface_flux = flux_lax_friedrichs
volume_flux = flux_shima_etal_turbo
solver = DGSEM(polydeg = polydeg, surface_flux = surface_flux,
               volume_integral = VolumeIntegralFluxDifferencing(volume_flux))

# The elements at the walls have the height 0.2 * delta, which is the wall distance of
# the input points of the wall model.
trees_per_dimension = (20, 10)
mesh = P4estMesh(trees_per_dimension, polydeg = polydeg,
                 coordinates_min = (0.0, -1.0), coordinates_max = (2 * pi, 1.0),
                 periodicity = (true, false), initial_refinement_level = 0)

# The wall shear stress of the wall model is imposed via the parabolic fluxes.
# The hyperbolic part uses slip walls.
boundary_conditions = (; y_neg = boundary_condition_slip_wall,
                       y_pos = boundary_condition_slip_wall)

law_of_the_wall = LawOfTheWallReichardt(kappa = kappa(), C = constant_log_law())
velocity_bc_wall = WallModel(law_of_the_wall)
heat_bc_wall = Adiabatic((x, t, equations_parabolic) -> 0.0)
boundary_condition_wall = BoundaryConditionNavierStokesWall(velocity_bc_wall, heat_bc_wall)
boundary_conditions_parabolic = (; y_neg = boundary_condition_wall,
                                 y_pos = boundary_condition_wall)

semi = SemidiscretizationHyperbolicParabolic(mesh, (equations, equations_parabolic),
                                             initial_condition, solver;
                                             boundary_conditions = (boundary_conditions,
                                                                    boundary_conditions_parabolic))

###############################################################################
# ODE solvers, callbacks etc.

# The time is measured in units of delta / u_tau.
tspan = (0.0, 1.0)
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()

analysis_interval = 1000
analysis_callback = AnalysisCallback(semi, interval = analysis_interval)

alive_callback = AliveCallback(analysis_interval = analysis_interval)

save_solution = SaveSolutionCallback(interval = 5000,
                                     save_initial_solution = true,
                                     save_final_solution = true,
                                     solution_variables = cons2prim)

callbacks = CallbackSet(summary_callback,
                        analysis_callback,
                        alive_callback,
                        save_solution)

###############################################################################
# run the simulation

time_int_tol = 1e-6
sol = solve(ode, SSPRK43(thread = Trixi.Threaded());
            controller = PIDController(0.55, -0.27, 0.05), # optimized for SSPRK43
            dt = 1e-6, abstol = time_int_tol, reltol = time_int_tol,
            ode_default_options()..., callback = callbacks)
