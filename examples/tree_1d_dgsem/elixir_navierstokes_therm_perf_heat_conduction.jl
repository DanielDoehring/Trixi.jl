using OrdinaryDiffEqLowStorageRK
using Trixi

###############################################################################
# semidiscretization of the compressible Navier-Stokes equations for a thermally
# perfect gas

# High-temperature heat conduction in air at rest between two isothermal walls at
# 500 K and 3000 K, which are 1 mm apart. The gas is modeled as a thermally perfect gas,
# i.e., the heat capacities depend on the temperature, using the NASA 9-coefficient
# polynomials for air, see `ThermallyPerfectGas9PolyFit`.
# The temperature varies initially linearly between the walls at constant pressure.
# With a constant thermal conductivity, this would be a steady state. Here, the thermal
# conductivity increases strongly with the temperature since both the viscosity and the
# heat capacity increase with the temperature. Thus, the temperature profile and the
# gas evolve towards a non-linear steady state.
eos = ThermallyPerfectGas9PolyFit()
equations = NonIdealCompressibleEulerEquations1D(eos)

# Sutherland's law for the dynamic viscosity of air, see e.g.
# Frank M. White: Viscous Fluid Flow, 2nd Edition.
# 1991, McGraw-Hill, ISBN, 0-07-069712-4
# Pages 28 and 29.
# Note that Sutherland's law is fitted to data for moderate temperatures and is less
# accurate for temperatures beyond about 2000 K.
temperature_ref() = 273.15 # [K]
sutherland_constant_air() = 110.4 # [K]
mu_ref() = 1.716e-5 # [Pa s]

@inline function mu(u, equations)
    RealT = eltype(u)
    T_ref = convert(RealT, temperature_ref())
    C_air = convert(RealT, sutherland_constant_air())
    T = last(Trixi.convert_transformed_to_velocity_temperature(u, equations))
    return convert(RealT, mu_ref()) * (T_ref + C_air) / (T + C_air) * (T / T_ref)^1.5f0
end

# The thermal conductivity kappa = c_p(T) * mu / Pr is determined by the temperature-dependent
# Prandtl number of the modified Eucken relation of Hirschfelder, i.e.,
# kappa = mu * (15/4 R + 1.32 * (c_p(T) - 5/2 R)), see `PrandtlNumberEucken`.
equations_parabolic = CompressibleNavierStokesDiffusion1D(equations, mu = mu,
                                                          Prandtl = PrandtlNumberEucken(factor_internal = 1.32),
                                                          gradient_variables = GradientVariablesPrimitive())

temperature_left() = 500.0 # [K]
temperature_right() = 3000.0 # [K]
pressure_ambient() = 101325.0 # [Pa]
coordinates_min = 0.0 # [m]
coordinates_max = 1.0e-3 # [m]

function initial_condition_heat_conduction(x, t,
                                           equations::NonIdealCompressibleEulerEquations1D)
    RealT = eltype(x)
    eos = equations.equation_of_state

    # Linear temperature profile between the walls at constant pressure
    xi = (x[1] - coordinates_min) / (coordinates_max - coordinates_min)
    T = convert(RealT, temperature_left()) +
        xi * convert(RealT, temperature_right() - temperature_left())
    v1 = zero(RealT)
    # Specific volume V = R T / p from the ideal gas law
    V = eos.R_specific * T / convert(RealT, pressure_ambient())

    return thermo2cons(SVector(V, v1, T), equations)
end
initial_condition = initial_condition_heat_conduction

solver = DGSEM(polydeg = 3, surface_flux = flux_hll)

mesh = TreeMesh(coordinates_min, coordinates_max,
                initial_refinement_level = 4,
                periodicity = false)

# No-slip isothermal walls
velocity_bc = NoSlip((x, t, equations_parabolic) -> zero(eltype(x)))
heat_bc_left = Isothermal((x, t, equations_parabolic) -> temperature_left())
heat_bc_right = Isothermal((x, t, equations_parabolic) -> temperature_right())
boundary_condition_left = BoundaryConditionNavierStokesWall(velocity_bc, heat_bc_left)
boundary_condition_right = BoundaryConditionNavierStokesWall(velocity_bc, heat_bc_right)

boundary_conditions = (; x_neg = boundary_condition_slip_wall,
                       x_pos = boundary_condition_slip_wall)

boundary_conditions_parabolic = (; x_neg = boundary_condition_left,
                                 x_pos = boundary_condition_right)

semi = SemidiscretizationHyperbolicParabolic(mesh, (equations, equations_parabolic),
                                             initial_condition, solver;
                                             boundary_conditions = (boundary_conditions,
                                                                    boundary_conditions_parabolic))

###############################################################################
# ODE solvers, callbacks etc.

tspan = (0.0, 2.0e-5) # [s]
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()

analysis_interval = 1000
analysis_callback = AnalysisCallback(semi, interval = analysis_interval)

alive_callback = AliveCallback(analysis_interval = analysis_interval)

stepsize_callback = StepsizeCallback(cfl = 1.0, cfl_parabolic = 0.5)

callbacks = CallbackSet(summary_callback,
                        analysis_callback, alive_callback,
                        stepsize_callback)

###############################################################################
# run the simulation

sol = solve(ode, CarpenterKennedy2N54(williamson_condition = false);
            dt = 1, # solve needs some value here but it will be overwritten by the stepsize_callback
            ode_default_options()..., callback = callbacks);
