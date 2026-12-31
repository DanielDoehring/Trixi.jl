@testsnippet TreeMesh1DAdvection begin
    EXAMPLES_DIR = joinpath(examples_dir(), "tree_1d_dgsem")
end

@testitem "elixir_advection_basic.jl" setup=[Setup, TreeMesh1DAdvection] tags=[:tree_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_basic.jl"),
                        l2=[6.0388296447998465e-6],
                        linf=[3.217887726258972e-5])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "elixir_advection_gauss_legendre.jl" setup=[Setup, TreeMesh1DAdvection] tags=[:tree_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_gauss_legendre.jl"),
                        l2=[2.515203865524688e-6], linf=[8.660338936650191e-6])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "elixir_advection_limiter_liu_zhang.jl" setup=[Setup, TreeMesh1DAdvection] tags=[:tree_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_limiter_liu_zhang.jl"),
                        l2=[0.09842318275842536],
                        linf=[0.5084209598077918])
    u = Trixi.wrap_array_native(sol.u[end], semi)
    # matches thresholds = (1e-3,) up to a tolerance
    @test minimum(u) > 1e-3 - 10 * eps()
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "elixir_advection_limiter_liu_zhang_amr.jl" setup=[Setup, TreeMesh1DAdvection] tags=[:tree_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_limiter_liu_zhang_amr.jl"),
                        l2=[0.08104042028981012], linf=[0.5248014378268002])
    u = Trixi.wrap_array_native(sol.u[end], semi)
    # matches thresholds = (1e-3,) up to a tolerance
    @test minimum(u) > 1e-3 - 10 * eps()
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "elixir_advection_basic.jl (max_abs_speed)" setup=[Setup, TreeMesh1DAdvection] tags=[:tree_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_basic.jl"),
                        surface_flux=FluxLaxFriedrichs(max_abs_speed),
                        l2=[6.0388296447998465e-6],
                        linf=[3.217887726258972e-5])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "elixir_advection_amr.jl" setup=[Setup, TreeMesh1DAdvection] tags=[:tree_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_amr.jl"),
                        l2=[0.3540206249507417],
                        linf=[0.9999896603382347])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "elixir_advection_amr_nonperiodic.jl" setup=[Setup, TreeMesh1DAdvection] tags=[:tree_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_amr_nonperiodic.jl"),
                        l2=[4.283508859843524e-6],
                        linf=[3.235356127918171e-5])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh1D: IndicatorMultiresolution" setup=[Setup, TreeMesh1DAdvection] tags=[:tree_part1] begin
    equations = LinearScalarAdvectionEquation1D(1.0)
    polydeg = 3
    solver = DGSEM(; polydeg, surface_flux = flux_lax_friedrichs)

    function compute_details(initial_condition; initial_refinement_level = 2,
                             refine_locally = true, kwargs...)
        mesh = TreeMesh(-1.0, 1.0; initial_refinement_level, periodicity = false)
        if refine_locally
            # Refine the leftmost element twice to get refined cells whose children are
            # an element and a cell that has been refined further
            for _ in 1:2
                Trixi.refine!(mesh.tree, [first(Trixi.leaf_cells(mesh.tree))])
            end
        end
        boundary_conditions = BoundaryConditionDirichlet(initial_condition)
        semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                            boundary_conditions)
        indicator = IndicatorMultiresolution(semi; kwargs...)
        u_ode = compute_coefficients(0.0, semi)
        GC.@preserve u_ode begin
            u = Trixi.wrap_array(u_ode, semi)
            indicator(u, Trixi.mesh_equations_solver_cache(semi)...)
        end
        return indicator.cache
    end

    # The details of polynomials vanish if they can be represented on all refined cells
    cubic(x, t, equations) = SVector(1 + x[1] - 2 * x[1]^2 + x[1]^3)
    cache = compute_details(cubic)
    @test maximum(cache.detail_norms) < 1.0e-13

    # All refined cells are considered, not only the parent cells of the elements
    @test sort(cache.family_levels) == [0, 1, 1, 2, 3]
    @test cache.family_volumes == 2 * 0.5 .^ cache.family_levels

    # The scaled norm of the details of a jump from -1 to 1 at the center of a cell is
    # sqrt(1 - 3/4 - 7/64) = 3/8 if the integral is computed exactly
    jump_center(x, t, equations) = SVector(x[1] < 0 ? -1.0 : 1.0)
    cache = compute_details(jump_center; initial_refinement_level = 1,
                            refine_locally = false)
    @test isapprox(only(cache.detail_norms), 3 / 8, rtol = 0.01)

    # The details decrease with the optimal order where the solution is smooth
    # and do not decrease at discontinuities
    smooth(x, t, equations) = SVector(2 + sinpi(x[1]))
    jump(x, t, equations) = SVector(x[1] < 0.1 ? 1.0 : 2.0)
    norms_smooth, norms_jump = map((smooth, jump)) do initial_condition
        map((5, 6)) do initial_refinement_level
            cache = compute_details(initial_condition; initial_refinement_level,
                                    refine_locally = false)
            maximum(cache.alpha)
        end
    end
    @test isapprox(log2(norms_smooth[1] / norms_smooth[2]), polydeg + 1, atol = 0.1)
    @test isapprox(norms_jump[1], norms_jump[2], rtol = 0.2)

    # Without reference values, the scaled norms do not depend on the units of the variables
    smooth_small(x, t, equations) = smooth(x, t, equations) / 1000
    norms = map((smooth, smooth_small)) do initial_condition
        compute_details(initial_condition; reference_values = nothing).detail_norms
    end
    @test norms[1] ≈ norms[2]
end

@testitem "TreeMesh1D: ControllerMultiresolution" setup=[Setup, TreeMesh1DAdvection] tags=[:tree_part1] begin
    equations = LinearScalarAdvectionEquation1D(1.0)
    solver = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs)

    # Check the controller values of all elements given their midpoints.
    # The cells on level 3 are [0, 1], [1, 2], ..., [7, 8]. The solution is not constant only
    # in one of them, which has the given `midpoint` and is refined once if `refine_locally`.
    function check_values(expected_value, midpoint; initial_refinement_level = 4,
                          refine_locally = false, periodicity = false, kwargs...)
        mesh = TreeMesh(0.0, 8.0; initial_refinement_level, periodicity)
        if refine_locally
            Trixi.refine_box!(mesh.tree, midpoint - 0.5, midpoint + 0.5)
        end
        function initial_condition(x, t, equations)
            return SVector(abs(x[1] - midpoint) < 0.4 ? 2.0 : 1.0)
        end
        boundary_conditions = periodicity ? boundary_condition_periodic :
                              BoundaryConditionDirichlet(initial_condition)
        semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                            boundary_conditions)
        controller = ControllerMultiresolution(semi, IndicatorMultiresolution(semi);
                                               max_level = 5, threshold_constant = 0.1,
                                               expected_order = 1, kwargs...)
        u_ode = compute_coefficients(0.0, semi)
        values = GC.@preserve u_ode begin
            u = Trixi.wrap_array(u_ode, semi)
            controller(u, Trixi.mesh_equations_solver_cache(semi)...; iter = 1)
        end
        (; node_coordinates) = semi.cache.elements
        return all(eachindex(values)) do element
            x = (node_coordinates[1, 1, element] + node_coordinates[1, end, element]) / 2
            values[element] == expected_value(x)
        end
    end

    # Refine the children of the cell [3, 4] with significant details and
    # keep both neighbors refined
    @test check_values(3.5) do x
        return 3 < x < 4 ? 1 : (2 < x < 5 ? 0 : -1)
    end
    # Same at the boundary, where a second neighbor exists only for periodic domains
    @test check_values(0.5) do x
        return 0 < x < 1 ? 1 : (x < 2 ? 0 : -1)
    end
    @test check_values(0.5, periodicity = true) do x
        return 0 < x < 1 ? 1 : (x < 2 || x > 7 ? 0 : -1)
    end

    # Refine neighboring elements that are larger than the elements with significant details.
    # The parent cell [2, 4] has significant details, too. Thus, its neighbors [0, 2] and
    # [4, 6] stay refined, but [6, 8] is coarsened.
    @test check_values(3.5, initial_refinement_level = 3, refine_locally = true,
                       refinement_factor = 1000) do x
        return 3 < x < 4 ? 0 : (2 < x < 5 ? 1 : (x < 6 ? 0 : -1))
    end

    # Bounds of the refinement level
    @test check_values(x -> -1, 3.5, max_level = 3)
    @test check_values(x -> 1, 3.5, base_level = 5)
end

@testitem "elixir_advection_basic.jl (No errors)" setup=[Setup, TreeMesh1DAdvection] tags=[:tree_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_basic.jl"),
                        analysis_callback=AnalysisCallback(semi, interval = 42,
                                                           analysis_errors = Symbol[]))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "elixir_advection_convergence_fvO2.jl" setup=[Setup, TreeMesh1DAdvection] tags=[:tree_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_convergence_fvO2.jl"),
                        l2=[0.0024544920169555706], linf=[0.007837347144210138])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "elixir_advection_finite_volume.jl" setup=[Setup, TreeMesh1DAdvection] tags=[:tree_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_finite_volume.jl"),
                        l2=[0.011662300515980219],
                        linf=[0.01647256923710194])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "elixir_advection_perk2.jl" setup=[Setup, TreeMesh1DAdvection] tags=[:tree_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_perk2.jl"),
                        l2=[0.011288030389423475],
                        linf=[0.01596735472556976])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 8000)
end

# Testing the second-order paired explicit Runge-Kutta (PERK) method without stepsize callback
@testitem "elixir_advection_perk2.jl(fixed time step)" setup=[Setup, TreeMesh1DAdvection] tags=[:tree_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_perk2.jl"),
                        dt=2.0e-3,
                        tspan=(0.0, 20.0),
                        save_solution=SaveSolutionCallback(dt = 0.1 + 1.0e-8),
                        callbacks=CallbackSet(summary_callback, save_solution,
                                              analysis_callback, alive_callback),
                        l2=[9.886271430207691e-6],
                        linf=[3.729460413781638e-5])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 8000)
end

# Testing the second-order paired explicit Runge-Kutta (PERK) method with the optimal CFL number
@testitem "elixir_advection_perk2_optimal_cfl.jl" setup=[Setup, TreeMesh1DAdvection] tags=[:tree_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_perk2_optimal_cfl.jl"),
                        l2=[0.0009700887119146429],
                        linf=[0.00137209242077041])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 8000)
end

@testitem "elixir_advection_doublefloat.jl" setup=[Setup, TreeMesh1DAdvection] tags=[:tree_part1] begin
    using DoubleFloats: Double64
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_doublefloat.jl"),
                        l2=Double64[6.80895929885700039832943251427357703e-11],
                        linf=Double64[5.82834770064525291688100323411704252e-10])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "elixir_advection_multifloats.jl" setup=[Setup, TreeMesh1DAdvection] tags=[:tree_part1] begin
    using MultiFloats: Float64x2
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_multifloats.jl"),
                        l2=[Float64x2(6.80895929885700039832943251427357703e-11)],
                        linf=[Float64x2(5.82834770064525291688100323411704252e-10)])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "elixir_advection_uncertainty.jl" setup=[Setup, TreeMesh1DAdvection] tags=[:tree_part1] begin
    using Measurements: Measurements, ±
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_uncertainty.jl"),
                        l2=[0.0008620826796608379 ± 0.012435238949481793],
                        linf=[0.0030390588815580877 ± 0.04215039135177997])
    # Elements of type `Measurement` store heap-allocated derivatives. Trigger a full
    # garbage collection to detect references to freed objects in long-lived buffers,
    # which crash the garbage collector.
    GC.gc()
    # The uncertainty is the norm of its components with respect to the independent
    # variables, which are computed from the stored derivatives
    @test all(sol.u[end]) do x
        components = values(Measurements.uncertainty_components(x))
        return sqrt(sum(abs2, components)) ≈ Measurements.uncertainty(x)
    end
    # Operations with `Measurement`s allocate
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 100_000)
end
