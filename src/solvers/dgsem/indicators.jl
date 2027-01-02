# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# Create the cache of an indicator constructed from a semidiscretization, e.g., for AMR
function create_cache_indicator(typ::Type{<:AbstractIndicator}, semi)
    return create_cache_indicator(typ, mesh_equations_solver_cache(semi)...)
end

function create_cache_indicator(typ::Type{<:AbstractIndicator},
                                mesh, equations::AbstractEquations, dg::DGSEM, cache)
    return create_cache_indicator(typ, equations, dg.basis)
end

# Add the values of `indicator` to `element_variables` under a name depending on the
# component using the indicator (last argument), e.g., a volume integral or the
# `AMRCallback`.
function get_element_variables_indicator!(element_variables,
                                          indicator::AbstractIndicator,
                                          ::AbstractVolumeIntegralShockCapturing)
    element_variables[:indicator_shock_capturing] = indicator.cache.alpha
    return nothing
end

"""
    IndicatorHennemannGassner(equations::AbstractEquations, basis;
                              alpha_max=0.5,
                              alpha_min=0.001,
                              alpha_smooth=true,
                              variable)
    IndicatorHennemannGassner(semi::AbstractSemidiscretization;
                              alpha_max=0.5,
                              alpha_min=0.001,
                              alpha_smooth=true,
                              variable)

Indicator used for shock-capturing (when passing the `equations` and the `basis`)
or adaptive mesh refinement (AMR, when passing the `semi`).

See also [`VolumeIntegralShockCapturingHG`](@ref).

## References

- Hennemann, Rueda-Ramírez, Hindenlang, Gassner (2021)
  "A provably entropy stable subcell shock capturing approach for high order split form DG
  for the compressible Euler equations"
  [arXiv: 2008.12044](https://arxiv.org/abs/2008.12044)
  [DOI: 10.1016/j.jcp.2020.109935](https://doi.org/10.1016/j.jcp.2020.109935)
"""
struct IndicatorHennemannGassner{RealT <: Real, Variable, Cache} <: AbstractIndicator
    alpha_max::RealT
    alpha_min::RealT
    alpha_smooth::Bool
    variable::Variable
    cache::Cache
end

# this method is used when the indicator is constructed as for shock-capturing volume integrals
function IndicatorHennemannGassner(equations::AbstractEquations, basis;
                                   alpha_max = 0.5,
                                   alpha_min = 0.001,
                                   alpha_smooth = true,
                                   variable)
    alpha_max, alpha_min = promote(alpha_max, alpha_min)
    cache = create_cache_indicator(IndicatorHennemannGassner, equations, basis)
    return IndicatorHennemannGassner{typeof(alpha_max), typeof(variable),
                                     typeof(cache)}(alpha_max,
                                                    alpha_min,
                                                    alpha_smooth,
                                                    variable,
                                                    cache)
end

# this method is used when the indicator is constructed as for AMR
function IndicatorHennemannGassner(semi::AbstractSemidiscretization;
                                   alpha_max = 0.5,
                                   alpha_min = 0.001,
                                   alpha_smooth = true,
                                   variable)
    alpha_max, alpha_min = promote(alpha_max, alpha_min)
    cache = create_cache_indicator(IndicatorHennemannGassner, semi)
    return IndicatorHennemannGassner{typeof(alpha_max), typeof(variable),
                                     typeof(cache)}(alpha_max,
                                                    alpha_min,
                                                    alpha_smooth,
                                                    variable,
                                                    cache)
end

function Base.show(io::IO, indicator::IndicatorHennemannGassner)
    @nospecialize indicator # reduce precompilation time

    print(io, "IndicatorHennemannGassner(")
    print(io, indicator.variable)
    print(io, ", alpha_max=", indicator.alpha_max)
    print(io, ", alpha_min=", indicator.alpha_min)
    print(io, ", alpha_smooth=", indicator.alpha_smooth)
    print(io, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", indicator::IndicatorHennemannGassner)
    @nospecialize indicator # reduce precompilation time
    setup = [
        "indicator variable" => indicator.variable,
        "max. α" => indicator.alpha_max,
        "min. α" => indicator.alpha_min,
        "smooth α" => (indicator.alpha_smooth ? "yes" : "no")
    ]
    summary_box(io, "IndicatorHennemannGassner", setup)
    return nothing
end

function (indicator_hg::IndicatorHennemannGassner)(u, mesh, equations, dg::DGSEM, cache;
                                                   kwargs...)
    @unpack alpha_smooth = indicator_hg
    @unpack alpha, alpha_tmp = indicator_hg.cache
    # The blending factors are resized lazily on every call instead of eagerly via
    # `resize_cache_volume_integral!` since this indicator is also used by AMR
    # controllers, i.e., outside of any tree of volume integrals. This is safe since
    # the indicator is evaluated for all elements before the per-element loop of the
    # volume integral, and `resize!` does nothing if the size does not change.
    # In contrast, state written inside `volume_integral_kernel!` (e.g., `alpha` of
    # `IndicatorEntropyCorrection`) must be sized eagerly, since resizing it in a
    # threaded loop over the elements would be a data race.
    resize!(alpha, nelements(dg, cache))
    if alpha_smooth
        resize!(alpha_tmp, nelements(dg, cache))
    end

    # magic parameters
    # TODO: Are there better values for Float32?
    RealT = real(dg)
    threshold = 0.5f0 * 10^(convert(RealT, -1.8) * nnodes(dg)^convert(RealT, 0.25))
    o_0001 = convert(RealT, 0.0001)
    parameter_s = log((1 - o_0001) / o_0001)

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u, mesh, equations, dg, cache)
        check_axes_indicator_hennemann_gassner(indicator_hg, mesh, dg)
    end

    @threaded for element in eachelement(dg, cache)
        # This is dispatched by mesh dimension.
        # Use this function barrier and unpack inside to avoid passing closures to
        # Polyester.jl with `@batch` (`@threaded`).
        # Otherwise, `@threaded` does not work here with Julia ARM on macOS.
        # See https://github.com/JuliaSIMD/Polyester.jl/issues/88.
        calc_indicator_hennemann_gassner!(indicator_hg, threshold, parameter_s, u,
                                          element, mesh, equations, dg, cache)
    end

    if alpha_smooth
        apply_smoothing!(mesh, alpha, alpha_tmp, dg, cache)
        apply_smoothing_mpi!(mesh, alpha, alpha_tmp, indicator_hg.cache, dg, cache)
    end

    return alpha
end

function get_element_variables_volume_integral!(element_variables, u, mesh, equations,
                                                volume_integral::VolumeIntegralAdaptive{<:IndicatorHennemannGassner},
                                                dg, cache)
    # call the indicator to get up-to-date values for IO
    volume_integral.indicator(u, mesh, equations, dg, cache)
    return get_element_variables_indicator!(element_variables,
                                            volume_integral.indicator,
                                            volume_integral)
end

function get_element_variables_indicator!(element_variables,
                                          indicator::IndicatorHennemannGassner,
                                          ::VolumeIntegralAdaptive)
    element_variables[:indicator_volume_integral_adaptive] = indicator.cache.alpha
    return nothing
end

"""
    IndicatorLöhner (equivalent to IndicatorLoehner)

    IndicatorLöhner(equations::AbstractEquations, basis;
                    f_wave=0.2, variable)
    IndicatorLöhner(semi::AbstractSemidiscretization;
                    f_wave=0.2, variable)

AMR indicator adapted from a FEM indicator by Löhner (1987), also used in the
FLASH code as standard AMR indicator.
The indicator estimates a weighted second derivative of a specified variable locally.

When constructed to be used for AMR, pass the `semi`. Pass the `equations`,
and `basis` if this indicator should be used for shock capturing.

## References

- Löhner (1987)
  "An adaptive finite element scheme for transient problems in CFD"
  [DOI: 10.1016/0045-7825(87)90098-3](https://doi.org/10.1016/0045-7825(87)90098-3)
- [https://flash.rochester.edu/site/flashcode/user_support/flash4_ug_4p62/node59.html#SECTION05163100000000000000](https://flash.rochester.edu/site/flashcode/user_support/flash4_ug_4p62/node59.html#SECTION05163100000000000000)
"""
struct IndicatorLöhner{RealT <: Real, Variable, Cache} <: AbstractIndicator
    f_wave::RealT # TODO: Taal documentation
    variable::Variable
    cache::Cache
end

# this method is used when the indicator is constructed as for shock-capturing volume integrals
function IndicatorLöhner(equations::AbstractEquations, basis;
                         f_wave = 0.2, variable)
    cache = create_cache_indicator(IndicatorLöhner, equations, basis)
    return IndicatorLöhner{typeof(f_wave), typeof(variable), typeof(cache)}(f_wave,
                                                                            variable,
                                                                            cache)
end

# this method is used when the indicator is constructed as for AMR
function IndicatorLöhner(semi::AbstractSemidiscretization;
                         f_wave = 0.2, variable)
    cache = create_cache_indicator(IndicatorLöhner, semi)
    return IndicatorLöhner{typeof(f_wave), typeof(variable), typeof(cache)}(f_wave,
                                                                            variable,
                                                                            cache)
end

function Base.show(io::IO, indicator::IndicatorLöhner)
    @nospecialize indicator # reduce precompilation time

    print(io, "IndicatorLöhner(")
    print(io, "f_wave=", indicator.f_wave, ", variable=", indicator.variable, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", indicator::IndicatorLöhner)
    @nospecialize indicator # reduce precompilation time

    if get(io, :compact, false)
        show(io, indicator)
    else
        setup = [
            "indicator variable" => indicator.variable,
            "f_wave" => indicator.f_wave
        ]
        summary_box(io, "IndicatorLöhner", setup)
    end
end

"""
    IndicatorLoehner

Same as [`IndicatorLöhner`](@ref).
"""
const IndicatorLoehner = IndicatorLöhner

# dirty Löhner estimate, direction by direction, assuming constant nodes
@inline function local_löhner_estimate(um::Real, u0::Real, up::Real,
                                       löhner::IndicatorLöhner)
    num = abs(up - 2 * u0 + um)
    den = abs(up - u0) + abs(u0 - um) +
          löhner.f_wave * (abs(up) + 2 * abs(u0) + abs(um))
    return num / den
end

"""
    IndicatorMax(equations::AbstractEquations, basis; variable)
    IndicatorMax(semi::AbstractSemidiscretization; variable)

A simple indicator returning the maximum of `variable` in an element.
When constructed to be used for AMR, pass the `semi`. Pass the `equations`,
and `basis` if this indicator should be used for shock capturing.

If an AMR indicator depending not only on a solution variable but also the
space and time is desired, consider using [`IndicatorNodalFunction`](@ref)
instead.
"""
struct IndicatorMax{Variable, Cache <: NamedTuple} <: AbstractIndicator
    variable::Variable
    cache::Cache
end

# this method is used when the indicator is constructed as for shock-capturing volume integrals
function IndicatorMax(equations::AbstractEquations, basis;
                      variable)
    cache = create_cache_indicator(IndicatorMax, equations, basis)
    return IndicatorMax{typeof(variable), typeof(cache)}(variable, cache)
end

# this method is used when the indicator is constructed as for AMR
function IndicatorMax(semi::AbstractSemidiscretization;
                      variable)
    cache = create_cache_indicator(IndicatorMax, semi)
    return IndicatorMax{typeof(variable), typeof(cache)}(variable, cache)
end

function Base.show(io::IO, indicator::IndicatorMax)
    @nospecialize indicator # reduce precompilation time

    print(io, "IndicatorMax(")
    print(io, "variable=", indicator.variable, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", indicator::IndicatorMax)
    @nospecialize indicator # reduce precompilation time

    if get(io, :compact, false)
        show(io, indicator)
    else
        setup = [
            "indicator variable" => indicator.variable
        ]
        summary_box(io, "IndicatorMax", setup)
    end
end

@doc raw"""
    IndicatorEntropyChange(; maximum_entropy_increase::Real = 0.0)

This indicator checks the difference in mathematical [`entropy`](@ref) (``S``) due to the application
of a volume integral (VI) compared to the true/analytical entropy evolution
(without any dissipation inside the element).
In particular, the indicator computes
```math
\Delta S = \dot{S}_\mathrm{VI} - \dot{S}_\text{true} =
\int_{\Omega_m}
\frac{\partial S}{\partial \boldsymbol{u}} \cdot \dot{\boldsymbol u}_\mathrm{VI}
\mathrm{d} \Omega_m
-
\int_{\partial \Omega_m}
\boldsymbol{\psi} \cdot \hat{\boldsymbol{n}}
\mathrm{d} \partial \Omega_m
```
for the currently processed element/cell ``m``.
Here, ``\dot{\boldsymbol u}_\mathrm{VI}`` is the change in the DG right-hand-side due to the volume integral only.
``\dot{S}_\text{true}`` is the true entropy evolution, which can be computed from the
entropy potential ``\boldsymbol{\psi}`` (see also [`entropy_potential`](@ref)).

This is discussed in more detail in
- Chen, Shu (2017)
  "Entropy stable high order discontinuous Galerkin methods with suitable quadrature rules for hyperbolic conservation laws"
  [DOI: 10.1016/j.jcp.2017.05.025](https://doi.org/10.1016/j.jcp.2017.05.025)
- Lin, Chan (2024)
  "High order entropy stable discontinuous Galerkin spectral element methods through subcell limiting"
  [arXiv: 2306.12663](https://arxiv.org/abs/2306.12663)
  [DOI: 10.1016/j.jcp.2023.112677](https://doi.org/10.1016/j.jcp.2023.112677)

For ``\Delta S < \sigma \leq 0`` with ``\sigma`` being set to `maximum_entropy_increase`,
the e.g. [`VolumeIntegralWeakForm`](@ref) is more entropy-diffusive than the true entropy change
(which could be recovered with the [`VolumeIntegralFluxDifferencing`](@ref) and an
entropy-conservative flux such as [`flux_ranocha`](@ref), for instance).

If ``\sigma > 0`` is set, i.e., `maximum_entropy_increase > 0`, the indicator allows for
limited entropy increase, thereby allowing to use e.g. the cheaper weak-form volume integral
even in slightly entropy-producing situations to reduce computational cost.

Supposed to be used in conjunction with [`VolumeIntegralAdaptive`](@ref) which then selects
a volume integral for every cell/element ``m``.

The logic behind this indicator is similar to the "companion" scheme
approach proposed in Chapter 5 of

- Carpenter, Fisher, Nielsen, and Frankel (2014)
  "Entropy Stable Spectral Collocation Schemes for the Navier-Stokes Equations: Discontinuous Interfaces"
  [DOI: 10.1137/130932193](https://doi.org/10.1137/130932193)

Here, we thus equip e.g. the flux-differencing volume integral with a "companion" weak-form
volume integral.
However, usage of the entropy potential allows for comparison with the true entropy change.

!!! note
    This indicator is **not implemented as an AMR indicator**, i.e., it is **not
    possible** to employ this as the `indicator` in [`ControllerThreeLevel`](@ref),
    for instance.
"""
struct IndicatorEntropyChange{RealT <: Real} <:
       AbstractIndicator
    maximum_entropy_increase::RealT

    function IndicatorEntropyChange(; maximum_entropy_increase = 0.0)
        return new{typeof(maximum_entropy_increase)}(maximum_entropy_increase)
    end
end

function Base.show(io::IO, indicator::IndicatorEntropyChange)
    @nospecialize indicator # reduce precompilation time

    print(io, "IndicatorEntropyChange(")
    print(io, "maximum_entropy_increase=", indicator.maximum_entropy_increase, ")")

    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", indicator::IndicatorEntropyChange)
    @nospecialize indicator # reduce precompilation time

    if get(io, :compact, false)
        show(io, indicator)
    else
        setup = [
            "maximum_entropy_increase" => indicator.maximum_entropy_increase
        ]
        summary_box(io, "IndicatorEntropyChange", setup)
    end
end

"""
    IndicatorEntropyCorrection(equations::AbstractEquations, basis;
                               scaling=true)

Indicator used for entropy correction using subcell FV schemes, where the
blending is determined so that the volume integral entropy production is the
same or more than that of an entropy-conservative (EC) scheme.

This is intended to guide the convex blending of a `volume_integral_default`
(for example, [`VolumeIntegralWeakForm`](@ref)) and `volume_integral_stabilized`
(for example, [`VolumeIntegralPureLGLFiniteVolume`](@ref) with an entropy stable
finite volume flux).

The parameter `scaling ≥ 1` in [`IndicatorEntropyCorrection`](@ref) scales the DG-FV blending
parameter ``\\alpha``(see the [tutorial on shock-capturing](https://trixi-framework.github.io/TrixiDocumentation/stable/tutorials/shock_capturing/#Shock-capturing-with-flux-differencing))
by a constant, increasing the amount of the subcell FV added in (up to 1, i.e., pure subcell FV).
This can be used to add shock capturing-like behavior. Note though that ``\\alpha`` is computed
here from the entropy defect, **not** using [`IndicatorHennemannGassner`](@ref).

The use of `IndicatorEntropyCorrection` requires either
`entropy_potential(u, orientation, equations)` for TreeMesh, or
`entropy_potential(u, normal_direction, equations)` for other mesh types
to be defined.

"""
struct IndicatorEntropyCorrection{Cache, ScalingT} <: AbstractIndicator
    cache::Cache
    scaling::ScalingT # either Bool or Real
end

# this method is used when the indicator is constructed as for shock-capturing volume integrals
function IndicatorEntropyCorrection(equations::AbstractEquations,
                                    basis::LobattoLegendreBasis;
                                    scaling = true) # true = 1 in floating point multiplication
    cache = create_cache_indicator(IndicatorEntropyCorrection, equations, basis)
    return IndicatorEntropyCorrection{typeof(cache), typeof(scaling)}(cache, scaling)
end

# this method is used when the indicator is constructed as for
# shock-capturing volume integrals.
function create_cache_indicator(::Type{IndicatorEntropyCorrection},
                                equations::AbstractEquations{NDIMS, NVARS},
                                basis::LobattoLegendreBasis) where {NDIMS, NVARS}
    uEltype = real(basis)
    AT = Array{uEltype, NDIMS + 1}

    # container for elementwise volume integrals
    volume_integral_values_threaded = AT[AT(undef, NVARS,
                                            ntuple(_ -> nnodes(basis), NDIMS)...)
                                         for _ in 1:Threads.maxthreadid()]

    # stores the blending coefficients
    alpha = Vector{uEltype}()

    return (; alpha, volume_integral_values_threaded)
end

function Base.show(io::IO, indicator::IndicatorEntropyCorrection)
    @nospecialize indicator # reduce precompilation time
    print(io, "IndicatorEntropyCorrection")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", indicator::IndicatorEntropyCorrection)
    @nospecialize indicator # reduce precompilation time
    summary_box(io, "IndicatorEntropyCorrection")
    return nothing
end

"""
    IndicatorEntropyCorrectionShockCapturingCombined(; indicator_shock_capturing,
                                                       indicator_entropy_correction)

Indicator used for entropy correction using subcell FV schemes, where the blending
is taken to be the maximum between a blending determined by shock capturing
(`indicator_shock_capturing`) and a blending determined so that the volume integral
entropy production is the same or more than that of an EC scheme (`indicator_entropy_correction`).

This is intended to guide the convex blending of a `volume_integral_default` (for
example, [`VolumeIntegralWeakForm`](@ref)) and `volume_integral_stabilized` (for
example, [`VolumeIntegralPureLGLFiniteVolume`](@ref) with an entropy stable finite
volume flux).

The use of `IndicatorEntropyCorrectionShockCapturingCombined` requires either
`entropy_potential(u, orientation, equations)` for TreeMesh, or
`entropy_potential(u, normal_direction, equations)` for other mesh types
to be defined.
"""
struct IndicatorEntropyCorrectionShockCapturingCombined{IndicatorEC, IndicatorSC} <:
       AbstractIndicator
    indicator_entropy_correction::IndicatorEC
    indicator_shock_capturing::IndicatorSC
end

function IndicatorEntropyCorrectionShockCapturingCombined(; indicator_shock_capturing,
                                                          indicator_entropy_correction)
    return IndicatorEntropyCorrectionShockCapturingCombined(indicator_entropy_correction,
                                                            indicator_shock_capturing)
end

function Base.show(io::IO, indicator::IndicatorEntropyCorrectionShockCapturingCombined)
    @nospecialize indicator # reduce precompilation time
    print(io, "IndicatorEntropyCorrectionShockCapturingCombined(")
    print(io, indicator.indicator_entropy_correction)
    print(io, ", ")
    print(io, indicator.indicator_shock_capturing |> typeof |> nameof)
    print(io, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain",
                   indicator::IndicatorEntropyCorrectionShockCapturingCombined)
    @nospecialize indicator # reduce precompilation time

    if get(io, :compact, false)
        show(io, indicator)
    else
        setup = [
            "indicator EC" => indicator.indicator_entropy_correction,
            "indicator SC" => indicator.indicator_shock_capturing |> typeof |> nameof
        ]
        summary_box(io, "IndicatorEntropyCorrectionShockCapturingCombined", setup)
    end
    return nothing
end

"""
    IndicatorNodalFunction(f)

Create an AMR indicator from a solution, space and time dependent indicator function `f(u, x, t)`.
The function `f` is evaluated at the nodal points. The maximum of `f` over all nodes in each element is used as indicator for the element.
The function can be solution independent allowing for user-defined mesh refinement/coarsening varying in space and time, similar to the `refinement_patches` keyword for the [`TreeMesh`](@ref).

If the function `f` depends only on the solution, you can also use the [`IndicatorMax`](@ref) instead.
"""
struct IndicatorNodalFunction{F, Cache} <: AbstractIndicator
    indicator_function::F
    cache::Cache
end

# this method is used when the indicator is constructed as for AMR
function IndicatorNodalFunction(indicator_function, semi::AbstractSemidiscretization)
    cache = create_cache_indicator(IndicatorNodalFunction, semi)
    return IndicatorNodalFunction{typeof(indicator_function), typeof(cache)}(indicator_function,
                                                                             cache)
end

# this method is directly used when the indicator is constructed as for shock-capturing volume integrals
# and by the dimension-independent method called for AMR
function create_cache_indicator(::Type{IndicatorNodalFunction},
                                equations::AbstractEquations,
                                basis::LobattoLegendreBasis)
    uEltype = real(basis)
    alpha = Vector{uEltype}()

    return (; alpha)
end

function Base.show(io::IO, indicator::IndicatorNodalFunction)
    @nospecialize indicator # reduce precompilation time
    print(io, "IndicatorNodalFunction")
    print(io, indicator.indicator_function)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", indicator::IndicatorNodalFunction)
    @nospecialize indicator # reduce precompilation time
    if get(io, :compact, false)
        show(io, indicator)
    else
        setup = [
            "Indicator Function" => indicator.indicator_function
        ]
        summary_box(io, "IndicatorNodalFunction", setup)
    end
end

@doc raw"""
    IndicatorMultiresolution(semi::AbstractSemidiscretization;
                             variable = cons2cons, reference_values = 1)

AMR indicator based on the wavelet-free multiresolution analysis of
Gerhard, Müller, and Sikstel (2022), to be used with a [`ControllerMultiresolution`](@ref).

Consider a cell ``V_\lambda`` that has been refined, i.e., that consists of ``2^d`` children in ``d`` dimensions.
The *details* ``d_\lambda = u - P_\lambda u`` are the difference of
the solution ``u`` on the children and its
``L^2`` projection ``P_\lambda u`` to a single polynomial on ``V_\lambda``,
i.e., the information that is lost if the children are coarsened.
The indicator computes the scaled norm
```math
\max_i \frac{\| d_{\lambda, i} \|_{L^2(V_\lambda)}}{c_i \sqrt{|V_\lambda|}},
\qquad
c_i = \max \biggl( r_i, \biggl| \frac{1}{|\Omega|} \int_\Omega u_i \, \mathrm{d}x \biggr| \biggr),
```
where the maximum is taken over all variables ``u_i`` returned by the function `variable`,
and ``r_i`` are the corresponding `reference_values`.
For example, [`cons2cons`](@ref) returns all conserved variables and
[`density`](@ref) returns only a single variable.

The scaled norm decreases with order `polydeg + 1` under mesh refinement
where the solution is smooth and does not decrease at discontinuities.

The `reference_values` are the typical sizes of these variables.
They can be a single positive number, which is used for all variables, or
a collection of positive numbers, one for each variable.
The default of `1` is used by Gerhard, Müller, and Sikstel (2022) and
is suitable if all variables are of order one.
Otherwise, the `reference_values` should be adapted, e.g., to a freestream state.
If they are not known, use `reference_values = nothing` to set ``c_i`` to
the maximum absolute value of ``u_i`` in the domain.
Then, the scaled norm does not depend on the units of the variables.
However, the mesh is also refined to resolve variables that are small compared to their physically
relevant scale, e.g., a velocity component that would vanish without discretization errors.

The indicator value of an element is the scaled norm of the details of its parent cell.
Hence, it is the same for all elements with the same parent cell, and
it is zero for elements on refinement level 0 since they do not have a parent cell.

On curved meshes, the projection is performed in reference coordinates.
Hence, the details of a constant solution vanish also on curved elements.
The norm weights the contribution of each child by its volume.

!!! note
    This indicator is currently only implemented for [`DGSEM`](@ref) with
    [`LobattoLegendreBasis`](@ref) on one-dimensional [`TreeMesh`](@ref)es and
    two-dimensional [`P4estMesh`](@ref)es without MPI.

## References

- Gerhard, Müller, Sikstel (2022)
  "A Wavelet-Free Approach for Multiresolution-Based Grid Adaptation for Conservation Laws"
  [DOI: 10.1007/s42967-020-00101-6](https://doi.org/10.1007/s42967-020-00101-6)
- Gerhard (2017)
  "An adaptive multiresolution discontinuous Galerkin scheme for conservation laws"
  [DOI: 10.18154/RWTH-2017-06869](https://doi.org/10.18154/RWTH-2017-06869)
"""
struct IndicatorMultiresolution{Variable, ReferenceValues, Cache <: NamedTuple} <:
       AbstractIndicator
    variable::Variable
    reference_values::ReferenceValues
    cache::Cache
end

function IndicatorMultiresolution(semi::AbstractSemidiscretization;
                                  variable = cons2cons, reference_values = 1)
    if !isnothing(reference_values) && !all(>(0), reference_values)
        throw(ArgumentError("all `reference_values` must be positive (provided `reference_values = $reference_values`)"))
    end

    cache = create_cache_indicator(IndicatorMultiresolution, semi)
    return IndicatorMultiresolution{typeof(variable), typeof(reference_values),
                                    typeof(cache)}(variable, reference_values, cache)
end

# `IndicatorMultiresolution` considers all cells of the mesh that have been refined.
# Such a cell and its children (two in 1D, four in 2D) are called a *family* below.
# A child of a family is either an element or it has been refined itself, i.e.,
# it is the parent cell of another family.
function create_cache_indicator(::Type{IndicatorMultiresolution},
                                mesh::Union{TreeMesh{1}, P4estMeshSerial{2}},
                                equations::AbstractEquations, dg::DGSEM, cache)
    uEltype = real(dg)
    alpha = Vector{uEltype}()

    # Family that has the element as a child, zero for elements on level 0
    element_families = Vector{Int}()

    # Refinement level of the parent cell of the family
    family_levels = Vector{Int}()
    # Children in the order left, right in 1D and
    # lower left, lower right, upper left, upper right in 2D:
    # positive ids are elements, negative ids are families of children refined further
    family_children = Vector{NTuple{2^ndims(mesh), Int}}()
    # Family that has the parent cell of the family as a child, zero if there is none
    family_parents = Vector{Int}()
    # Volume of the parent cell
    family_volumes = Vector{uEltype}()

    # Scaled norm of the details
    detail_norms = Vector{uEltype}()

    # Element or family of each cell of a `TreeMesh` (unused for other meshes),
    # using the same convention as for `family_children`
    cell_to_id = Vector{Int}()

    adaptor = AdaptorL2(dg.basis)

    return (; alpha, element_families,
            family_levels, family_children, family_parents, family_volumes,
            detail_norms, cell_to_id, adaptor)
end

function create_cache_indicator(::Type{IndicatorMultiresolution},
                                mesh, equations::AbstractEquations, dg::DGSEM, cache)
    throw(ArgumentError("`IndicatorMultiresolution` is only implemented for one-dimensional `TreeMesh`es and two-dimensional `P4estMesh`es without MPI, got a $(ndims(mesh))D `$(nameof(typeof(mesh)))`$(mpi_isparallel() ? " with MPI" : "")"))
end

# Determine all families of the mesh.
# A family is always stored after the families of its children.
function init_families!(indicator_cache, mesh, dg, cache)
    @unpack element_families, family_levels,
    family_children, family_parents = indicator_cache
    resize!(element_families, nelements(dg, cache))
    fill!(element_families, 0)
    empty!(family_levels)
    empty!(family_children)
    empty!(family_parents)

    # This is dispatched by the mesh type since it depends on the way cells are stored
    add_families!(indicator_cache, mesh, dg, cache)

    return nothing
end

# Add a new family consisting of a parent cell on `level` and its `children`.
# Return the index of this family.
function add_family!(indicator_cache, level, children)
    @unpack element_families, family_levels,
    family_children, family_parents = indicator_cache

    push!(family_levels, level)
    push!(family_children, children)
    # Zero until the parent cell becomes a child of the next coarser family
    push!(family_parents, 0)
    family = length(family_levels)

    # Tell the children which family they belong to
    for child in children
        if child > 0 # element
            element_families[child] = family
        else # refined cell, i.e., the parent cell of the family `-child`
            family_parents[-child] = family
        end
    end

    return family
end

function (indicator_mr::IndicatorMultiresolution)(u, mesh, equations, dg::DGSEM, cache;
                                                  kwargs...)
    @unpack alpha, element_families, family_levels,
    family_volumes, detail_norms = indicator_mr.cache

    init_families!(indicator_mr.cache, mesh, dg, cache)
    n_families = length(family_levels)
    resize!(family_volumes, n_families)
    resize!(detail_norms, n_families)

    # Consider the details relative to the typical size of the variables
    scaling = calc_scaling(indicator_mr, u, mesh, equations, dg, cache)

    # Storage for the solution projected to the parent cells of all families.
    # The projections are computed family by family in `calc_details!`.
    n_variables = length(scaling)
    n_nodes = ntuple(_ -> nnodes(dg), Val(ndims(mesh)))
    u_projected = Array{eltype(u)}(undef, n_variables, n_nodes..., n_families)

    # Thread-local storage for the solution on the children of a family and two temporary
    # arrays for the projections
    storage_threaded = [(Array{eltype(u)}(undef, n_variables, n_nodes...,
                                          2^ndims(mesh)),
                         Array{eltype(u)}(undef, n_variables, n_nodes...),
                         Array{eltype(u)}(undef, n_variables, n_nodes...))
                        for _ in 1:Threads.maxthreadid()]

    # Go from the finest to the coarsest level since we need the projected solution on the
    # children of a family. All families on the same level are independent of each other.
    for level in maximum(family_levels, init = -1):-1:0
        families = findall(==(level), family_levels)
        @threaded for i in eachindex(families)
            calc_details!(indicator_mr, u_projected, storage_threaded, families[i], u,
                          scaling, mesh, equations, dg, cache)
        end
    end

    resize!(alpha, nelements(dg, cache))
    for element in eachelement(dg, cache)
        family = element_families[element]
        alpha[element] = family > 0 ? detail_norms[family] : zero(eltype(alpha))
    end

    return alpha
end

# Get the typical size of all variables returned by the function `variable`
function calc_scaling(indicator_mr, u, mesh, equations, dg, cache)
    @unpack variable, reference_values = indicator_mr
    RealT = real(dg)

    # Use the mean values if they are larger than the reference values
    if !isnothing(reference_values)
        u_mean = integrate(variable, u, mesh, equations, dg, cache; normalize = true)
        return max.(RealT.(reference_values), abs.(u_mean))
    end

    # Without reference values, use the maximum absolute values in the domain
    nodes = CartesianIndices(ntuple(_ -> nnodes(dg), Val(ndims(mesh))))
    u_max = zero(variable(get_node_vars(u, equations, dg, Tuple(first(nodes))..., 1),
                          equations))
    for element in eachelement(dg, cache)
        for node in nodes
            u_node = variable(get_node_vars(u, equations, dg, Tuple(node)..., element),
                              equations)
            u_max = max.(u_max, abs.(u_node))
        end
    end

    # A variable can vanish up to rounding errors,
    # which must not be interpreted as significant details.
    # Thus, use a lower bound that is small compared to the other variables.
    lower_bound = max(sqrt(eps(RealT)) * maximum(u_max), floatmin(RealT))
    return max.(u_max, lower_bound)
end

function Base.show(io::IO, indicator::IndicatorMultiresolution)
    @nospecialize indicator # reduce precompilation time

    print(io, "IndicatorMultiresolution(")
    print(io, "variable=", indicator.variable)
    print(io, ", reference_values=", indicator.reference_values, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", indicator::IndicatorMultiresolution)
    @nospecialize indicator # reduce precompilation time

    if get(io, :compact, false)
        show(io, indicator)
    else
        reference_values = isnothing(indicator.reference_values) ?
                           "maximum absolute values" : indicator.reference_values
        setup = [
            "indicator variable" => indicator.variable,
            "reference values" => reference_values
        ]
        summary_box(io, "IndicatorMultiresolution", setup)
    end
end
end # @muladd
