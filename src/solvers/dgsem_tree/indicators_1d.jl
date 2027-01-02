# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# this method is directly used when the indicator is constructed as for shock-capturing volume integrals
# and by the dimension-independent method called for AMR
function create_cache_indicator(::Type{IndicatorHennemannGassner},
                                equations::AbstractEquations{1},
                                basis::LobattoLegendreBasis)
    uEltype = real(basis)
    alpha = Vector{uEltype}()
    alpha_tmp = similar(alpha)

    MVec = MVector{nnodes(basis), uEltype}

    indicator_threaded = MVec[MVec(undef) for _ in 1:Threads.maxthreadid()]
    modal_threaded = MVec[MVec(undef) for _ in 1:Threads.maxthreadid()]

    return (; alpha, alpha_tmp, indicator_threaded, modal_threaded)
end

# Check whether the thread-local storage of `indicator_hg` has the axes we assume in
# `calc_indicator_hennemann_gassner!`. The size of this storage is determined by the
# basis passed when constructing the indicator, which may differ from the one of `dg`.
function check_axes_indicator_hennemann_gassner(indicator_hg,
                                                mesh::AbstractTensorProductMesh{1},
                                                dg)
    @unpack indicator_threaded, modal_threaded = indicator_hg.cache
    expected_axes = (eachnode(dg),)
    check_axes_threaded(indicator_threaded, expected_axes)
    check_axes_threaded(modal_threaded, expected_axes)
    return nothing
end

# Use this function barrier and unpack inside to avoid passing closures to Polyester.jl
# with @batch (@threaded).
# Otherwise, @threaded does not work here with Julia ARM on macOS.
# See https://github.com/JuliaSIMD/Polyester.jl/issues/88.
#
# The caller checks the axes of `u` and of the thread-local storage and resizes `alpha`
# to the number of elements. Thus, this kernel accesses `u` and `alpha` with
# `@inbounds`. The thread-local storage has a static size, so the compiler proves that
# the accesses to it are in bounds. Annotating these accesses with `@inbounds` as well,
# e.g., via `Base.@propagate_inbounds`, can make the threaded loop calling this kernel
# slower.
@inline function calc_indicator_hennemann_gassner!(indicator_hg, threshold, parameter_s,
                                                   u, element,
                                                   mesh::AbstractTensorProductMesh{1},
                                                   equations, dg, cache)
    @unpack alpha_max, alpha_min, alpha_smooth, variable = indicator_hg
    @unpack alpha, alpha_tmp, indicator_threaded, modal_threaded = indicator_hg.cache

    indicator = indicator_threaded[Threads.threadid()]
    modal = modal_threaded[Threads.threadid()]

    # Calculate indicator variables at Gauss-Lobatto nodes
    for i in eachnode(dg)
        u_local = @inbounds get_node_vars(u, equations, dg, i, element)
        indicator[i] = indicator_hg.variable(u_local, equations)
    end

    # Convert to modal representation
    multiply_scalar_dimensionwise!(modal, dg.basis.inverse_vandermonde_legendre,
                                   indicator)

    # Calculate total energies without two highest, without highest, and for all modes
    total_energy_clip2 = zero(eltype(modal))
    for i in 1:(nnodes(dg) - 2)
        total_energy_clip2 += modal[i]^2
    end
    total_energy_clip1 = total_energy_clip2 + modal[nnodes(dg) - 1]^2
    total_energy = total_energy_clip1 + modal[nnodes(dg)]^2

    # Calculate energy in higher modes
    if !(iszero(total_energy))
        energy_frac_1 = (total_energy - total_energy_clip1) / total_energy
    else
        energy_frac_1 = zero(total_energy)
    end
    if !(iszero(total_energy_clip1))
        energy_frac_2 = (total_energy_clip1 - total_energy_clip2) / total_energy_clip1
    else
        energy_frac_2 = zero(total_energy_clip1)
    end
    energy = max(energy_frac_1, energy_frac_2)

    alpha_element = 1 / (1 + exp(-parameter_s / threshold * (energy - threshold)))

    # Take care of the case close to pure DG
    if alpha_element < alpha_min
        alpha_element = zero(alpha_element)
    end

    # Take care of the case close to pure FV
    if alpha_element > 1 - alpha_min
        alpha_element = one(alpha_element)
    end

    # Clip the maximum amount of FV allowed
    @inbounds alpha[element] = min(alpha_max, alpha_element)
    return nothing
end

# Diffuse alpha values by setting each alpha to at least 50% of neighboring elements' alpha
function apply_smoothing!(mesh::TreeMesh{1}, alpha, alpha_tmp, dg, cache)
    # Copy alpha values such that smoothing is independent of the element access order
    alpha_tmp .= alpha

    @unpack neighbor_ids = cache.interfaces
    # Explicit bounds check, which allows us to assume inbounds access below.
    # The neighbor ids are element ids taken from the mesh connectivity.
    @boundscheck begin
        check_axes(alpha, (eachelement(dg, cache),))
        check_axes(alpha_tmp, (eachelement(dg, cache),))
        check_axes(neighbor_ids, (Base.OneTo(2), eachinterface(dg, cache)))
    end

    # Loop over interfaces
    @inbounds for interface in eachinterface(dg, cache)
        # Get neighboring element ids
        left = neighbor_ids[1, interface]
        right = neighbor_ids[2, interface]

        # Apply smoothing
        alpha[left] = max(alpha_tmp[left], 0.5f0 * alpha_tmp[right], alpha[left])
        alpha[right] = max(alpha_tmp[right], 0.5f0 * alpha_tmp[left], alpha[right])
    end

    return nothing
end

# this method is directly used when the indicator is constructed as for shock-capturing volume integrals
# and by the dimension-independent method called for AMR
function create_cache_indicator(::Union{Type{IndicatorLöhner}, Type{IndicatorMax}},
                                equations::AbstractEquations{1},
                                basis::LobattoLegendreBasis)
    uEltype = real(basis)
    alpha = Vector{uEltype}()

    MVec = MVector{nnodes(basis), uEltype}

    indicator_threaded = MVec[MVec(undef) for _ in 1:Threads.maxthreadid()]

    return (; alpha, indicator_threaded)
end

function (löhner::IndicatorLöhner)(u::AbstractArray{<:Any, 3},
                                   mesh, equations, dg::DGSEM, cache;
                                   kwargs...)
    @assert nnodes(dg)>=3 "IndicatorLöhner only works for nnodes >= 3 (polydeg > 1)"
    @unpack alpha, indicator_threaded = löhner.cache
    @unpack variable = löhner
    resize!(alpha, nelements(dg, cache))

    @threaded for element in eachelement(dg, cache)
        indicator = indicator_threaded[Threads.threadid()]

        # Calculate indicator variables at Gauss-Lobatto nodes
        for i in eachnode(dg)
            u_local = get_node_vars(u, equations, dg, i, element)
            indicator[i] = variable(u_local, equations)
        end

        estimate = zero(real(dg))
        for i in 2:(nnodes(dg) - 1)
            # x direction
            u0 = indicator[i]
            up = indicator[i + 1]
            um = indicator[i - 1]
            estimate = max(estimate, local_löhner_estimate(um, u0, up, löhner))
        end

        # use the maximum as DG element indicator
        alpha[element] = estimate
    end

    return alpha
end

function (indicator_max::IndicatorMax)(u::AbstractArray{<:Any, 3},
                                       mesh, equations, dg::DGSEM, cache;
                                       kwargs...)
    @unpack alpha, indicator_threaded = indicator_max.cache
    resize!(alpha, nelements(dg, cache))
    indicator_variable = indicator_max.variable

    # Explicit bounds check, which allows us to assume inbounds access to `u` below.
    # `maximum(indicator)` reads all entries of the thread-local storage, so its axes
    # must match the nodes of `dg`.
    @boundscheck begin
        check_axes(u, mesh, equations, dg, cache)
        check_axes_threaded(indicator_threaded, (eachnode(dg),))
    end

    # The thread-local storage has a static size, so the compiler proves that the
    # accesses to it are in bounds. Thus, only the accesses to `u` and `alpha` use
    # `@inbounds`.
    @threaded for element in eachelement(dg, cache)
        indicator = indicator_threaded[Threads.threadid()]

        # Calculate indicator variables at Gauss-Lobatto nodes
        for i in eachnode(dg)
            u_local = @inbounds get_node_vars(u, equations, dg, i, element)
            indicator[i] = indicator_variable(u_local, equations)
        end

        @inbounds alpha[element] = maximum(indicator)
    end

    return alpha
end

function (indicator::IndicatorNodalFunction)(u::AbstractArray{<:Any, 3},
                                             mesh, equations, dg::DGSEM, cache;
                                             t, kwargs...)
    node_coordinates = cache.elements.node_coordinates
    @unpack alpha = indicator.cache
    resize!(alpha, nelements(dg, cache))
    # Extract function to local variable to avoid capturing `indicator` in the threaded loop
    indicator_function = indicator.indicator_function

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u, mesh, equations, dg, cache)
        check_axes(cache.elements, equations, dg, cache)
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            estimate = typemin(eltype(alpha))
            for i in eachnode(dg)
                u_nodal = get_node_vars(u, equations, dg, i, element)
                x_nodal = get_node_coords(node_coordinates, equations, dg,
                                          i, element)
                estimate = max(estimate, indicator_function(u_nodal, x_nodal, t))
            end
            alpha[element] = estimate
        end
    end

    return alpha
end

function add_families!(indicator_cache, mesh::TreeMesh{1}, dg, cache)
    @unpack cell_to_id = indicator_cache
    @unpack tree = mesh

    # The cells of the tree without children are the elements
    resize!(cell_to_id, length(tree))
    for element in eachelement(dg, cache)
        cell_to_id[cache.elements.cell_ids[element]] = element
    end

    # All other cells have been refined, i.e., they are the parent cells of the families.
    # The tree stores each cell before its children.
    # Thus, we go backwards to process the children of a cell before the cell itself.
    for cell in length(tree):-1:1
        is_leaf(tree, cell) && continue

        children = (cell_to_id[tree.child_ids[1, cell]],
                    cell_to_id[tree.child_ids[2, cell]])
        family = add_family!(indicator_cache, tree.levels[cell], children)
        # Minus sign since the cell is refined
        cell_to_id[cell] = -family
    end

    return nothing
end

# Project the solution from the children to the parent cell of a `family` and compute the
# scaled norm of the details, i.e., of the difference on the children
@inline function calc_details!(indicator_mr, u_projected, storage_threaded, family, u,
                               scaling, mesh::TreeMesh{1}, equations, dg, cache)
    @unpack variable = indicator_mr
    @unpack family_levels, family_children, family_volumes,
    detail_norms, adaptor = indicator_mr.cache
    @unpack weights = dg.basis

    u_children, u_proj, _ = storage_threaded[Threads.threadid()]
    u_parent = view(u_projected, :, :, family)
    children = family_children[family]

    # Get the solution on both children
    for child in 1:2
        id = children[child]
        for i in eachnode(dg)
            if id > 0 # not refined further
                u_node = variable(get_node_vars(u, equations, dg, i, id), equations)
                for v in axes(u_children, 1)
                    u_children[v, i, child] = u_node[v]
                end
            else # refined further, projected solution is available
                for v in axes(u_children, 1)
                    u_children[v, i, child] = u_projected[v, i, -id]
                end
            end
        end
    end

    # Project the solution to the parent cell.
    # The matrices of the `adaptor` represent the exact L2 projection.
    # Thus, the details vanish if the solution on the children is a
    # single polynomial of degree `polydeg(dg)` on the parent cell.
    multiply_dimensionwise!(u_parent,
                            adaptor.reverse_lower, view(u_children, :, :, 1),
                            adaptor.reverse_upper, view(u_children, :, :, 2))

    # Subtract the projected solution to get the details on the children.
    # The solution on the children is in the space `S_{l+1}` of the finer level
    # and its projection is in the space `S_l` of the parent level.
    # Thus, the difference is the projection to the orthogonal complement `W_l`
    # with `S_{l+1} = S_l + W_l`, and no (multiwavelet) basis of `W_l` is required.
    forward = (adaptor.forward_lower, adaptor.forward_upper)
    for child in 1:2
        # Interpolate the projected solution to the nodes of the child.
        # This is exact since it is a polynomial on the parent cell.
        multiply_dimensionwise!(u_proj, forward[child], u_parent)
        for i in eachnode(dg), v in axes(u_children, 1)
            # This computes the details in-place via subtraction of the projection
            u_children[v, i, child] -= u_proj[v, i]
        end
    end

    # Compute the L2 norm divided by the square root of the volume of the parent cell.
    # The Jacobian of both children is 1/4 of this volume => sqrt(1/4) = 1/2.
    detail_norm = zero(eltype(detail_norms))
    for v in axes(u_children, 1)
        detail_squared = zero(eltype(u_children))
        for child in 1:2, i in eachnode(dg)
            detail_squared += weights[i] * u_children[v, i, child]^2
        end
        detail_norm = max(detail_norm, sqrt(detail_squared) / (2 * scaling[v]))
    end

    family_volumes[family] = length_at_level(mesh.tree, family_levels[family])
    detail_norms[family] = detail_norm

    return nothing
end
end # @muladd
