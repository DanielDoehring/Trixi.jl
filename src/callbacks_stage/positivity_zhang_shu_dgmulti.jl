# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# For `DGMultiSBP` solvers, the solution nodes are the volume quadrature nodes with
# positive quadrature weights, and the face quadrature nodes are a subset of them
# (`rd.Fmask`). Thus, the cell average is a convex combination of the nodal values, and
# the fluxes are evaluated only at solution nodes, so limiting the nodal values enforces
# the bounds at all points relevant for the scheme.
# Since the nodes of `DGMulti` solvers are indexed linearly, one method covers all
# spatial dimensions.
function limiter_zhang_shu!(u, threshold::Real, variable,
                            mesh::DGMultiMesh, equations, dg::DGMultiSBP, cache)
    @threaded for element in eachelement(mesh, dg, cache)
        # determine minimum value
        value_min = typemax(eltype(eltype(u)))
        for i in each_quad_node(mesh, dg, cache)
            value_min = min(value_min, variable(u[i, element], equations))
        end

        # detect if limiting is necessary
        value_min < threshold || continue

        u_mean = compute_u_mean(u, element, mesh, equations, dg, cache)

        # We compute the value directly with the mean values, as we assume that
        # Jensen's inequality holds (e.g. pressure for compressible Euler equations).
        value_mean = variable(u_mean, equations)
        theta = (value_mean - threshold) / (value_mean - value_min)

        # This avoids the issue when `value_mean` is slightly smaller than `threshold`
        # (e.g., due to finite precision effects in PositivityPreservingLimiterLiuZhang),
        # which results in invalid theta values smaller than 0. Note that min(1, theta)
        # is not necessary since we are only enforcing lower bounds.
        theta = max(0, theta)

        for i in each_quad_node(mesh, dg, cache)
            u[i, element] = theta * u[i, element] + (1 - theta) * u_mean
        end
    end

    return nothing
end

# For `Polynomial` approximation types (including `GaussSBP`) and tensor-product wedges, the
# solution nodes are in general neither volume nor face quadrature nodes. Thus, the bounds
# are enforced at
# - the volume quadrature nodes, whose weighted mean is the cell average,
# - the face quadrature nodes, and
# - the solution nodes, which are used, e.g., to compute the CFL time step.
# The solution is scaled around the cell average, which scales the values at all of these
# nodes in the same way since the interpolation operators are linear and exact for constants.
#
# Flux differencing solvers use entropy-projected values computed from the (limited) values
# at the volume quadrature nodes. The bounds do not carry over to the entropy-projected
# values.
function limiter_zhang_shu!(u, threshold::Real, variable,
                            mesh::DGMultiMesh, equations,
                            dg::DGMulti{NDIMS, ElemType,
                                        <:Union{Polynomial, TensorProductWedge}},
                            cache) where {NDIMS, ElemType}
    rd = dg.basis
    # These buffers are recomputed whenever the right-hand side is evaluated
    (; u_values, u_face_values) = cache.solution_container
    apply_to_each_field(mul_by!(rd.Vq), u_values, u)
    apply_to_each_field(mul_by!(rd.Vf), u_face_values, u)

    @threaded for element in eachelement(mesh, dg, cache)
        # determine minimum value
        value_min = min(minimum_value(variable, u_values, element, equations),
                        minimum_value(variable, u_face_values, element, equations),
                        minimum_value(variable, u, element, equations))

        # detect if limiting is necessary
        value_min < threshold || continue

        u_mean = compute_quadrature_mean(u_values, element, mesh, dg, cache)

        # We compute the value directly with the mean values, as we assume that
        # Jensen's inequality holds (e.g. pressure for compressible Euler equations).
        value_mean = variable(u_mean, equations)
        theta = (value_mean - threshold) / (value_mean - value_min)

        # As for `DGMultiSBP`, avoid invalid values if `value_mean` is slightly smaller
        # than `threshold`
        theta = max(0, theta)

        for i in axes(u, 1)
            u[i, element] = theta * u[i, element] + (1 - theta) * u_mean
        end
    end

    return nothing
end

# Minimum of `variable` over all values of `element`, which are stored in a column of `u`
@inline function minimum_value(variable, u, element, equations)
    value_min = typemax(eltype(eltype(u)))
    for i in axes(u, 1)
        value_min = min(value_min, variable(u[i, element], equations))
    end
    return value_min
end
end # @muladd
