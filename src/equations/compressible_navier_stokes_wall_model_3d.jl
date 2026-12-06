# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# In the `Gradient` stage, the wall model is a slip wall, see `Slip`.
@inline function (boundary_condition::BoundaryConditionNavierStokesWall{<:WallModel,
                                                                        <:Adiabatic})(flux_inner,
                                                                                      u_inner,
                                                                                      normal::AbstractVector,
                                                                                      x,
                                                                                      t,
                                                                                      operator_type::Gradient,
                                                                                      equations::CompressibleNavierStokesDiffusion3D)
    boundary_condition_slip = BoundaryConditionNavierStokesWall(Slip(),
                                                                boundary_condition.boundary_condition_heat_flux)
    return boundary_condition_slip(flux_inner, u_inner, normal, x, t,
                                   operator_type, equations)
end

# Density and velocity from the transformed variables, see `gradient_variable_transformation`
@inline function density_velocity_wall_model(u_transformed,
                                             equations::CompressibleNavierStokesDiffusion3D{GradientVariablesPrimitive})
    rho, v1, v2, v3, _ = u_transformed
    return rho, v1, v2, v3
end

@inline function density_velocity_wall_model(w,
                                             equations::CompressibleNavierStokesDiffusion3D{GradientVariablesEntropy})
    rho = entropy2cons(w, equations)[1]
    v1, v2, v3, _ = entropy2velocity_temperature(w, equations)
    return rho, v1, v2, v3
end

# Normal parabolic flux of the wall model at the wall node `x` with the outward-pointing
# `normal_direction`, which need not be a unit vector. `u_input` are the transformed
# variables at the input point with the distance `wall_distance` from the wall.
@inline function boundary_flux_wall_model(flux_inner, u_input, wall_distance,
                                          normal_direction::AbstractVector, x, t,
                                          boundary_condition::BoundaryConditionNavierStokesWall{<:WallModel,
                                                                                                <:Adiabatic},
                                          equations::CompressibleNavierStokesDiffusion3D)
    rho, v1, v2, v3 = density_velocity_wall_model(u_input, equations)

    norm_ = norm(normal_direction)
    normal_1 = normal_direction[1] / norm_
    normal_2 = normal_direction[2] / norm_
    normal_3 = normal_direction[3] / norm_

    # Velocity parallel to the wall at the input point
    v_normal = v1 * normal_1 + v2 * normal_2 + v3 * normal_3
    v1_parallel = v1 - v_normal * normal_1
    v2_parallel = v2 - v_normal * normal_2
    v3_parallel = v3 - v_normal * normal_3
    v_parallel = sqrt(v1_parallel^2 + v2_parallel^2 + v3_parallel^2)

    # Wall shear stress from the law of the wall
    (; law) = boundary_condition.boundary_condition_velocity
    nu = dynamic_viscosity(u_input, equations) / rho
    u_tau = friction_velocity(v_parallel, wall_distance, nu, law)
    tau_wall = rho * u_tau^2

    # The wall shear stress acts against the velocity parallel to the wall and the normal
    # viscous stress vanishes as for `Slip`. Like `flux_inner`, the flux is scaled by
    # `norm(normal_direction)`.
    factor = v_parallel > 0 ? -tau_wall * norm_ / v_parallel : zero(tau_wall)

    # The wall is at rest, so the normal energy flux is the normal heat flux.
    (; boundary_value_normal_flux_function) = boundary_condition.boundary_condition_heat_flux
    normal_heat_flux = boundary_value_normal_flux_function(x, t, equations) * norm_

    return SVector(flux_inner[1], factor * v1_parallel, factor * v2_parallel,
                   factor * v3_parallel, normal_heat_flux)
end

# Direction of the face of an element opposite to the face `direction`
@inline opposite_direction(direction) = direction + (isodd(direction) ? 1 : -1)

# Number of faces of each element, i.e., 6 for the hexahedral elements of a
# `P4estMesh{3}` independent of the polynomial degree and the mapping of the elements
@inline n_faces(mesh::P4estMesh) = 2 * ndims(mesh)

# Linear index of the face `direction` (see `indices2direction`) of `element` in
# `face_to_interface`
@inline function face_index(direction, element, mesh::P4estMesh)
    return direction + n_faces(mesh) * (element - 1)
end

# Map the faces of the elements of a `P4estMesh{3}` to the conforming interfaces, i.e.,
# `face_to_interface[face_index(direction, element, mesh)]` is `interface` if `element` is
# the primary element (side 1) of `interface` and `-interface` if it is the secondary
# element. Faces at boundaries, mortars, and MPI interfaces are mapped to zero.
function update_face_to_interface!(face_to_interface, mesh::P4estMesh{3}, dg::DG, cache)
    (; interfaces) = cache
    resize!(face_to_interface, n_faces(mesh) * nelements(dg, cache))
    fill!(face_to_interface, 0)

    @threaded for interface in eachinterface(dg, cache)
        for side in 1:2
            element = interfaces.neighbor_ids[side, interface]
            direction = indices2direction(interfaces.node_indices[side, interface])
            face = face_index(direction, element, mesh)
            face_to_interface[face] = side == 1 ? interface : -interface
        end
    end

    return face_to_interface
end

# Index of the node of an element in one coordinate direction for the surface node `(i, j)`
# of a face with the node index `index` in this direction. This is the result of the
# "delayed indexing" with `index_to_start_step_3d` in the loops over surface nodes.
@inline function element_node_index_3d(index::NodeIndex.T, i, j, n_nodes)
    if index === NodeIndex.Begin
        return 1
    elseif index === NodeIndex.End
        return n_nodes
    elseif index === NodeIndex.IForward
        return i
    elseif index === NodeIndex.IBackward
        return n_nodes + 1 - i
    elseif index === NodeIndex.JForward
        return j
    else # if index === NodeIndex.JBackward
        return n_nodes + 1 - j
    end
end

@inline function element_node_indices_3d(node_indices::NTuple{3, NodeIndex.T}, i, j,
                                         n_nodes)
    return (element_node_index_3d(node_indices[1], i, j, n_nodes),
            element_node_index_3d(node_indices[2], i, j, n_nodes),
            element_node_index_3d(node_indices[3], i, j, n_nodes))
end

# Surface node `(i, j)` of a face with the `node_indices` of an element for the node
# `element_indices` of this element at this face, i.e., the inverse of
# `element_node_indices_3d`
@inline function surface_node_indices_3d(node_indices::NTuple{3, NodeIndex.T},
                                         element_indices, n_nodes)
    i = j = 1
    for d in 1:3
        index = node_indices[d]
        if index === NodeIndex.IForward
            i = element_indices[d]
        elseif index === NodeIndex.IBackward
            i = n_nodes + 1 - element_indices[d]
        elseif index === NodeIndex.JForward
            j = element_indices[d]
        elseif index === NodeIndex.JBackward
            j = n_nodes + 1 - element_indices[d]
        end
    end
    return i, j
end

# The input points of `WallModel` are the nodes of the face of the wall element opposite to
# the wall. The following functions return the element containing the input points as well
# as the `node_indices` of this face in the wall element (`node_indices_own`) and in the
# element containing the input points (`node_indices_input`), see `calc_boundary_flux!`.

# `input_element = 1`: The input points are nodes of the wall element itself. The face
# opposite to the wall has the `node_indices` of the wall face with `Begin` and `End`
# swapped.
@inline function input_first_element_3d(element, node_indices::NTuple{3, NodeIndex.T})
    node_indices_opposite = map(node_indices) do index
        if index === NodeIndex.Begin
            return NodeIndex.End
        elseif index === NodeIndex.End
            return NodeIndex.Begin
        else
            return index
        end
    end

    return element, node_indices_opposite, node_indices_opposite
end

# `input_element = 2`: The input points are nodes of the second element off the wall, i.e.,
# of the neighbor across the conforming interface at the face opposite to the wall
@inline function input_second_element_3d(element, direction_index, face_to_interface,
                                         interfaces, mesh::P4estMesh{3})
    face = face_index(opposite_direction(direction_index), element, mesh)
    interface = abs(face_to_interface[face])
    side = face_to_interface[face] > 0 ? 1 : 2
    neighbor = interfaces.neighbor_ids[3 - side, interface]
    node_indices_own = interfaces.node_indices[side, interface]
    node_indices_neighbor = interfaces.node_indices[3 - side, interface]

    return neighbor, node_indices_own, node_indices_neighbor
end

# Specialized `Divergence` stage of the wall model, which needs the solution away from the
# wall, see `WallModel`. The general method is in `solvers/dgsem_p4est/dg_3d_parabolic.jl`.
function calc_boundary_flux!(cache, u_transformed, t,
                             boundary_condition_parabolic::BoundaryConditionNavierStokesWall{<:WallModel},
                             boundary_condition_indices,
                             operator_type::Divergence, mesh::P4estMesh{3},
                             equations_parabolic::CompressibleNavierStokesDiffusion3D,
                             surface_integral, dg::DG)
    (; boundaries, interfaces) = cache
    (; node_coordinates, surface_flux_values, contravariant_vectors) = cache.elements
    (; face_to_interface, input_element) = boundary_condition_parabolic.boundary_condition_velocity
    n_nodes = nnodes(dg)

    if input_element == 2
        update_face_to_interface!(face_to_interface, mesh, dg, cache)

        # Check before the threaded loop that each wall element has a conforming neighbor
        # across its face opposite to the wall to throw an error with a helpful message
        for boundary_index in boundary_condition_indices
            element = boundaries.neighbor_ids[boundary_index]
            direction_index = indices2direction(boundaries.node_indices[boundary_index])
            face = face_index(opposite_direction(direction_index), element, mesh)
            if iszero(face_to_interface[face])
                error("`WallModel` with `input_element = 2` requires a conforming " *
                      "neighbor on the same MPI rank across the face of each wall " *
                      "element opposite to the wall, but element $element has a " *
                      "mortar, an MPI interface, or a boundary there. " *
                      "Use `input_element = 1` instead.")
            end
        end
    end

    @threaded for local_index in eachindex(boundary_condition_indices)
        # Use the local index to get the global boundary index from the pre-sorted list
        boundary_index = boundary_condition_indices[local_index]

        # Get information on the adjacent element, compute the surface fluxes,
        # and store them
        element = boundaries.neighbor_ids[boundary_index]
        node_indices = boundaries.node_indices[boundary_index]
        direction_index = indices2direction(node_indices)
        # Coordinate direction normal to the wall, see `indices2direction`
        normal_dimension = (direction_index + 1) >> 1

        # Element containing the input points and the indexing of the face of the wall
        # element opposite to the wall in the wall element and in this input element
        if input_element == 2
            element_input, node_indices_own, node_indices_input = input_second_element_3d(element,
                                                                                          direction_index,
                                                                                          face_to_interface,
                                                                                          interfaces,
                                                                                          mesh)
        else
            element_input, node_indices_own, node_indices_input = input_first_element_3d(element,
                                                                                         node_indices)
        end

        for j in eachnode(dg), i in eachnode(dg)
            # Extract the parabolic flux dotted with the outward normal direction,
            # see `prolong2boundaries!`
            flux_inner = get_node_vars(boundaries.u, equations_parabolic, dg,
                                       i, j, boundary_index)

            # Node of the wall element at the wall
            i_node, j_node, k_node = element_node_indices_3d(node_indices, i, j,
                                                             n_nodes)

            # The input point is the node of the wall element at its face opposite to
            # the wall with the same tangential indices as the wall node
            indices_input = (i_node, j_node, k_node)
            indices_input = Base.setindex(indices_input,
                                          n_nodes + 1 - indices_input[normal_dimension],
                                          normal_dimension)
            # The same point as node of the input element
            i_surface, j_surface = surface_node_indices_3d(node_indices_own,
                                                           indices_input,
                                                           n_nodes)
            indices_element_input = element_node_indices_3d(node_indices_input,
                                                            i_surface, j_surface,
                                                            n_nodes)
            u_input = get_node_vars(u_transformed, equations_parabolic, dg,
                                    indices_element_input..., element_input)

            # Outward-pointing normal direction (not normalized)
            normal_direction = get_normal_direction(direction_index,
                                                    contravariant_vectors,
                                                    i_node, j_node, k_node, element)

            # Coordinates at the wall node and the distance of the input point to the wall
            x = get_node_coords(node_coordinates, equations_parabolic, dg,
                                i_node, j_node, k_node, element)
            x_input = get_node_coords(node_coordinates, equations_parabolic, dg,
                                      indices_input..., element)
            wall_distance = -dot(x_input - x, normal_direction) / norm(normal_direction)

            flux_ = boundary_flux_wall_model(flux_inner, u_input, wall_distance,
                                             normal_direction, x, t,
                                             boundary_condition_parabolic,
                                             equations_parabolic)

            # Copy flux to element storage in the correct orientation
            for v in eachvariable(equations_parabolic)
                surface_flux_values[v, i, j, direction_index, element] = flux_[v]
            end
        end
    end

    return nothing
end
end # @muladd
