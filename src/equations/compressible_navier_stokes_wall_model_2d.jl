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
                                                                                      gradients_inner,
                                                                                      normal::AbstractVector,
                                                                                      x,
                                                                                      t,
                                                                                      operator_type::Gradient,
                                                                                      equations::CompressibleNavierStokesDiffusion2D)
    boundary_condition_slip = BoundaryConditionNavierStokesWall(Slip(),
                                                                boundary_condition.boundary_condition_heat_flux)
    return boundary_condition_slip(flux_inner, u_inner, gradients_inner, normal, x, t,
                                   operator_type, equations)
end

# Density and velocity from the transformed variables, see `gradient_variable_transformation`
@inline function density_velocity_wall_model(u_transformed,
                                             equations::CompressibleNavierStokesDiffusion2D{GradientVariablesPrimitive})
    rho, v1, v2, _ = u_transformed
    return rho, v1, v2
end

@inline function density_velocity_wall_model(w,
                                             equations::CompressibleNavierStokesDiffusion2D{GradientVariablesEntropy})
    rho = entropy2cons(w, equations)[1]
    v1, v2, _ = entropy2velocity_temperature(w, equations)
    return rho, v1, v2
end

# Normal parabolic flux of the wall model at the wall node `x` with the outward-pointing
# `normal_direction`, which need not be a unit vector. `u_input` are the transformed
# variables at the input point with the distance `wall_distance` from the wall.
@inline function boundary_flux_wall_model(flux_inner, u_input, wall_distance,
                                          normal_direction::AbstractVector, x, t,
                                          boundary_condition::BoundaryConditionNavierStokesWall{<:WallModel,
                                                                                                <:Adiabatic},
                                          equations::CompressibleNavierStokesDiffusion2D)
    rho, v1, v2 = density_velocity_wall_model(u_input, equations)

    norm_ = norm(normal_direction)
    normal_1 = normal_direction[1] / norm_
    normal_2 = normal_direction[2] / norm_

    # Velocity parallel to the wall at the input point
    v_normal = v1 * normal_1 + v2 * normal_2
    v1_parallel = v1 - v_normal * normal_1
    v2_parallel = v2 - v_normal * normal_2
    v_parallel = sqrt(v1_parallel^2 + v2_parallel^2)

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
                   normal_heat_flux)
end

# Direction of the face of an element of a `P4estMesh{2}` opposite to the face `direction`
@inline opposite_direction_2d(direction) = direction + (isodd(direction) ? 1 : -1)

# Map the faces of the elements of a `P4estMesh{2}` to the conforming interfaces, i.e.,
# `face_to_interface[direction + 4 * (element - 1)]` is `interface` if `element` is the
# primary element (side 1) of `interface` and `-interface` if it is the secondary element.
# Faces at boundaries, mortars, and MPI interfaces are mapped to zero.
function update_face_to_interface!(face_to_interface, mesh::P4estMesh{2}, dg::DG, cache)
    (; interfaces) = cache
    resize!(face_to_interface, 4 * nelements(dg, cache))
    fill!(face_to_interface, 0)

    @threaded for interface in eachinterface(dg, cache)
        for side in 1:2
            element = interfaces.neighbor_ids[side, interface]
            direction = indices2direction(interfaces.node_indices[side, interface])
            face_to_interface[direction + 4 * (element - 1)] = side == 1 ? interface :
                                                               -interface
        end
    end

    return face_to_interface
end

# Index of the node of a conforming interface of a `P4estMesh{2}` that is the node `(i, j)`
# of the element with the `node_indices` of this interface, i.e., the inverse of the
# indexing via `index_to_start_step_2d`
@inline function interface_node_index_2d(node_indices::NTuple{2, NodeIndex.T}, i, j,
                                         n_nodes)
    if node_indices[1] === NodeIndex.Begin || node_indices[1] === NodeIndex.End
        index, index_type = j, node_indices[2]
    else
        index, index_type = i, node_indices[1]
    end
    return index_type === NodeIndex.IForward ? index : n_nodes + 1 - index
end

# Specialized `Divergence` stage of the wall model, which needs the solution away from the
# wall, see `WallModel`. The general method is in `solvers/dgsem_p4est/dg_2d_parabolic.jl`.
function calc_boundary_flux!(cache, cache_parabolic, t,
                             boundary_condition_parabolic::BoundaryConditionNavierStokesWall{<:WallModel},
                             boundary_condition_indices,
                             operator_type::Divergence, mesh::P4estMesh{2},
                             equations_parabolic::CompressibleNavierStokesDiffusion2D,
                             surface_integral, dg::DG)
    (; boundaries, interfaces) = cache
    (; node_coordinates, surface_flux_values, contravariant_vectors) = cache.elements
    (; u_transformed) = cache_parabolic.parabolic_container
    (; face_to_interface, input_element) = boundary_condition_parabolic.boundary_condition_velocity
    index_range = eachnode(dg)
    n_nodes = nnodes(dg)

    if input_element == 2
        update_face_to_interface!(face_to_interface, mesh, dg, cache)

        # Check before the threaded loop that each wall element has a conforming neighbor
        # across its face opposite to the wall to throw an error with a helpful message
        for boundary_index in boundary_condition_indices
            element = boundaries.neighbor_ids[boundary_index]
            direction_index = indices2direction(boundaries.node_indices[boundary_index])
            face = opposite_direction_2d(direction_index) + 4 * (element - 1)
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

        i_node_start, i_node_step = index_to_start_step_2d(node_indices[1], index_range)
        j_node_start, j_node_step = index_to_start_step_2d(node_indices[2], index_range)

        # Second element off the wall and the indexing of the interface between the
        # wall element (`node_indices_own`) and this neighbor (`node_indices_neighbor`)
        if input_element == 2
            face = opposite_direction_2d(direction_index) + 4 * (element - 1)
            interface = abs(face_to_interface[face])
            side = face_to_interface[face] > 0 ? 1 : 2
            neighbor = interfaces.neighbor_ids[3 - side, interface]
            node_indices_own = interfaces.node_indices[side, interface]
            node_indices_neighbor = interfaces.node_indices[3 - side, interface]
        else
            # Not used since the input points are nodes of the wall element
            neighbor = element
            node_indices_own = node_indices_neighbor = node_indices
        end
        i_neighbor_start, i_neighbor_step = index_to_start_step_2d(node_indices_neighbor[1],
                                                                   index_range)
        j_neighbor_start, j_neighbor_step = index_to_start_step_2d(node_indices_neighbor[2],
                                                                   index_range)

        i_node = i_node_start
        j_node = j_node_start
        for node_index in eachnode(dg)
            # Extract the parabolic flux dotted with the outward normal direction,
            # see `prolong2boundaries!`
            flux_inner = get_node_vars(boundaries.u, equations_parabolic, dg,
                                       node_index, boundary_index)

            # The input point is the node of the wall element at its face opposite to
            # the wall with the same tangential index as the wall node
            i_input = direction_index <= 2 ? n_nodes + 1 - i_node : i_node
            j_input = direction_index <= 2 ? j_node : n_nodes + 1 - j_node
            if input_element == 2
                # The same point as node of the second element off the wall
                interface_node = interface_node_index_2d(node_indices_own,
                                                         i_input, j_input, n_nodes)
                i_neighbor = i_neighbor_start + (interface_node - 1) * i_neighbor_step
                j_neighbor = j_neighbor_start + (interface_node - 1) * j_neighbor_step
                u_input = get_node_vars(u_transformed, equations_parabolic, dg,
                                        i_neighbor, j_neighbor, neighbor)
            else
                u_input = get_node_vars(u_transformed, equations_parabolic, dg,
                                        i_input, j_input, element)
            end

            # Outward-pointing normal direction (not normalized)
            normal_direction = get_normal_direction(direction_index,
                                                    contravariant_vectors,
                                                    i_node, j_node, element)

            # Coordinates at the wall node and the distance of the input point to the wall
            x = get_node_coords(node_coordinates, equations_parabolic, dg,
                                i_node, j_node, element)
            x_input = get_node_coords(node_coordinates, equations_parabolic, dg,
                                      i_input, j_input, element)
            wall_distance = -dot(x_input - x, normal_direction) / norm(normal_direction)

            flux_ = boundary_flux_wall_model(flux_inner, u_input, wall_distance,
                                             normal_direction, x, t,
                                             boundary_condition_parabolic,
                                             equations_parabolic)

            # Copy flux to element storage in the correct orientation
            for v in eachvariable(equations_parabolic)
                surface_flux_values[v, node_index, direction_index, element] = flux_[v]
            end

            i_node += i_node_step
            j_node += j_node_step
        end
    end

    return nothing
end
end # @muladd
