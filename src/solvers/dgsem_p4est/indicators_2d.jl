# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

function add_families!(indicator_cache, mesh::P4estMesh{2}, dg, cache)
    # Cells of a tree that are not part of a family yet.
    # We use the same convention as for `family_children` to distinguish
    # elements and cells that have been refined.
    orphan_cells = Int[]

    # Each tree is a cell of the unrefined mesh, i.e., a cell on level 0,
    # and contains all elements created by refining this cell.
    trees = unsafe_wrap_sc(p4est_tree_t, mesh.p4est.trees)
    for tree in eachindex(trees)
        offset = trees[tree].quadrants_offset
        quadrants = unsafe_wrap_sc(p4est_quadrant_t, trees[tree].quadrants)

        empty!(orphan_cells)
        for i in eachindex(quadrants)
            quad = quadrants[i]
            level = Int(quad.level)
            push!(orphan_cells, offset + i)

            # `p4est` stores the quadrants of a tree along a space-filling curve that
            # visits all descendants of a cell before moving on to its next sibling.
            # Thus, a family is complete as soon as its last child is,
            # and its children are the last four `orphan_cells`.
            while level > 0 && is_upper_right_child(quad, level)
                children = ntuple(child -> orphan_cells[end - 4 + child], Val(4))
                # Go up to their parent cell, which may complete the next coarser family
                level -= 1
                # Add the new family consisting of this parent cell and its four children
                family = add_family!(indicator_cache, level, children)

                # The children are part of a family now, so they are no longer orphans
                resize!(orphan_cells, length(orphan_cells) - 4)
                # Their parent cell replaces them, with a minus sign since it is refined
                push!(orphan_cells, -family)
            end
        end
    end

    return nothing
end

# Check whether the cell on `level` that contains the quadrant `quad` is the upper right one
# of its siblings.
# This information is stored in the bits of the integer coordinates of `quad`.
@inline function is_upper_right_child(quad::p4est_quadrant_t, level)
    shift = P4EST_MAXLEVEL - level
    return isodd(quad.x >> shift) && isodd(quad.y >> shift)
end

# Project the solution from the children to the parent cell of a `family` and compute the
# scaled norm of the details, i.e., of the difference on the children
@inline function calc_details!(indicator_mr, u_projected, storage_threaded, family, u,
                               scaling, mesh::P4estMesh{2}, equations, dg, cache)
    @unpack variable = indicator_mr
    @unpack family_children, family_volumes, detail_norms, adaptor = indicator_mr.cache
    @unpack weights = dg.basis

    u_children, u_proj, u_tmp = storage_threaded[Threads.threadid()]
    u_parent = view(u_projected, :, :, :, family)
    children = family_children[family]

    # Get the solution on all children
    for child in 1:4
        id = children[child]
        for j in eachnode(dg), i in eachnode(dg)
            if id > 0 # not refined further
                u_node = variable(get_node_vars(u, equations, dg, i, j, id), equations)
                for v in axes(u_children, 1)
                    u_children[v, i, j, child] = u_node[v]
                end
            else # refined further, projected solution is available
                for v in axes(u_children, 1)
                    u_children[v, i, j, child] = u_projected[v, i, j, -id]
                end
            end
        end
    end
    # Get the volumes of the four children, which sum up to the volume of the parent cell.
    # The volume of an element (positive `id`) is computed by integrating its Jacobian.
    # A child that has been refined further (negative `id`) is the parent cell of the
    # family `-id` on the next finer level.
    # This family has already been processed
    # since we go from the finest to the coarsest level,
    # so we can reuse its volume.
    volumes = map(children) do id
        id > 0 ? get_cell_volume(id, mesh, equations, dg, cache) : family_volumes[-id]
    end
    volume = sum(volumes)

    # Project the solution to the parent cell.
    # The matrices of the `adaptor` represent the exact L2 projection in reference coordinates.
    # Thus, the details vanish if the solution on the children is a
    # single polynomial of degree `polydeg(dg)` on the parent cell.
    # On curved cells, this differs from the L2 projection in physical space, 
    # which would weight the integrals with the Jacobian.
    # However, the details of both projections vanish for the same solutions and their norms are equivalent.
    forward = (adaptor.forward_lower, adaptor.forward_upper)
    reverse = (adaptor.reverse_lower, adaptor.reverse_upper)
    fill!(u_parent, zero(eltype(u_parent)))
    for child_j in 1:2, child_i in 1:2
        child = child_i + 2 * (child_j - 1)
        add_multiply_dimensionwise!(u_parent, reverse[child_i], reverse[child_j],
                                    view(u_children, :, :, :, child), u_tmp)
    end

    # Subtract the projected solution to get the details on the children.
    # The solution on the children is in the space `S_{l+1}` of the finer level
    # and its projection is in the space `S_l` of the parent level.
    # Thus, the difference is the projection to the orthogonal complement `W_l`
    # with `S_{l+1} = S_l + W_l`, and no (multiwavelet) basis of `W_l` is required.
    for child_j in 1:2, child_i in 1:2
        child = child_i + 2 * (child_j - 1)
        # Interpolate the projected solution to the nodes of the child.
        # This is exact since it is a polynomial on the parent cell.
        multiply_dimensionwise!(u_proj, forward[child_i], forward[child_j], u_parent,
                                u_tmp)
        for j in eachnode(dg), i in eachnode(dg), v in axes(u_children, 1)
            # This computes the details in-place via subtraction of the projection
            u_children[v, i, j, child] -= u_proj[v, i, j]
        end
    end

    # The L2 norm in physical space weights the details with the Jacobian at each node.
    # These nodal values are stored only for elements, not for children refined further.
    # Thus, we use the mean value of the Jacobian on each child, i.e.,
    # its volume divided by the volume 4 of the reference element.
    # This is exact on affine cells and an equivalent norm on curved cells,
    # which does not change if a child is refined.
    detail_norm = zero(eltype(detail_norms))
    for v in axes(u_children, 1)
        detail_squared = zero(eltype(u_children))
        for child in 1:4
            factor = volumes[child] / (4 * volume) # This is the approximate child Jacobian
            for j in eachnode(dg), i in eachnode(dg)
                detail_squared += factor * weights[i] * weights[j] *
                                  u_children[v, i, j, child]^2
            end
        end
        detail_norm = max(detail_norm, sqrt(detail_squared) / scaling[v])
    end

    family_volumes[family] = volume
    detail_norms[family] = detail_norm

    return nothing
end
end # @muladd
