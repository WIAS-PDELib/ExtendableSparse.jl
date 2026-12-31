function _check_partition_boundaries(n, colparts, partnodes)
    Base.require_one_based_indexing(colparts, partnodes)
    isempty(partnodes) && throw(ArgumentError("partnodes must contain boundary indices"))
    isempty(colparts) && throw(ArgumentError("colparts must contain boundary indices"))
    first(partnodes) == 1 && last(partnodes) == n + 1 ||
        throw(ArgumentError("partnodes must cover all matrix columns"))
    issorted(partnodes) || throw(ArgumentError("partnodes must be nondecreasing"))
    first(colparts) == 1 && last(colparts) == length(partnodes) ||
        throw(ArgumentError("colparts must cover all node partitions"))
    issorted(colparts) || throw(ArgumentError("colparts must be nondecreasing"))
    return nothing
end

function _check_partition_rows(A, colparts, partnodes)
    owners = zeros(Int, size(A, 1))
    rows = getrowval(A)
    for color in 1:(length(colparts) - 1)
        fill!(owners, 0)
        for part in colparts[color]:(colparts[color + 1] - 1)
            for col in partnodes[part]:(partnodes[part + 1] - 1)
                for k in nzrange(A, col)
                    row = rows[k]
                    owners[row] in (0, part) ||
                        throw(ArgumentError("same-color column partitions write to row $(row)"))
                    owners[row] = part
                end
            end
        end
    end
    return nothing
end

function _check_block_partitioning(n, partitioning)
    sum(length, partitioning; init = 0) == n ||
        throw(DimensionMismatch("partitions must contain exactly $(n) indices"))
    seen = falses(n)
    for part in partitioning
        for i in part
            i isa Integer && !(i isa Bool) && 1 <= i <= n ||
                throw(ArgumentError("partition indices must be integers in 1:$(n)"))
            seen[i] && throw(ArgumentError("partition indices must be unique"))
            seen[i] = true
        end
    end
    return nothing
end
