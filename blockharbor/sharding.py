from dataclasses import dataclass


@dataclass(frozen=True)
class ShardPlan:
    """A node request: block rows [start, end) of the block-sparse weight."""

    name: str
    start: int
    end: int

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('shard plan requires a nonempty name')
        if type(self.start) is not int or type(self.end) is not int:
            raise ValueError('shard range bounds must be integers')
        if self.start < 0 or self.end <= self.start:
            raise ValueError('shard range must be a nonempty half-open block row range')


def uniform_ranges(nodes, block_rows):
    """Split ``block_rows`` into ``nodes`` balanced, contiguous block-row ranges."""

    if type(nodes) is not int or nodes < 1:
        raise ValueError('node count must be a positive integer')
    if type(block_rows) is not int or block_rows < 1:
        raise ValueError('block row count must be a positive integer')
    base, extra = divmod(block_rows, nodes)
    if base == 0:
        raise ValueError('fewer block rows than nodes: a node would receive no weight range')
    ranges = []
    cursor = 0
    for node in range(nodes):
        span = base + (1 if node < extra else 0)
        ranges.append((cursor, cursor + span))
        cursor += span
    return tuple(ranges)


def uniform_plans(nodes, block_rows):
    """Build named :class:`ShardPlan` objects with balanced block-row ranges."""

    return tuple(ShardPlan(f'node-{index}', start, end)
                 for index, (start, end) in enumerate(uniform_ranges(nodes, block_rows)))


def validate_plans(plans, block_rows):
    """Reject plans that do not partition every block row exactly once."""

    prepared = tuple(plans)
    if not prepared:
        raise ValueError('at least one shard layout is required')
    if any(not isinstance(plan, ShardPlan) for plan in prepared):
        raise ValueError('every layout entry must be a ShardPlan')
    expected = 0
    names = set()
    for plan in prepared:
        if plan.name in names:
            raise ValueError(f'duplicate shard name: {plan.name}')
        names.add(plan.name)
        if plan.start != expected:
            raise ValueError(f'shard {plan.name} leaves a gap or overlaps at block row {expected}')
        if plan.end > block_rows:
            raise ValueError(f'shard {plan.name} extends past the {block_rows} block rows')
        expected = plan.end
    if expected != block_rows:
        raise ValueError('shard plans do not cover every block row')
    return prepared


def stripe_row_range(sparse, start, end):
    """Resolve a block-row range to the covered logical matrix rows."""

    height = sparse.geometry.rows
    return start * height, min(end * height, sparse.rows)


def shard_tile_positions(sparse, start, end):
    """Retained block coordinates ``(block row, block column)`` inside a shard."""

    return tuple((i, tile.column)
                 for i in range(start, end)
                 for tile in sparse.stripes[i])
