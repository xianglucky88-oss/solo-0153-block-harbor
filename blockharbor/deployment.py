import json
from dataclasses import dataclass

from .artifact import export, restore
from .effort import coefficient_visits
from .sharding import ShardPlan, shard_tile_positions, stripe_row_range, validate_plans
from .size import artifact_size
from .sparse import Sparse


def split_shards(sparse, plans):
    """Partition a sparse weight into one standard, independently loadable Sparse per plan.

    Each shard keeps the full logical dimensions and block geometry but only the
    stripes covering its assigned block-row range, so it round-trips through the
    existing artifact format unchanged.
    """

    block_rows = len(sparse.stripes)
    prepared = validate_plans(plans, block_rows)
    shards = []
    for plan in prepared:
        stripes = tuple(sparse.stripes[i] if plan.start <= i < plan.end else ()
                        for i in range(block_rows))
        shards.append(Shard(plan, Sparse(sparse.rows, sparse.cols, sparse.geometry, stripes)))
    return tuple(shards)


@dataclass(frozen=True)
class Shard:
    plan: ShardPlan
    sparse: Sparse

    @property
    def name(self):
        return self.plan.name

    @property
    def bytes(self):
        return artifact_size(self.sparse)

    @property
    def slots(self):
        return coefficient_visits(self.sparse)

    def tile_positions(self):
        return shard_tile_positions(self.sparse, self.plan.start, self.plan.end)

    def row_range(self):
        return stripe_row_range(self.sparse, self.plan.start, self.plan.end)


@dataclass(frozen=True)
class DeploymentCandidate:
    """Evaluated layout: per-shard ranges, retained slot positions and costs."""

    name: str
    plans: tuple
    shards: tuple
    exact: bool
    total_bytes: int
    total_slots: int
    feasible: bool
    failures: tuple

    def ranking(self):
        # Prefer exact retention, then the fewest retained slots, then bytes.
        return (0 if self.exact else 1, self.total_slots, self.total_bytes,
                len(self.plans), self.name)


def _same_tiles(left, right):
    if len(left.stripes) != len(right.stripes):
        return False
    return all(tuple((tile.column, tile.values) for tile in stripe_a)
               == tuple((tile.column, tile.values) for tile in stripe_b)
               for stripe_a, stripe_b in zip(left.stripes, right.stripes, strict=True))


def evaluate_layout(sparse, plans, budget):
    """Build shards for one layout and decide whether it is deployable."""

    layout_name = '|'.join(plan.name for plan in plans) if plans else 'layout'
    failures = []
    try:
        shards = split_shards(sparse, plans)
    except ValueError as problem:
        shards = ()
        failures.append(str(problem))

    if shards:
        rebuilt = merge_shards(shards)
        exact = rebuilt.geometry == sparse.geometry and _same_tiles(rebuilt, sparse)
        if not exact:
            failures.append('sharding does not preserve every retained coefficient position and value')
        total_bytes = sum(shard.bytes for shard in shards)
        total_slots = sum(shard.slots for shard in shards)
        if total_bytes > budget:
            failures.append(f'artifact set needs {total_bytes} bytes but the budget is {budget}')
    else:
        exact = False
        total_bytes = 0
        total_slots = 0
    feasible = exact and not failures
    return DeploymentCandidate(layout_name, tuple(plans), shards, exact, total_bytes,
                               total_slots, feasible, tuple(failures))


def plan_deployment(sparse, layouts, budget):
    """Evaluate every candidate layout and report the deployable one with fewest slots.

    ``layouts`` is an iterable of iterables of :class:`ShardPlan`. Returns
    ``(selected, report)`` where ``selected`` is the winning
    :class:`DeploymentCandidate` or ``None`` when nothing is deployable. The
    report always discloses every candidate's costs and failure reasons.
    """

    if type(budget) is not int or budget < 0:
        raise ValueError('byte budget must be a nonnegative integer')
    candidates = tuple(evaluate_layout(sparse, tuple(plans), budget)
                       for plans in (tuple(layout) for layout in layouts))
    if not candidates:
        raise ValueError('no candidate layouts provided')
    deployable = [candidate for candidate in candidates if candidate.feasible]
    selected = min(deployable, key=lambda candidate: candidate.ranking()) if deployable else None
    return selected, deployment_report(candidates)


def merge_shards(shards):
    """Reassemble independently loaded shards back into the full sparse weight."""

    parts = tuple(shards)
    if not parts:
        raise ValueError('at least one shard is required')
    base = parts[0].sparse
    block_rows = len(base.stripes)
    for shard in parts[1:]:
        other = shard.sparse
        if (other.rows, other.cols, other.geometry) != (base.rows, base.cols, base.geometry):
            raise ValueError('shards do not share logical dimensions and block geometry')
        if len(other.stripes) != block_rows:
            raise ValueError('shards do not share block-row geometry')
    ordered = sorted(parts, key=lambda shard: shard.plan.start)
    validate_plans(tuple(shard.plan for shard in ordered), block_rows)
    stripes = []
    for index in range(block_rows):
        owner = next(shard for shard in ordered if shard.plan.start <= index < shard.plan.end)
        stripes.append(owner.sparse.stripes[index])
    return Sparse(base.rows, base.cols, base.geometry, tuple(stripes))


def export_shards(shards):
    """Serialize shards to independent versioned binary artifacts."""

    return tuple(export(shard.sparse) for shard in shards)


def restore_shards(blobs, plans):
    """Reload artifacts paired with their :class:`ShardPlan` metadata."""

    data = tuple(blobs)
    prepared = validate_plans(plans, len(restore(data[0]).stripes) if data else 0)
    if len(data) != len(prepared):
        raise ValueError('artifact count does not match shard plan count')
    return tuple(Shard(plan, restore(blob)) for blob, plan in zip(data, prepared, strict=True))


def shard_manifest(candidate):
    """JSON metadata describing each shard's weight range and retained slot positions."""

    return {
        'layout': candidate.name,
        'exact': candidate.exact,
        'total_bytes': candidate.total_bytes,
        'total_slots': candidate.total_slots,
        'shards': [
            {
                'name': shard.name,
                'block_row_range': [shard.plan.start, shard.plan.end],
                'matrix_row_range': list(shard.row_range()),
                'retained_slots': [list(position) for position in shard.tile_positions()],
                'coefficient_slots': shard.slots,
                'artifact_bytes': shard.bytes,
            }
            for shard in candidate.shards
        ],
    }


def encode_manifest(candidate):
    return json.dumps(shard_manifest(candidate), sort_keys=True, ensure_ascii=True,
                      allow_nan=False).encode('ascii')


def deployment_report(candidates):
    """Public per-candidate report: exactness, total bytes and retained slot total."""

    return tuple(
        {
            'name': candidate.name,
            'exact': candidate.exact,
            'feasible': candidate.feasible,
            'total_bytes': candidate.total_bytes,
            'total_slots': candidate.total_slots,
            'shard_count': len(candidate.plans),
            'failures': list(candidate.failures),
        }
        for candidate in candidates
    )
