"""CPU block sparse affine layers with portable weight artifacts."""
from .affine import Affine
from .artifact import export, restore
from .compress import compress
from .deployment import (
    DeploymentCandidate,
    Shard,
    deployment_report,
    encode_manifest,
    evaluate_layout,
    export_shards,
    merge_shards,
    plan_deployment,
    restore_shards,
    shard_manifest,
    split_shards,
)
from .distributed import (
    distributed_batch,
    distributed_batch_blob,
    distributed_multiply,
    distributed_multiply_blob,
    distributed_transpose_multiply,
    distributed_transpose_multiply_blob,
    transpose_terms,
)
from .geometry import Geometry
from .layout import choose_layout
from .matvec import multiply, transpose_multiply
from .network import Network
from .sharding import ShardPlan, uniform_plans, uniform_ranges, validate_plans
