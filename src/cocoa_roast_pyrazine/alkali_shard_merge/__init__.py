"""Balanced pairwise Decimal(prec=28) shard merge for cocoa roast micro-batches."""

from cocoa_roast_pyrazine.alkali_shard_merge.contracts import (
    MergedShardReduction,
    PotSummaryMetric,
    RetractionDelta,
    SampleGradEntry,
    ShardMergeConfig,
    ShardPartitionState,
)
from cocoa_roast_pyrazine.alkali_shard_merge.service import (
    AlkaliShardMerger,
    reduce_pairwise_decimal,
)

__all__ = [
    "AlkaliShardMerger",
    "MergedShardReduction",
    "PotSummaryMetric",
    "RetractionDelta",
    "SampleGradEntry",
    "ShardMergeConfig",
    "ShardPartitionState",
    "reduce_pairwise_decimal",
]
