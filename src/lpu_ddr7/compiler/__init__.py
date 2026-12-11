"""Deterministic compiler stack for LPU + DDR7 + C2C (4D Auto-Parallel TP×PP×CP×EP, MLA, GQA, Speculative Tree)."""

from .attention import (
    AttentionStreamingCompiler,
    FlashAttentionIR,
    GQAPackedSubgroupSpec,
    GroupedQueryAttentionIR,
    numpy_attention_reference,
    numpy_gqa_reference,
)
from .auto_parallel_4d import (
    AutoParallel4DPlanner,
    ClusterHardwareTopology,
    LLMWorkloadSpec,
    Parallel4DPlanCandidate,
    SimulatorCalibrationProfile,
)
from .context_parallel import ContextParallelMLACompiler
from .driver import DeterministicLPUCompiler
from .hybrid_2d import Hybrid2DPipelineTPCompiler
from .ir import SwiGLUGraphIR, numpy_swiglu_reference
from .layout_pass import DDR7LayoutPass
from .mla import (
    MLAPackedSubgroupSpec,
    MLAStreamingCompiler,
    MultiHeadLatentAttentionIR,
    numpy_mla_reference,
)
from .moe_alltoall import (
    MoEDeterministicAllToAllCompiler,
    MoELayerIR,
    build_synthetic_moe_ir,
    numpy_moe_reference,
)
from .pd_disaggregation import PDDisaggregatedScheduler, PDServingWorkloadSpec
from .pipeline_parallel import (
    MultiLayerSwiGLUIR,
    MultiLayerTensorParallelCompiler,
    PipelineParallelCompiler,
    numpy_multilayer_backward_reference,
    numpy_multilayer_forward_reference,
)
from .scheduler import CycleExactScheduler
from .speculative_decoding import (
    SpeculativeTreeDecodingCompiler,
    SpeculativeTreeTopology,
    build_chain_speculative_tree,
    build_eagle_8node_tree,
    verify_speculative_tree_rejection_sampling,
)
from .tensor_parallel import TensorParallelSwiGLUCompiler

__all__ = [
    "SwiGLUGraphIR",
    "numpy_swiglu_reference",
    "MultiLayerSwiGLUIR",
    "numpy_multilayer_forward_reference",
    "numpy_multilayer_backward_reference",
    "MoELayerIR",
    "build_synthetic_moe_ir",
    "numpy_moe_reference",
    "FlashAttentionIR",
    "GroupedQueryAttentionIR",
    "GQAPackedSubgroupSpec",
    "numpy_attention_reference",
    "numpy_gqa_reference",
    "MultiHeadLatentAttentionIR",
    "MLAPackedSubgroupSpec",
    "MLAStreamingCompiler",
    "ContextParallelMLACompiler",
    "ClusterHardwareTopology",
    "LLMWorkloadSpec",
    "SimulatorCalibrationProfile",
    "Parallel4DPlanCandidate",
    "AutoParallel4DPlanner",
    "numpy_mla_reference",
    "DDR7LayoutPass",
    "CycleExactScheduler",
    "DeterministicLPUCompiler",
    "AttentionStreamingCompiler",
    "TensorParallelSwiGLUCompiler",
    "PipelineParallelCompiler",
    "MultiLayerTensorParallelCompiler",
    "Hybrid2DPipelineTPCompiler",
    "MoEDeterministicAllToAllCompiler",
    "PDServingWorkloadSpec",
    "PDDisaggregatedScheduler",
    "SpeculativeTreeTopology",
    "SpeculativeTreeDecodingCompiler",
    "build_chain_speculative_tree",
    "build_eagle_8node_tree",
    "verify_speculative_tree_rejection_sampling",
]
