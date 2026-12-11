"""Groq-style LPU + DDR7 + Hierarchical C2C full-stack compiler, simulator, & 4D Auto-Parallel Pareto suite (v1.2.0)."""

from .compiler.attention import (
    AttentionStreamingCompiler,
    FlashAttentionIR,
    GQAPackedSubgroupSpec,
    GroupedQueryAttentionIR,
    numpy_attention_reference,
    numpy_gqa_reference,
)
from .compiler.auto_parallel_4d import (
    AutoParallel4DPlanner,
    ClusterHardwareTopology,
    LLMWorkloadSpec,
    Parallel4DPlanCandidate,
    SimulatorCalibrationProfile,
)
from .compiler.context_parallel import ContextParallelMLACompiler
from .compiler.driver import DeterministicLPUCompiler
from .compiler.hybrid_2d import Hybrid2DPipelineTPCompiler
from .compiler.ir import SwiGLUGraphIR, numpy_swiglu_reference
from .compiler.mla import (
    MLAPackedSubgroupSpec,
    MLAStreamingCompiler,
    MultiHeadLatentAttentionIR,
    numpy_mla_reference,
)
from .compiler.moe_alltoall import (
    MoEDeterministicAllToAllCompiler,
    MoELayerIR,
    build_synthetic_moe_ir,
    numpy_moe_reference,
)
from .compiler.pd_disaggregation import PDDisaggregatedScheduler, PDServingWorkloadSpec
from .compiler.pipeline_parallel import (
    MultiLayerSwiGLUIR,
    MultiLayerTensorParallelCompiler,
    PipelineParallelCompiler,
    numpy_multilayer_backward_reference,
    numpy_multilayer_forward_reference,
)
from .compiler.speculative_decoding import (
    SpeculativeTreeDecodingCompiler,
    SpeculativeTreeTopology,
    build_chain_speculative_tree,
    build_eagle_8node_tree,
    verify_speculative_tree_rejection_sampling,
)
from .compiler.tensor_parallel import TensorParallelSwiGLUCompiler
from .config import C2CConfig, ChipConfig, DDR7Config
from .errors import (
    C2CLinkHazardError,
    DDR7TimingViolationError,
    DeterministicHazardError,
    EmptyStreamReadError,
    SRAMTagHazardError,
    StreamCollisionError,
    StreamOverflowError,
)
from .hardware.c2c_fabric import DeterministicC2CRing
from .hardware.chip import LPUChipSimulator
from .hardware.cluster import LPUClusterSimulator
from .hardware.ddr7 import DDR7MemorySubsystem, DDR7PhysicalAddr
from .hardware.kv_cache import DDR7PagedKVCache, KVPageDescriptor, MLALatentPageDescriptor
from .profiler.energy_tco import EnergyTechConfig, LPUDDR7EnergyTCORooflineEvaluator, TCOCostConfig
from .quantization import PrecisionMode, QuantizedTilePayload, compute_quant_error_metrics, quantize_tile

__version__ = "1.2.0"

__all__ = [
    "ChipConfig",
    "DDR7Config",
    "C2CConfig",
    "PrecisionMode",
    "QuantizedTilePayload",
    "quantize_tile",
    "compute_quant_error_metrics",
    "DeterministicHazardError",
    "EmptyStreamReadError",
    "StreamCollisionError",
    "StreamOverflowError",
    "SRAMTagHazardError",
    "DDR7TimingViolationError",
    "C2CLinkHazardError",
    "DDR7PhysicalAddr",
    "DDR7MemorySubsystem",
    "KVPageDescriptor",
    "MLALatentPageDescriptor",
    "DDR7PagedKVCache",
    "LPUChipSimulator",
    "DeterministicC2CRing",
    "LPUClusterSimulator",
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
    "EnergyTechConfig",
    "TCOCostConfig",
    "LPUDDR7EnergyTCORooflineEvaluator",
]
