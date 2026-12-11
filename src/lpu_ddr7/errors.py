"""Structured hardware hazard exceptions for arbiter-free lockstep validation."""


class DeterministicHazardError(RuntimeError):
    """Base class for all cycle-level deterministic timing or resource hazards."""


class EmptyStreamReadError(DeterministicHazardError):
    """Raised when a functional unit reads an empty stream register lane (premature/misaligned arrival)."""


class StreamCollisionError(DeterministicHazardError):
    """Raised when two vectors occupy the same (direction, stream_id, slice) output port in one cycle."""


class StreamOverflowError(DeterministicHazardError):
    """Raised when an unconsumed vector shifts past the East or West boundary of the chip."""


class SRAMTagHazardError(DeterministicHazardError):
    """Raised on SRAM Read-After-Write (premature DMA read) or Write-After-Read (DMA overwrite) violations."""


class DDR7TimingViolationError(DeterministicHazardError):
    """Raised on off-chip DDR7 tRC row conflict, tCCD violation, or REFpb refresh window collision."""


class C2CLinkHazardError(DeterministicHazardError):
    """Raised on multi-chip C2C empty RX read, TX port collision, or unconsumed arriving packet drop."""
