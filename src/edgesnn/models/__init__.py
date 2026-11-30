"""Model definitions.

    spiking_reservoir  LIF spiking reservoir (to be reduced to the frozen
                       reservoir with a closed-form ridge readout for v2).
"""

from edgesnn.models.spiking_reservoir import (
    FastSigmoidSurrogate,
    LIFCell,
    TruncatedSpikingReservoir,
)

__all__ = [
    "FastSigmoidSurrogate",
    "LIFCell",
    "TruncatedSpikingReservoir",
]
