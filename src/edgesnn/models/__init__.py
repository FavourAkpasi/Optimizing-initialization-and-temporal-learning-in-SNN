"""Model definitions.

    frozen_reservoir  LIF dynamics (`lif_step`) and the frozen reservoir that
                      turns sequences into spike counts.
"""

from edgesnn.models.frozen_reservoir import FrozenReservoir, lif_step

__all__ = ["FrozenReservoir", "lif_step"]
