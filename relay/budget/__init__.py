"""Budget API shared by all backbones.

fixed_schedule fits X with YAML-defined Y/Z. Dense and MoE arithmetic remain
separate. Historical file readers and replay code are archived.
"""

from .moe import decoder_cost, layer_cost, COST_DEFINITION
from .fixed import fixed_schedule, target_value
