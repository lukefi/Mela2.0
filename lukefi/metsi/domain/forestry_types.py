from typing import Sequence

from bscore.condition import Condition, PostCondition
from bscore.simulation_payload import SimulationPayload

from lukefi.metsi.data.model import ForestStand

StandList = Sequence[ForestStand]
ForestOpPayload = SimulationPayload[ForestStand]
SimResults = dict[str, list[ForestOpPayload]]
ForestCondition = Condition[ForestStand]
ForestPostCondition = PostCondition[ForestStand]
