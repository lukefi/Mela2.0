from bscore.sim_control import Simulation
from bscore.condition import Condition
from bscore.instructions import SimulationInstruction
from bscore.generators import Sequence, Event

from lukefi.metsi.app.metsi_enum import RunMode, StateFormat
from lukefi.metsi.app.metsi_control import MetsiControl, AppConfiguration
from lukefi.metsi.domain.conditions import TimePoints
from tests.toy_model import ToyModel, ToyTransition, toy_inc


control_structure = MetsiControl[ToyModel](
    app_configuration=AppConfiguration(
        state_format=StateFormat.VMI13,
        run_modes=[RunMode.SIMULATE]
    ),
    simulation=Simulation(
        instructions=[
            SimulationInstruction(
                conditions=[TimePoints([1, 2, 3, 4])],
                events=Sequence([
                    Event(toy_inc, static_parameters={"incrementation": 2})
                ])
            )
        ],
        transition=ToyTransition(),
        end_condition=Condition[ToyModel](lambda x: x.unit.time > 4)
    )
)
