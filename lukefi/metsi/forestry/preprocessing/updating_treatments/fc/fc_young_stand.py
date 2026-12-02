from bscore.operations import do_nothing
from bscore.treatment import PredeterminedTreatment

from lukefi.metsi.data.model import ForestStand

# TODO: earlycare only implemented in Motti
mechanical_clearing: PredeterminedTreatment[ForestStand] = PredeterminedTreatment(
    name="fc_mechanical_clearing",
    # treatment_fn=earlycare_fn,
    treatment_fn=do_nothing,
    static_parameters={
        "imode": 1
    }
)

# TODO: pct only implemented in Motti
early_tending: PredeterminedTreatment[ForestStand] = PredeterminedTreatment(
    name="fc_mechanical_clearing",
    # treatment_fn=pct_fn,
    treatment_fn=do_nothing
)
