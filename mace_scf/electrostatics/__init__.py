# loss
from .loss import (
    WeightedLoss,
)

# models
from .localsources import LocalSplitCharges, LocalCharges, FixedChargeBaselinedMACE
from .fixed_point import FixedPoint
from .fixed_point_core import FixedPointCore
from .fixed_point_state import (
    LocalState,
    SCFState,
    FixedPointSCFOptions,
    FixedPointTrainingOptions,
)
from .fixed_point_runner import FixedPointSCFRunner
from .qeq import MACEQEq


def __getattr__(name):
    if name == "CloudMACE":
        from .cloudnet import CloudMACE
        return CloudMACE
    raise AttributeError(name)
