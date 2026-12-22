"""Configuration for the cloud functional and its runtime algorithms."""
from dataclasses import dataclass, field, fields
import math


def _construct(cls, raw):
    if isinstance(raw, cls):
        return raw
    raw = {} if raw is None else dict(raw)
    unknown = set(raw) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} settings: {sorted(unknown)}")
    return cls(**raw)


@dataclass(frozen=True)
class CloudModelOptions:
    effective_nuclear_charges: dict = field(default_factory=dict)
    pooling: str = "fixed"
    pool_channels: int = 8
    head_width: int = 64
    whole_cloud: bool = False
    spreading: bool = False
    compactness: float = 0.01
    electron_self_interaction: bool = False
    spreading_epsilon: float = 1e-4

    def __post_init__(self):
        charges = {int(k): float(v) for k, v in self.effective_nuclear_charges.items()}
        for z, charge in charges.items():
            if not math.isfinite(charge) or charge < 0 or int(charge) != charge or int(charge) % 2 != z % 2:
                raise ValueError(f"Effective charge for species {z} must be a nonnegative parity-preserving integer")
        object.__setattr__(self, "effective_nuclear_charges", charges)
        if self.pooling not in ("fixed", "learned"):
            raise ValueError("pooling must be fixed or learned")
        if self.pool_channels < 2 or self.head_width < 1:
            raise ValueError("Invalid cloud head dimensions")
        if not math.isfinite(self.compactness) or self.compactness < 0:
            raise ValueError("compactness must be finite and nonnegative")
        if not math.isfinite(self.spreading_epsilon) or self.spreading_epsilon <= 0:
            raise ValueError("spreading_epsilon must be positive")

    from_dict = classmethod(_construct)


@dataclass(frozen=True)
class CloudSolveOptions:
    method: str = "pgd"
    restricted: bool = True
    initialization: str = "shared"
    seed: int = 0
    perturbation: float = 1e-3
    max_saddle_restarts: int = 3
    restart_perturbation: float = 1e-3
    max_steps: int = 1000
    steps: int = 3
    step_size: float = 0.1
    probe_step: float = 1.0
    tolerance: float = 1e-8
    feasibility_tolerance: float = 1e-10
    max_backtracks: int = 40
    armijo: float = 1e-4
    wall_limit: float = 180.0

    def __post_init__(self):
        if self.method not in ("pgd", "ncg"):
            raise ValueError("Cloud solve method must be pgd or ncg")
        if self.initialization not in ("shared", "localized", "explicit"):
            raise ValueError("initialization must be shared, localized or explicit")
        if not math.isfinite(self.perturbation) or not 0 <= self.perturbation < 1:
            raise ValueError("perturbation must lie in [0, 1)")
        if type(self.max_saddle_restarts) is not int or self.max_saddle_restarts < 0:
            raise ValueError("max_saddle_restarts must be a nonnegative integer")
        if not math.isfinite(self.restart_perturbation) or not 0 < self.restart_perturbation < 1:
            raise ValueError("restart_perturbation must lie in (0, 1)")
        for name in ("max_steps", "steps", "max_backtracks"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("step_size", "probe_step", "tolerance", "feasibility_tolerance", "wall_limit"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not 0 < self.armijo < 1:
            raise ValueError("armijo must lie between zero and one")

    from_dict = classmethod(_construct)


@dataclass(frozen=True)
class CloudResponseOptions:
    active_tolerance: float = 1e-9
    margin_tolerance: float = 1e-9
    curvature_tolerance: float = 1e-10
    atol: float = 1e-9
    rtol: float = 1e-7

    def __post_init__(self):
        for f in fields(self):
            if not math.isfinite(getattr(self, f.name)) or getattr(self, f.name) <= 0:
                raise ValueError(f"{f.name} must be positive and finite")

    from_dict = classmethod(_construct)


@dataclass(frozen=True)
class CloudTrainingOptions:
    mode: str = "self_consistent"
    diagnostics: str = "full"
    solve: CloudSolveOptions = field(default_factory=CloudSolveOptions)
    response: CloudResponseOptions = field(default_factory=CloudResponseOptions)

    def __post_init__(self):
        if self.diagnostics not in ("full", "summary"):
            raise ValueError("Cloud diagnostics must be full or summary")
        if self.mode not in ("self_consistent", "unrolled"):
            raise ValueError("Cloud mode must be self_consistent or unrolled")
        object.__setattr__(self, "solve", CloudSolveOptions.from_dict(self.solve))
        object.__setattr__(self, "response", CloudResponseOptions.from_dict(self.response))
        if self.mode == "unrolled" and self.solve.method != "pgd":
            raise ValueError("Unrolled Cloudnet requires the differentiable pgd solver")

    from_dict = classmethod(_construct)


def cloud_training_options_from_stage(stage):
    if "cloud_training_options" not in stage:
        raise ValueError("CloudMACE stages require cloud_training_options")
    return CloudTrainingOptions.from_dict(stage["cloud_training_options"])
