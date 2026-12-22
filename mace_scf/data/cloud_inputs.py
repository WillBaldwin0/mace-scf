"""Cloud-only graph metadata; independent of supervised charge labels."""
import json
import numpy as np
import torch
from .new_atomic_data import ExtAtomicData


CLOUD_INFO_KEYS = ("cloud_initial_pairs", "cloud_initialization_record", "cloud_N_alpha", "cloud_N_beta", "N_alpha", "N_beta", "spin_difference")


def add_cloud_keys(keyspec):
    keyspec.update(info_keys={key: key for key in CLOUD_INFO_KEYS if key not in keyspec.info_keys}, arrays_keys={"oxidation_states": "oxidation_states"} if "oxidation_states" not in keyspec.arrays_keys else {})
    return keyspec


class CloudAtomicData(ExtAtomicData):
    @classmethod
    def from_config(cls, config, z_table, cutoff, heads=None, atomic_multipoles_max_l=0):
        if atomic_multipoles_max_l != 0:
            raise ValueError("CloudMACE v1 supports monopoles only")
        if np.any(config.pbc):
            raise ValueError("CloudMACE v1 is nonperiodic")
        data = super().from_config(config, z_table, cutoff, heads, atomic_multipoles_max_l)
        props = config.properties
        if props.get("total_charge") is None:
            raise ValueError("CloudMACE requires an explicit total_charge")
        if props.get("external_field") is not None and np.any(props["external_field"]):
            raise ValueError("External fields are outside CloudMACE v1")
        for pair in (("N_alpha", "N_beta"), ("cloud_N_alpha", "cloud_N_beta")):
            if (props.get(pair[0]) is None) != (props.get(pair[1]) is None):
                raise ValueError(f"Both {pair} counts must be supplied together")
        differences = []
        for pair in (("N_alpha", "N_beta"), ("cloud_N_alpha", "cloud_N_beta")):
            if props.get(pair[0]) is not None:
                counts = np.asarray([props[key] for key in pair], dtype=float)
                if not np.isfinite(counts).all() or np.any(counts < 0) or np.any(counts != np.rint(counts)):
                    raise ValueError("Spin counts must be nonnegative integers")
                differences.append(counts[0] - counts[1])
        if props.get("spin_difference") is not None:
            differences.append(float(props["spin_difference"]))
        if not differences:
            raise ValueError("Cloud inputs require explicit spin counts or spin_difference")
        if not np.isfinite(differences).all() or any(v != round(v) or v != differences[0] for v in differences):
            raise ValueError("Inconsistent or invalid spin differences")
        difference = differences[0]
        data.cloud_spin_difference = torch.tensor([difference], dtype=torch.get_default_dtype())
        data.cloud_counts = torch.tensor([[props[key] if props.get(key) is not None else -1 for key in ("cloud_N_alpha", "cloud_N_beta")]], dtype=torch.get_default_dtype())
        oxidation = props.get("oxidation_states")
        data.cloud_oxidation = torch.tensor(np.full(len(config.atomic_numbers), np.nan) if oxidation is None else oxidation, dtype=torch.get_default_dtype())
        pairs = props.get("cloud_initial_pairs")
        if isinstance(pairs, str):
            pairs = json.loads(pairs)
        values = np.asarray([] if pairs is None else pairs, dtype=float)
        if pairs is not None and (values.ndim != 2 or values.shape[1] != len(config.atomic_numbers)) and values.size:
            raise ValueError("cloud_initial_pairs must be a dense [pairs, atoms] array")
        data.cloud_pair_values = torch.tensor(values.reshape(-1), dtype=torch.get_default_dtype())
        data.cloud_pair_size = torch.tensor([values.size], dtype=torch.long)
        data.cloud_has_pairs = torch.tensor([pairs is not None], dtype=torch.bool)
        record = props.get("cloud_initialization_record")
        data.cloud_initialization_record = record if isinstance(record, str) else json.dumps(record)
        if props.get("atomic_multipoles") is None:
            data.density_coefficients_weight = torch.zeros_like(data.density_coefficients_weight)
        return data


def atomic_data_class(model_name):
    return CloudAtomicData if model_name == "CloudMACE" else ExtAtomicData
