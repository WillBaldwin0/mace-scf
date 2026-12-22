"""Evaluate a saved CloudMACE with its saved, explicit prediction protocol."""
import argparse
import json
from pathlib import Path
import torch
from ase.io import read, write
from mace.data import KeySpecification
from mace.data.utils import config_from_atoms
from mace.tools import AtomicNumberTable, torch_geometric
from mace_scf.data.cloud_inputs import CloudAtomicData, add_cloud_keys
from mace_scf.utils.model_training_wrappers import CloudWrapper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--metadata', help='Defaults to MODEL.cloud.json')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    output = Path(args.output)
    report_path = output.with_suffix(output.suffix + '.json')
    if output.exists() or report_path.exists():
        raise FileExistsError('Choose new prediction output paths')
    metadata = json.loads(Path(args.metadata or Path(args.model).with_suffix('.cloud.json')).read_text())
    # Full Python models are trusted local training artifacts.
    model = torch.load(args.model, map_location=args.device, weights_only=False)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    torch.set_default_dtype(next(model.parameters()).dtype)
    keys = KeySpecification()
    keys.update(info_keys=metadata['info_keys'], arrays_keys=metadata['arrays_keys'])
    add_cloud_keys(keys)
    wrapper = CloudWrapper(None, {'forces': True}, metadata['cloud_training_options'])
    z_table = AtomicNumberTable(model.atomic_numbers.cpu().tolist())
    frames, reports = [], []
    for atoms in read(args.input, index=':', format='extxyz'):
        config = config_from_atoms(atoms, keys)
        graph = CloudAtomicData.from_config(config, z_table, float(model.r_max))
        batch = next(iter(torch_geometric.dataloader.DataLoader([graph], batch_size=1))).to(args.device).to_dict()
        result = wrapper(model, batch, training=False)
        atoms.info['cloud_energy'] = float(result['energy'].detach()[0])
        atoms.info['cloud_dipole'] = result['dipole'].detach().cpu().numpy()[0]
        atoms.arrays['cloud_forces'] = result['forces'].detach().cpu().numpy()
        atoms.arrays['cloud_charges'] = result['density_coefficients'].detach().cpu().numpy()[:,0]
        atoms.info['cloud_final_pairs'] = result['cloud_states'][0].cpu().numpy()
        reports.extend(result['cloud_diagnostics'])
        frames.append(atoms)
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output, frames, format='extxyz')
    report_path.write_text(json.dumps({'model': args.model, 'protocol': metadata['cloud_training_options'], 'frames': reports}, indent=2)+'\n')
    print(f'Evaluated {len(frames)} frames into {output}')


if __name__ == '__main__':
    main()
