"""Write inspectable restricted initial clouds before constructing a model."""
import argparse
import html
import json
from pathlib import Path
import numpy as np
from ase.io import read, write
from mace_scf.electrostatics.cloudnet.initialization import effective_charges, spin_counts, initialize_restricted, validate_pairs


def preprocess(args):
    source, output = Path(args.input), Path(args.output)
    report_path = Path(args.report or str(output) + ".json")
    paths = [output, report_path] + ([Path(args.html)] if args.html else [])
    if len(set(p.resolve() for p in paths + [source])) != len(paths) + 1:
        raise ValueError("Input and output paths must be distinct")
    if any(p.exists() for p in paths):
        raise FileExistsError("Preprocessing outputs already exist; choose new output paths")
    mapping = json.loads(args.effective_charges)
    frames = read(source, index=args.index, format="extxyz")
    if not isinstance(frames, list):
        frames = [frames]
    rng = np.random.default_rng(args.seed)
    records, prepared = [], []
    for frame_index, original in enumerate(frames):
        atoms = original.copy()
        # ASE may move energy/forces into a SinglePointCalculator on reading.
        atoms.calc = original.calc
        if atoms.pbc.any():
            raise ValueError(f"Frame {frame_index} is periodic")
        z = effective_charges(atoms.numbers, mapping)
        q = float(atoms.info[args.charge_key])
        if args.spin_difference_key:
            difference = float(atoms.info[args.spin_difference_key])
            counts = np.asarray(spin_counts(z, q, difference))
        elif args.occupancies_key:
            counts = np.asarray(atoms.info[args.occupancies_key]).sum(axis=1)
        else:
            counts = np.asarray([atoms.info[args.alpha_key], atoms.info[args.beta_key]], dtype=float)
        if counts.shape != (2,) or not np.isfinite(counts).all() or np.any(counts < 0) or not np.allclose(counts, np.rint(counts), atol=1e-8, rtol=0):
            raise ValueError(f"Invalid source spin counts in frame {frame_index}")
        na, nb = spin_counts(z, q, counts[0] - counts[1])
        if "cloud_initial_pairs" in atoms.info and not args.regenerate:
            weights = atoms.info["cloud_initial_pairs"]
            weights = json.loads(weights) if isinstance(weights, str) else weights
            weights = validate_pairs(weights, len(atoms), na, nb)
            record = dict(mode="explicit", n_alpha=na, n_beta=nb, initial_populations=(2*weights.sum(0)).tolist())
        else:
            weights, record = initialize_restricted(atoms.positions, z, atoms.arrays[args.oxidation_key], q, rng, args.mode, counts[0] - counts[1], args.perturbation)
        # Standard cloud metadata coexists with the original physical counts.
        atoms.info["cloud_N_alpha"], atoms.info["cloud_N_beta"] = na, nb
        atoms.info["cloud_initial_pairs"] = weights
        atoms.info["cloud_initialization_mode"] = record["mode"]
        atoms.info["cloud_initialization_seed"] = args.seed
        atoms.info["cloud_initialization_record"] = record
        record.update(selected_frame=frame_index, name=atoms.info.get("name", str(frame_index)), positions_A=atoms.positions.tolist(), symbols=atoms.get_chemical_symbols(), weights=weights.tolist(), total_charge=q, effective_nuclear_charges=z.tolist())
        records.append(record)
        prepared.append(atoms)
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    write(output, prepared, format="extxyz")
    report = dict(source=str(source.resolve()), selection=args.index, mode=args.mode, seed=args.seed, frames=records)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    if args.html:
        body = ["<!doctype html><meta charset='utf-8'><title>Cloud initialization</title><style>body{font-family:sans-serif;max-width:1000px;margin:2em auto}td,th{padding:.4em;border:1px solid #ccc}table{border-collapse:collapse}</style><h1>Initial cloud pairs</h1><p>Each row represents one alpha/beta pair. Atom indices are zero-based. The drawing is an x/y projection; tables retain every weight.</p>"]
        for rec in records:
            pos = np.asarray(rec["positions_A"])
            xy = pos[:, :2] - pos[:, :2].min(0)
            xy = 30 + xy * (400 / max(float(np.ptp(xy, axis=0).max()), 1))
            body.append(f"<h2>{html.escape(str(rec['name']))}</h2><p>Q = {rec['total_charge']}, {rec['mode']}</p><svg viewBox='0 0 480 480' width='420'>")
            for fragment in rec.get("fragments", []):
                for i, j in fragment["pairs"]:
                    body.append(f"<line x1='{xy[i,0]}' y1='{xy[i,1]}' x2='{xy[j,0]}' y2='{xy[j,1]}' stroke='#777' stroke-width='3'/>")
            for i, (x, y) in enumerate(xy):
                body.append(f"<circle cx='{x}' cy='{y}' r='9' fill='#326ba8'/><text x='{x+12}' y='{y+4}'>{rec['symbols'][i]} {i}</text>")
            body.append("</svg><table><tr><th>Pair</th>" + "".join(f"<th>{s} {i}</th>" for i,s in enumerate(rec["symbols"])) + "</tr>")
            for i, row in enumerate(rec["weights"]):
                body.append(f"<tr><th>{i}</th>" + "".join(f"<td>{w:g}</td>" for w in row) + "</tr>")
            body.append("</table>")
        Path(args.html).write_text("\n".join(body))
    print(f"Prepared {len(prepared)} frames in {output}; diagnostics in {report_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--effective-charges", required=True, help='JSON map of atomic numbers to effective charges, e.g. {"1":1,"8":2}')
    parser.add_argument("--index", default=":", help="ASE frame index/slice")
    parser.add_argument("--mode", choices=("shared", "localized"), default="shared")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--perturbation", type=float, default=1e-3, help="Maximum fraction transferred from each occupied site to its 6 A neighbours")
    parser.add_argument("--charge-key", default="total_charge")
    parser.add_argument("--oxidation-key", default="oxidation_states")
    parser.add_argument("--alpha-key", default="N_alpha")
    parser.add_argument("--beta-key", default="N_beta")
    parser.add_argument("--occupancies-key", help="Optional [2, orbitals] source occupations instead of count keys")
    parser.add_argument("--spin-difference-key", help="Optional signed alpha-minus-beta count instead of count keys")
    parser.add_argument("--regenerate", action="store_true", help="Regenerate even if explicit pair weights already exist")
    parser.add_argument("--report")
    parser.add_argument("--html")
    preprocess(parser.parse_args())


if __name__ == "__main__":
    main()
