"""Rebuild data/splits/{test,pool,isolated_atoms}.xyz from the frozen indices in split_v1.json.

Same labelling as silica-data.ipynb (cells 3 and 26), but it never re-derives the split, so the
tracked split_v1.json stays the single source of truth. Run from the repo root with any env that has ASE:
    silica-benchmark/.venv-mace/bin/python silica-benchmark/scripts/rebuild_splits.py
"""
import json
from pathlib import Path

from ase.io import read, write
from ase.stress import voigt_6_to_full_3x3_stress

ROOT = Path("silica-benchmark")
DATA = ROOT / "data/zenodo-6353684/sio2_potential_data/database/dataset.scan.2.xyz"


def family(a):
    ct, sub = a.info["config_type"], a.info.get("sub_simulation_type")
    if ct == "bulk_cryst":
        return sub
    if ct == "cluster":
        return {"O-O": "dimer O-O", "Si-O": "dimer Si-O", "Si-Si": "dimer Si-Si"}.get(sub, "small cluster")
    return {"bulk_amo": "amorphous"}.get(ct, ct)


def to_ref(a, i):
    b = a.copy(); r = a.calc.results
    stress = r["stress"].reshape(3, 3) if r["stress"].size == 9 else voigt_6_to_full_3x3_stress(r["stress"])
    b.calc = None; b.info = {"REF_energy": float(r["energy"]), "REF_stress": stress,
                             "config_type": a.info["config_type"], "family": family(a), "orig_index": i}
    b.arrays["REF_forces"] = r["forces"].copy()
    return b


split = json.loads((ROOT / "split_v1.json").read_text())
frames = read(DATA, index=":")
assert len(frames) == 3074, len(frames)

out = ROOT / "data/splits"
out.mkdir(parents=True, exist_ok=True)
write(out / "test.xyz", [to_ref(frames[i], i) for i in split["test"]], format="extxyz")
write(out / "pool.xyz", [to_ref(frames[i], i) for i in split["pool"]], format="extxyz")
iso = []
for a in frames:
    if len(a) == 1:
        b = a.copy(); b.calc = None
        b.info = {"REF_energy": float(a.calc.results["energy"]), "config_type": "IsolatedAtom"}
        iso.append(b)
write(out / "isolated_atoms.xyz", iso, format="extxyz")

# the isolated-atom energies must match the E0s frozen in split_v1.json
e0 = {a.get_chemical_symbols()[0]: a.info["REF_energy"] for a in iso}
assert all(abs(e0[k] - v) < 1e-8 for k, v in split["E0_eV"].items()), (e0, split["E0_eV"])
print(f"test {len(split['test'])}, pool {len(split['pool'])}, isolated {len(iso)}; E0s match {e0}")
