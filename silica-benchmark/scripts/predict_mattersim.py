"""Zero-shot MatterSim on the SCAN silica test set (check 2, step 0). Runs in phase-e/.venv-mattergen.

Same protocol as the zero-shot MACE-MP-0 baseline (predict_mace.py): MatterSim is trained on PBE(+U)
energies, the test set is SCAN, so a per-element energy shift is fitted on the 50-structure lc val set
and applied before scoring. Forces and pressure are scored as predicted (no correction).

From the repo root:
    phase-e/.venv-mattergen/bin/python silica-benchmark/scripts/predict_mattersim.py 1M
    phase-e/.venv-mattergen/bin/python silica-benchmark/scripts/predict_mattersim.py 5M
"""
import sys
import time
import warnings
from pathlib import Path

from ase.io import read

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
import metrics  # noqa: E402

ROOT = Path("silica-benchmark")


def predict(calc, atoms_list):
    E, F, S = [], [], []
    for a in atoms_list:
        b = a.copy()
        b.calc = calc
        E.append(b.get_potential_energy())
        F.append(b.get_forces())
        S.append(b.get_stress(voigt=False))
    return E, F, S


def main(size):
    from mattersim.forcefield import MatterSimCalculator
    ckpt = f"MatterSim-v1.0.0-{size}.pth"
    calc = MatterSimCalculator(load_path=ckpt, device="cuda")
    test = read(ROOT / "data/splits/test.xyz", index=":")
    val = read(ROOT / "data/lc/val.xyz", index=":")
    t0 = time.time()
    Ev, _, _ = predict(calc, val)
    shift = metrics.fit_element_shift(val, Ev)
    E, F, S = predict(calc, test)
    wall = time.time() - t0
    raw = metrics.score(test, E, F, S)
    m = metrics.score(test, metrics.apply_shift(test, E, shift), F, S)
    metrics.save(ROOT / f"results/mattersim_zeroshot/{size}.json", f"mattersim_{size}_zeroshot", 0, 0, m,
                 {"model": ckpt, "mattersim_version": "1.1.2", "dtype": "float32",
                  "energy_shift_eV": shift, "energy_shift_fitted_on": "lc val set (50 structures)",
                  "energy_mae_unshifted_mev_atom": raw["all"]["energy_mae_mev_atom"],
                  "predict_wall_s_val_plus_test": wall})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "1M")
