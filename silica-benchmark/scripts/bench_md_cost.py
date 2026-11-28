"""Check 2, step 1: cost of one MD step (energy + forces + stress) vs system size, per potential.

Structures: random SiO2 packings (min pair distance 1.6 Å) in a cubic cell at a given density,
i.e. the same kind of start the Erhard et al. (2022) melt-quench uses. Each timed call perturbs
positions by ~0.01 Å so nothing is cached and the neighbour list is rebuilt as in MD.

    silica-benchmark/.venv-mace/bin/python  silica-benchmark/scripts/bench_md_cost.py mace32
    silica-benchmark/.venv-mace/bin/python  silica-benchmark/scripts/bench_md_cost.py mace64
    silica-benchmark/.venv-mace/bin/python  silica-benchmark/scripts/bench_md_cost.py mace32cueq   # needs cuequivariance-torch
    phase-e/.venv-mattergen/bin/python      silica-benchmark/scripts/bench_md_cost.py ms1M
    phase-e/.venv-mattergen/bin/python      silica-benchmark/scripts/bench_md_cost.py ms5M
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from ase import Atoms

warnings.filterwarnings("ignore")
ROOT = Path("silica-benchmark")
MACE_MODEL = ROOT / "runs/mace_mp0_finetune/s0_n2445/mace_mp0_finetune.model"
N_UNITS = [64, 216, 512, 1728]          # SiO2 units -> 192, 648, 1536, 5184 atoms
DENSITIES = [2.20, 2.65]                # g/cm3: glass, dense (quartz-like)
N_WARM, N_TIMED = 3, 10


def random_sio2(n_units, density, dmin=1.6, seed=0):
    rng = np.random.default_rng(seed)
    vol = n_units * 60.0843 / (density * 0.602214)          # Å^3
    L = vol ** (1 / 3)
    numbers = np.array([14] * n_units + [8] * (2 * n_units))
    rng.shuffle(numbers)
    pos = np.empty((len(numbers), 3))
    k = 0
    while k < len(numbers):
        p = rng.random(3) * L
        if k:
            d = pos[:k] - p
            d -= L * np.round(d / L)
            if np.min(np.einsum("ij,ij->i", d, d)) < dmin ** 2:
                continue
        pos[k] = p
        k += 1
    return Atoms(numbers=numbers, positions=pos, cell=[L, L, L], pbc=True)


def load_calc(tag):
    if tag.startswith("mace"):
        from mace.calculators import MACECalculator
        return MACECalculator(model_paths=str(MACE_MODEL), device="cuda",
                              default_dtype="float64" if tag == "mace64" else "float32",
                              enable_cueq=tag.endswith("cueq"))
    from mattersim.forcefield import MatterSimCalculator
    return MatterSimCalculator(load_path=f"MatterSim-v1.0.0-{tag[2:]}.pth", device="cuda")


def main(tag):
    calc = load_calc(tag)
    rng = np.random.default_rng(1)
    rows = []
    out = ROOT / f"results/md_cost/{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    oom = set()                                  # densities that already ran out of GPU memory
    # sizes outer, densities inner: the largest (riskiest) system runs last, so a hard crash
    # (WSL GPU driver ENOMEM, not catchable by torch) loses as little as possible
    for n in N_UNITS:
        if (tag.startswith("ms") or tag.endswith("cueq")) and n > 512:   # cueq at 5,184 at. projects to ~5 GB (> ~4.5 GB WSL limit)
            break                                # MatterSim graph build is CPU-bound: >9 min/call at 5,184 atoms
        for rho in DENSITIES:
            if rho in oom:
                continue                         # larger sizes will not fit either
            atoms = random_sio2(n, rho)
            atoms.calc = calc
            base = atoms.get_positions()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            row = {"density": rho, "natoms": len(atoms)}
            try:
                times = []
                for i in range(N_WARM + N_TIMED):
                    atoms.set_positions(base + rng.normal(0, 0.01, base.shape))
                    t = time.perf_counter()
                    atoms.get_potential_energy(); atoms.get_forces(); atoms.get_stress()
                    torch.cuda.synchronize()
                    if i >= N_WARM:
                        times.append(time.perf_counter() - t)
                row |= {"ms_per_step": 1000 * float(np.median(times)),
                        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
            except (torch.cuda.OutOfMemoryError, RuntimeError) as err:   # TorchScript wraps OOM in RuntimeError
                if "out of memory" not in str(err):
                    raise
                row |= {"ms_per_step": None, "peak_gpu_gb": "OOM"}
                oom.add(rho)
                torch.cuda.empty_cache()
            rows.append(row)
            print(tag, row, flush=True)
            out.write_text(json.dumps({"tag": tag, "gpu": torch.cuda.get_device_name(),   # save after every row
                                       "torch": torch.__version__, "rows": rows}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
