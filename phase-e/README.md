# Phase E capstone: generate → relax → filter (stage 5)

The plan, adopted on 2026-11-18:
- **Check 1** reproduces MatterGen's S/U/N/SUN numbers with MatterSim, to prove the evaluation pipeline is correct.
- **Checks 2–4** are reframed for a glass target:
  - Check 2: our fine-tuned MACE vs MatterSim on melt-quench glass properties.
  - Check 3: Si-O-X glass composition screening.
  - Check 4: an audit of devitrification risk, using MatterGen to find crystalline competitors.

## MatterGen environment (separate venv, git-ignored)
MatterGen pins `torch==2.2.1` (cu121), which has no kernels for the RTX 5070 (sm_120); that needs torch ≥ 2.7 with cu128.
MatterGen also depends on `mattersim>=1.1`, which needs Python ≥ 3.12. One env covers both:

```bash
cd phase-e
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/microsoft/mattergen.git external/mattergen   # tested at 9242366
uv venv .venv-mattergen --python 3.12
export VIRTUAL_ENV=.venv-mattergen
uv pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 torchaudio==2.7.1+cu128 --index-url https://download.pytorch.org/whl/cu128
uv pip install torch_scatter torch_sparse torch_cluster -f https://data.pyg.org/whl/torch-2.7.0+cu128.html
uv pip install --no-sources -e external/mattergen --override overrides.txt \
  --extra-index-url https://download.pytorch.org/whl/cu128 -f https://data.pyg.org/whl/torch-2.7.0+cu128.html --index-strategy unsafe-best-match
```

Deviations from upstream pins, all in `overrides.txt`. These are **pipeline deviations** and must be reported with every number.

| Override | Why |
|---|---|
| torch 2.7.1+cu128 (upstream pins 2.2.1) | GPU support for sm_120 |
| `--no-sources` | upstream `[tool.uv.sources]` hard-codes cp310 / torch-2.2 PyG wheels |
| `emmet-core==0.84.2` | 0.87 imports `pymatgen.core.graphs`; pymatgen is held at 2024.10.29 by the `monty` pin |
| `lmdb<2` (got 1.8.1) | py-lmdb 3.0 refuses to open the same file twice in one process, and the reference-dataset loader does exactly that |
| `smact<4` (got 3.2.0) | SMACT 4.0 changed `neutral_ratios`'s return value, which breaks the composition-validity check |

Resolved versions worth reporting: mattersim 1.1.2 (`MatterSim-v1-1M` checkpoint), pymatgen 2024.10.29, pytorch-lightning 2.0.6.

## Usage
```bash
.venv-mattergen/bin/mattergen-generate runs/<name> --pretrained-name=mattergen_base --batch_size=16 --num_batches 1 --seed=42
.venv-mattergen/bin/mattergen-evaluate --structures_path=runs/<name>/generated_crystals.extxyz --relax=True \
  --structure_matcher='disordered' --save_as=runs/<name>/metrics.json --save_detailed_as=runs/<name>/detailed_metrics.json \
  --structures_output_path=runs/<name>/relaxed.extxyz
```

Resources measured on the 16-sample smoke test:
- generation took 290 s wall, including the first checkpoint download
- evaluation took about 55 s and **peaked at ~9.7 GB RAM** (of 15 GB), mostly from the reference dataset

## Reference numbers for check 1
`external/mattergen/benchmark/metrics/mattergen.json` holds the same evaluator's result (MatterSim relaxation, MP2020
hull) for MatterGen samples: S 0.733, N 0.616, U 0.999, SUN 0.389, mean E_hull 0.075 eV/atom. This, not the paper's
DFT-based numbers, is the like-for-like target.
