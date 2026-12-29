# EquiCG

**A universal coarse-grained architecture with equivariant tensor embeddings**

EquiCG is an equivariant coarse-grained graph neural network for molecular systems. A structure is divided into
*grains*: a molecule in a molecular crystal or liquid, a metal cluster or an organic linker in a metal–organic
framework (MOF), or a fragment of a polymer chain. An equivariant atomic network inside each grain and across the contacts
between grains is pooled into **tensor-valued grain features**, which keep the shape and orientation of every grain, and
most of the message passing is carried out between grains. All features are irreducible representations of O(3), so
energies and properties are invariant and forces, displacements and denoising scores rotate with the structure.

The same network is used for three tasks in the paper:

| Task | What the model predicts | Scripts | Released models |
|---|---|---|---|
| Property prediction of molecular crystals | a crystal property (mean of grain-wise outputs) | `scripts/property/` | `checkpoints/property/*.pt` |
| Machine-learning interatomic potentials (MLIPs) | energy and atomic forces | `scripts/mlip/`, `scripts/polymer/` | `checkpoints/mlip/*.pt` |
| Diffusion model for MOF structure prediction | denoising scores of lattice, positions, orientations (and torsions) | `scripts/mof/` | `checkpoints/mof/*.pt` |

All models of the paper have the three parts: an intra-grain network on the atoms of each grain, a **contact network**
between atoms of different grains (or of different periodic images of the same grain), and an inter-grain network between
grain centres. Their sizes:

| Models | Intra-grain blocks (cutoff) | Contact blocks (cutoff) | Inter-grain blocks (cutoff) | Channels, l<sub>max</sub> |
|---|---|---|---|---|
| Property prediction (`checkpoints/property/`) | 5 (5 Å) | 2 (5 Å) | 5 (21 Å) | 128, 2 |
| Bespoke potentials EC/EMC, RDX (`checkpoints/mlip/{ec_emc,rdx}.pt`) | 2 (5 Å) | 1 (5 Å) | 2 (10 Å, 14 Å) | 32, 1 |
| Universal polymer potential (`checkpoints/mlip/opoly26.pt`) | 3 (5 Å) | 1 (5 Å) | 2 (15 Å) | 64, 1 |
| MOF diffusion, rigid and torsion (`checkpoints/mof/`) | 3 (5.5 Å) | 1 (6 Å) | 5 (20 Å) | 128, 2 |

In the potentials the contact update also gives per-atom energies (`--contact_energy`). In the diffusion models the
noise level enters the contact block (`--contact_t`). The MOF models (`--arch1b`, `equicg/diffusion1b.py`) have exactly
one contact block; the option `--contact_layers` only applies to the older MOF network (`equicg/diffusion.py`) and is
ignored with `--arch1b`.

```
EquiCG/
├── equicg/                 the Python package
│   ├── nn.py               interaction block (tensor-product convolution, gate), radial basis
│   ├── model.py            CGModel: intra-grain, contact and inter-grain networks, equivariant pooling, readouts
│   ├── data.py             grain graphs (intra, contact and periodic inter-grain edges), datasets, batching
│   ├── neighbors.py        linear-scaling periodic cell lists
│   ├── graph_gpu.py        graph construction on the GPU (training of potentials)
│   ├── io.py               loading of potential checkpoints
│   ├── calculator.py       ASE calculators (CGCalculator, CGFastCalculator) for molecular dynamics
│   ├── segment.py          molecules (grains) from covalent bonds
│   ├── diffusion1b.py      network of the MOF diffusion models
│   ├── diffusion.py, diffdata.py, gpu_sampler.py, tordiff.py, torsion.py, atomdisp.py, atomfeat.py,
│   │   mof_blocks.py, cellshape.py, registration.py     noise schedules, noising, sampling, MOF decomposition
├── scripts/
│   ├── property/           MCRT benchmarks: data, training, prediction
│   ├── mlip/               bespoke potentials: data, training, evaluation, speed, NVE
│   ├── polymer/            OPoly26 data preparation and evaluation (training uses scripts/mlip/train.py)
│   └── mof/                MOF data preparation, training, sampling and evaluation
└── checkpoints/            the models of the paper
```

## Installation

Python ≥ 3.10 and a CUDA GPU are recommended (everything also runs on the CPU, slowly). The paper used Python 3.12,
PyTorch 2.11 (CUDA 12.8) and e3nn 0.6.0 (`requirements.txt`).

```bash
git clone https://github.com/<user>/EquiCG.git && cd EquiCG
conda create -n equicg python=3.12 -y && conda activate equicg
pip install torch --index-url https://download.pytorch.org/whl/cu128      # PyTorch for your CUDA version
pip install -r requirements.txt
pip install -e .
```

Optional:
- **FlashTP** (`flashTP_e3nn`, https://github.com/SNU-ARC/flashTP) makes the tensor products several times faster on
  the GPU. Without it EquiCG falls back to e3nn and gives the same numbers.
- **LunaTP** (LunaEquivariance 0.3.0, https://github.com/HPC-AI-Team/LunaEquivariance) computes every equivariant
  operation of a built model on the GPU (`equicg/luna_all.py`; same weights, same results). **The speeds in the paper
  were measured with LunaTP** (Figs. 3 and 4, Supplementary Table 3):
  ```python
  from equicg.calculator import CGFastCalculator
  from equicg import luna_all
  calc = CGFastCalculator("checkpoints/mlip/ec_emc.pt", grain=grain_ids, device="cuda")
  luna_all.convert(calc.model)          # luna_all.revert(calc.model) switches back
  ```
- **FlashTP or LunaTP, in training and inference.** Every training and inference script takes `--tp_backend flash`
  (default) or `--tp_backend luna`: `scripts/mlip/{train,evaluate,bench_speed,run_nve}.py`,
  `scripts/property/{train_prop,predict_prop}.py`, `scripts/mof/{train_diff,mof_eval}.py`. The choice changes only the GPU
  kernels, not the parameters or the checkpoint format, so a model trained with one backend runs with the other. In
  Python, `CGFastCalculator(..., tp_backend="luna")` and `equicg.io.build_mlip(..., tp_backend="luna")` do the same.
  The models of the paper were trained with FlashTP.
- **OpenEquivariance** (`pip install openequivariance`) is a second fast backend (`--tp_backend oeq`).
- **fairchem-core** is needed to read the OPoly26 data, **lmdb** to read the AtomMOF test split and **rdkit** to build the MOF
  linker conformers.

Every script can also be run without `pip install -e .`: it adds the repository root to the Python path.

## Quick start with the released models

### Interatomic potential in ASE

```python
from ase.io import read
from equicg.calculator import CGFastCalculator

atoms = read("frame.extxyz")                     # needs a per-atom grain id, e.g. the column grain_num
calc = CGFastCalculator("checkpoints/mlip/ec_emc.pt", grain=atoms.arrays["grain_num"], device="cuda")
atoms.calc = calc
print(atoms.get_potential_energy(), atoms.get_forces().shape)
```

Grains are given as one integer per atom (atoms of one molecule or fragment share an id). For molecular systems they
can be obtained from covalent bonds with `equicg.segment`. `CGFastCalculator` keeps neighbour lists with a skin for
molecular dynamics; `CGCalculator` rebuilds them at every call. Molecular dynamics:

```bash
python scripts/mlip/run_nve.py --ckpt checkpoints/mlip/rdx.pt --cache data/rdx/val.pt --reps 3,4,2 \
    --T 300 --dt 0.5 --nvt_ps 10 --nve_ps 100 --out runs/rdx_nve
```

### Property prediction

```bash
python scripts/property/prop_build.py --data <MCRT>/T2A_dataset --csv <labels>.csv \
    --task LE_T2A --out data/prop/LE_T2A/cache.pt
python scripts/property/predict_prop.py --ckpt checkpoints/property/LE_T2A.pt --cache data/prop/LE_T2A/cache.pt \
    --split test --out LE_T2A_test.csv
```

### MOF structure generation

```bash
python scripts/mof/mof_eval.py sample --ckpt checkpoints/mof/torsion.pt --sel_from runs/mof_eval/sel.json \
    --bind data/mof_libtors_noH/binding_env.pt --k 5 --bs 200 --out runs/mof_eval/torsion
python scripts/mof/mof_eval.py eval --out runs/mof_eval/torsion
```

A selection file (`--sel_from`) names a data file of decomposed test structures and the indices to generate. Building
these files is described below.

## Released models

The checkpoints of all models in the paper are part of this repository (`checkpoints/`, about 420 MB in total; the six
property models are 50 MB each), so a clone contains everything needed to run them.

| File | Model | Training data | Parameters |
|---|---|---|---|
| `checkpoints/property/{LE_all,LE_T2,LE_T2A,MC,MD,CM}.pt` | property models (Table 1, Fig. 2) | MCRT fine-tuning sets | 12.6 M |
| `checkpoints/mlip/ec_emc.pt` | bespoke potential, EC/EMC electrolyte (Fig. 3) | Kang et al. (figshare) | 0.21 M |
| `checkpoints/mlip/rdx.pt` | bespoke potential, RDX crystal (Fig. 3) | Kang et al. (figshare) | 0.21 M |
| `checkpoints/mlip/opoly26.pt` | universal potential for polymers (Fig. 4) | OPoly26 | 0.71 M |
| `checkpoints/mof/rigid.pt` | rigid MOF diffusion model (Table 2) | BW-DB, MOFFlow split | 9.4 M |
| `checkpoints/mof/torsion.pt` | torsional MOF diffusion model with noise on the metal clusters (Table 2) | BW-DB, MOFFlow split | 10.7 M |

A checkpoint is a dictionary with the weights (`model`, or `ema` for the diffusion models), the architecture and training
arguments (`args`; file paths are reduced to file names) and, for the potentials, the element list, element reference
energies and energy scale of the training set (`meta`), so no training data are needed to use them. Units: eV and Å.

## Reproducing the paper

Raw data are not distributed here; download them from their sources and point `EQUICG_RAW` (default `data/raw`) to them
where noted. Commands are given for one GPU; the training scripts also run with `torchrun --nproc_per_node N`.

### 1. Property prediction of molecular crystals (Table 1, Fig. 2)

Data: the six fine-tuning datasets and their train/validation/test splits (`dataset_split.json`) released with MCRT
(Feng et al.). Each dataset directory holds the CIF files, a csv of labels (`--csv`, a file name in that directory) and
`dataset_split.json`.

```bash
# grains = molecules from covalent bonds; one cache per task (LE_all = Tall_LE_dataset, LE_T2 = T2_dataset,
# LE_T2A = T2A_dataset, MC = CH4_capacity_dataset, MD = CH4_diffusivity_dataset, CM = charge_mobility_dataset)
python scripts/property/prop_build.py --data <MCRT>/<DIR> --csv <labels>.csv --task <TASK> \
    --out data/prop/<TASK>/cache.pt
# training (paper: --epochs 500 for LE_T2A and CM, 300 for MC, MD and LE_T2, 150 for LE_all)
python scripts/property/train_prop.py --cache data/prop/<TASK>/cache.pt --out runs/prop/<TASK> --epochs <E> \
    --bs 12 --lr 1e-3 --C 128 --lmax 2 --n_intra 5 --n_inter 5 --r_inter 21 --r_contact 5 --n_contact 2 --workers 6
```

The model with the lowest validation error is saved as `best.pt` and evaluated on the test set at the end
(`test_predictions.csv`, `result.json`).

### 2. Bespoke interatomic potentials (Fig. 3)

Data: the EC/EMC and RDX training sets released with Kang et al. (figshare, doi 10.6084/m9.figshare.28914470; extxyz
with per-atom grain ids in the column `grain_num`).

```bash
python scripts/mlip/extxyz_to_cache.py --train <RAW>/RDX_training_data_set/RDX_mol_octa2.extxyz --val_frac 0.1 --seed 0 --out data/rdx
python scripts/mlip/extxyz_to_cache.py --train <RAW>/EC_EMC_training_set/train.extxyz --val <RAW>/EC_EMC_training_set/valid.extxyz --out data/ec_emc
```

Training has two stages: an MAE loss from random initialization, then an RMSE loss starting from the best model of the
first stage. Common settings:

```bash
COMMON="--C 32 --lmax 1 --n_intra 2 --n_inter 2 --n_contact 1 --r_intra 5.0 --r_contact 5.0 --contact_energy \
  --geo_attn --geo_iters 1 --geo_scaled --geo_eps 0.1 --atom_energy --train_ref --force_weight 1.0 --warmup 1 --workers 3"
# stage 1 (MAE loss)
python scripts/mlip/train.py --cache data/rdx/train.pt --val_cache data/rdx/val.pt --ckpt runs/rdx/ckpt.pt \
    $COMMON --r_inter 14.0 --bs 4 --lr 1e-3 --epochs 300
python scripts/mlip/train.py --cache data/ec_emc/train.pt --val_cache data/ec_emc/val.pt --ckpt runs/ec_emc/ckpt.pt \
    $COMMON --r_inter 10.0 --bs 16 --lr 1e-3 --epochs 60
# stage 2 (RMSE loss)
python scripts/mlip/train.py --cache data/rdx/train.pt --val_cache data/rdx/val.pt --ckpt runs/rdx_rmse/ckpt.pt \
    --init runs/rdx/ckpt.pt.best $COMMON --r_inter 14.0 --bs 4 --lr 5e-4 --epochs 300 --loss rmse
python scripts/mlip/train.py --cache data/ec_emc/train.pt --val_cache data/ec_emc/val.pt --ckpt runs/ec_emc_rmse/ckpt.pt \
    --init runs/ec_emc/ckpt.pt.best $COMMON --r_inter 10.0 --bs 16 --lr 5e-4 --epochs 40 --loss rmse
```

Evaluation, speed and stability:

```bash
python scripts/mlip/evaluate.py --ckpt checkpoints/mlip/rdx.pt --cache data/rdx/val.pt --out eval_val.json
python scripts/mlip/bench_speed.py --ckpt checkpoints/mlip/rdx.pt --cache data/rdx/val.pt --reps 1,2,3 --cg_fast --out bench.json
python scripts/mlip/run_nve.py --ckpt checkpoints/mlip/rdx.pt --cache data/rdx/val.pt --reps 3,4,2 --T 300 --dt 0.5 \
    --nvt_ps 10 --nve_ps 100 --out runs/rdx_nve          # EC/EMC: --reps 2,3,5
```

`evaluate.py` reports the energy error per atom (meV/atom) and the force error per component (meV/Å).

### 3. Universal potential for polymers (Fig. 4)

Data: OPoly26 (Levine et al.; read with fairchem). Neutral singlet frames are converted into streamed chunks with
per-atom forces; grains are bonded fragments of the chains (monomers), which are then cut until every grain in contact
with another grain has another grain centre within 14.5 Å.

```bash
# monomer catalogue and grain labels
python scripts/polymer/opoly_catalog.py catalog.json <OPOLY26>/train/data*.aselmdb
python scripts/polymer/opoly_label_shard.py <OPOLY26>/train/<shard>.aselmdb labels/<shard>.npz --catalog catalog.json
# conversion (per shard and split) and element reference energies (checkpoint selection: 4,000 frames drawn at random from the OPoly26 validation split, which are also part of the evaluation set)
python scripts/polymer/opoly_convert.py <OPOLY26>/<split>/<shard>.aselmdb <labels> data/opoly26_mlip/<split>
python scripts/polymer/opoly_refs.py data/opoly26_mlip/train data/opoly26_mlip/val data/opoly26_mlip --n_val 4000
# cut large or elongated grains
python scripts/polymer/resplit_grains.py train data/opoly26_mlip/train/chunks data/opoly26_mlip_split/train/chunks 16
python scripts/polymer/resplit_grains.py val data/opoly26_mlip/val.pt data/opoly26_mlip_split/val.pt
ln -s ../../opoly26_mlip/train/forces data/opoly26_mlip_split/train/forces
cp data/opoly26_mlip/ref.pt data/opoly26_mlip_split/
```

Training has four stages, each starting from the best model of the previous one (`D` = data directory):

```bash
ARCH="--lmax_intra 1 --lmax_inter 1 --n_intra 3 --n_inter 2 --C 64 --geo_attn --geo_scaled --atom_energy --geo_eps 0.1 \
  --r_contact 5.0 --n_contact 1 --contact_energy --r_intra 5.0 --r_inter 15.0 --bs 32 --chunks_per_epoch 20 --slices 2 \
  --log_every 500"
data() { echo "--cache $1/ref.pt --val_cache $1/val.pt --val_force_cache $1/val.pt --stream_dir $1/train/chunks --forces_dir $1/train/forces"; }
# 1. random initialization, force weight 0.1
python scripts/mlip/train.py $(data data/opoly26_mlip) --ckpt runs/op1/ckpt.pt $ARCH --lr 2e-3 --warmup 2 --force_weight 0.1 --passes 6
# 2. force weight 1
python scripts/mlip/train.py $(data data/opoly26_mlip) --ckpt runs/op2/ckpt.pt $ARCH --lr 5e-4 --warmup 1 --force_weight 1.0 --passes 3 \
    --init runs/op1/ckpt.pt.best
# 3. cut grains
python scripts/mlip/train.py $(data data/opoly26_mlip_split) --ckpt runs/op3/ckpt.pt $ARCH --lr 5e-4 --warmup 1 --force_weight 1.0 --passes 3 \
    --init runs/op2/ckpt.pt.best
# 4. trainable element reference energies
python scripts/mlip/train.py $(data data/opoly26_mlip_split) --ckpt runs/op4/ckpt.pt $ARCH --lr 2e-4 --warmup 1 --force_weight 1.0 --passes 2 \
    --train_ref --init runs/op3/ckpt.pt.best
```

Evaluation on the 191,611 neutral singlet frames of the OPoly26 validation set, by polymer category:

```bash
python scripts/polymer/build_opoly_val_eval.py --official <OPOLY26>/val --cache data/opoly26_mlip/val/chunks \
    --out data/opoly26_mlip/val_eval --nproc 8          # -> val_eval_orig.pt, val_eval_split.pt (re-split grains)
python scripts/polymer/eval_opoly_categories.py --models EquiCG=checkpoints/mlip/opoly26.pt --data data/opoly26_mlip/val_eval \
    --out runs/opoly_val_categories
```

### 4. Diffusion models for MOFs (Table 2, Fig. 5)

Data: BW-DB (Boyd et al.) with the train/validation/test split of MOFFlow (Kim et al., Zenodo 15187230), placed as
`$EQUICG_RAW/bwdb/MOF_database.tar.gz` and `$EQUICG_RAW/mofflow/{train,val,test}_processed.pkl.gz`. The test structures of
Table 2 are those of the AtomMOF benchmark (its BW-DB test split, `bwdb_test.lmdb`).

**Decomposition and block library.** Every structure is decomposed into metal clusters and organic linkers, and a
library of building-block geometries is built from the training set:

```bash
python scripts/mof/build_mof_rigid.py --db mofflow --out data/mof_mf2                 # decomposition (CPU)
python scripts/mof/add_chirality.py --src data/mof_mf2/mofflow_<split>_rigid.pt --out data/mof_mf2/mofflow_<split>_rigid_h.pt
python scripts/mof/build_block_library.py names --dir data/mof_mf2
python scripts/mof/build_block_library.py library --dir data/mof_mf2                   # -> data/mof_mf2/block_library.pt
```

**Rigid model data** (library geometries with RDKit-refined linkers, hydrogen atoms removed):

```bash
python scripts/mof/collect_linkers.py --out data/mof_lib2/linkers_in.npz \
    --src data/mof_mf2/mofflow_train_rigid.pt data/mof_mf2/mofflow_val_rigid.pt data/mof_mf2/mofflow_test_rigid_h.pt
python scripts/mof/rdkit_linkers.py data/mof_lib2/linkers_in.npz data/mof_lib2/linkers_rdkit.npz
for s in train val; do
  python scripts/mof/library_trainset.py --lib data/mof_mf2/block_library.pt --rdkit data/mof_lib2/linkers_rdkit.npz --strict \
      --src data/mof_mf2/mofflow_${s}_rigid.pt --out data/mof_lib2/${s}_rigid.pt --keep_true
  python scripts/mof/add_chirality.py --src data/mof_lib2/${s}_rigid.pt --out data/mof_lib2/${s}_rigid_h.pt
  python scripts/mof/library_trainset.py --add_disp data/mof_lib2/${s}_rigid_h.pt --out data/mof_lib2/${s}_rigid_hd.pt
  python scripts/mof/strip_h.py data/mof_lib2/${s}_rigid_hd.pt data/mof_lib2_noH/${s}_rigid_hd.pt
done
```

**Torsion model data** (library geometries, torsion-fitted templates and binding environments, hydrogen-free):

```bash
for s in train val; do
  python scripts/mof/library_trainset.py --lib data/mof_mf2/block_library.pt --src data/mof_mf2/mofflow_${s}_rigid.pt \
      --out data/mof_libtraindisp/${s}_rigid.pt --keep_true
  python scripts/mof/add_chirality.py --src data/mof_libtraindisp/${s}_rigid.pt --out data/mof_libtraindisp/${s}_rigid_h.pt
  python scripts/mof/library_trainset.py --add_disp data/mof_libtraindisp/${s}_rigid_h.pt --out data/mof_libtraindisp/${s}_rigid_hd.pt
  python scripts/mof/strip_h.py data/mof_libtraindisp/${s}_rigid_hd.pt data/mof_libtraindisp_noH/${s}_rigid_hd.pt
  python scripts/mof/torsion_trainset.py --src data/mof_libtraindisp_noH/${s}_rigid_hd.pt --out data/mof_libtors_noH/${s}_rigid_ht.pt
done
python scripts/mof/binding_env.py --train data/mof_libtraindisp_noH/train_rigid_hd.pt --out data/mof_libtors_noH/binding_env.pt \
    --apply data/mof_libtraindisp_noH/train_rigid_hd.pt data/mof_libtraindisp_noH/val_rigid_hd.pt <test set>
```

**Training** (`--rigid` data for the rigid model; `--tors --bind` for the torsion model):

```bash
ARCH="--arch1b --C 128 --lmax 2 --n_inter 5 --r_inter 20 --r_atom 6 --atom_scratch 3 --atom_rcut 5.5 \
  --lat_rate 28.57 --lat_sched loglin --no_mirror --contact_t --wH 0 --bs 32 --lr 1e-3 --epochs 300 --warmup 2 --log_every 200"
python scripts/mof/train_diff.py --train data/mof_lib2_noH/train_rigid_hd.pt --val data/mof_lib2_noH/val_rigid_hd.pt \
    --ckpt runs/mof/rigid/ckpt.pt $ARCH
python scripts/mof/train_diff.py --train data/mof_libtors_noH/train_rigid_ht.pt --val data/mof_libtors_noH/val_rigid_ht.pt \
    --ckpt runs/mof/torsion/ckpt.pt $ARCH --tors --bind data/mof_libtors_noH/binding_env.pt
```

The paper's rigid model is the parameter average (EMA 0.999) of the epoch with the lowest validation loss (epoch 145).

The paper's torsion model also puts torsion noise on the rotatable bonds of metal clusters with at least four atoms and
residual noise on the atoms of metal clusters with more than one atom (`--nodes`), with separate atom-level heads for the
clusters. It starts from the torsion model above (its best epoch, 182) and is trained in two stages, with torsion data
that include the cluster torsions:

```bash
for s in train val; do
  python scripts/mof/torsion_trainset.py --nodes --src data/mof_libtraindisp_noH/${s}_rigid_hd.pt --out data/mof_libtors_noH_nodes/${s}_rigid_ht.pt
done
NODES="--tors --nodes --bind data/mof_libtors_noH/binding_env.pt \
  --train data/mof_libtors_noH_nodes/train_rigid_ht.pt --val data/mof_libtors_noH_nodes/val_rigid_ht.pt"
# stage 1: only the new cluster heads, 5 epochs
python scripts/mof/train_diff.py $ARCH $NODES --ckpt runs/mof/torsion_nodes/stage1/ckpt.pt \
    --init runs/mof/torsion/ckpt.pt.best --train_new_only --lr 1e-3 --warmup 1 --epochs 5
# stage 2: all parameters, lr 3e-4 with a cosine schedule over 55 epochs; the paper model is epoch 11 (the twelfth),
# after which the run was stopped
python scripts/mof/train_diff.py $ARCH $NODES --ckpt runs/mof/torsion_nodes/stage2/ckpt.pt \
    --init runs/mof/torsion_nodes/stage1/ckpt.pt.best --lr 3e-4 --warmup 1 --epochs 55
```
(`$ARCH` sets `--lr 1e-3 --epochs 300 --warmup 2`; the later options override them.) The model without cluster noise
(10.0 M parameters, epoch 182) matches 30.3% / 54.2% of the test structures at stol 0.5 with one / five samples; the
model with cluster noise (`checkpoints/mof/torsion.pt`) matches 30.4% / 54.4%.

**Test set.** The AtomMOF test structures are matched to BW-DB entries, decomposed with the same library and stripped
of hydrogen atoms (`atommof_testset.py`, `apply_library.py`, `add_chirality.py`, `strip_h.py`; structures that are not
in our decomposed set are added with `atommof_missing.py`, `atommof_rest_extract.py`, `amrest_build.py`,
`bind_merge.py` and `amrest_merge.py`). Each step writes a selection file used by `mof_eval.py`.

**Sampling and evaluation** (5 samples per structure, 1,000 denoising steps; match rates with the structure matcher of
pymatgen at site tolerances 0.3 and 0.5):

```bash
python scripts/mof/mof_eval.py sample --ckpt checkpoints/mof/torsion.pt --sel_from <selection.json> --k 5 --bs 200 \
    --bind data/mof_libtors_noH/binding_env.pt --out runs/mof_eval/torsion        # add --part i --nparts n to split the work
python scripts/mof/mof_eval.py eval --out runs/mof_eval/torsion
python scripts/mof/mof_eval_merge.py runs/mof_eval/torsion                      # parts -> one result
python scripts/mof/am_full_summary.py runs/mof_eval/torsion runs/mof_eval/torsion_added summary.md
```

## Citation

```bibtex
@article{equicg,
  title   = {Universal coarse-grained models with equivariant embeddings},
  author  = {},
  journal = {},
  year    = {2026}
}
```

## License

MIT (see `LICENSE`).
