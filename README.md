# DHF-DTI

Official implementation of **DHF-DTI: A Dual-Modality Hybrid Fusion Framework for Drug-Target Interaction Prediction**.

## Structure

```text
src/dhf_dti/        # model and package code
scripts/            # preprocessing, splitting, training scripts
data/raw/           # raw dataset archives
data/processed/     # processed features
outputs/            # results and checkpoints
```

## Installation

```bash
pip install -r requirements.txt
```

RDKit can also be installed with conda:

```bash
conda install -c conda-forge rdkit
```

## Data Preparation

Split a raw dataset:

```bash
python scripts/split_dataset.py \
  --input data/raw/Drugbank/original/data.txt \
  --output-dir data/raw/Drugbank/split \
  --test-ratio 0.2
```

Preprocess a split:

```bash
python scripts/preprocess.py \
  --input data/raw/Drugbank/split/train.txt \
  --output-dir data/processed/DrugBank/train \
  --format drugbank
```

Use `--format standard` for rows like `SMILES sequence label`, and `--format drugbank` for rows like `id target_id SMILES sequence label`.

## Training

```bash
python scripts/train.py \
  --protocol D_to_D \
  --data-root data/processed \
  --output-dir outputs \
  --device cuda:0
```

Common protocols include `D_to_D`, `H_to_H`, `C_to_C`, `B_to_B`, `B_D_H_to_C`, `B_D_C_to_H`, `B_H_C_to_D`, and `D_H_C_to_B`.
