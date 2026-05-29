from pathlib import Path
import os
import pickle

import numpy as np
import torch


DEFAULT_DATA_ROOT = Path("data/processed").resolve()

PROTOCOLS = {
    "B_to_B": (["BindingDB"], ["BindingDB"]),
    "D_to_D": (["DrugBank"], ["DrugBank"]),
    "H_to_H": (["Human"], ["Human"]),
    "C_to_C": (["C.elegans"], ["C.elegans"]),
    "C_to_H": (["C.elegans"], ["Human"]),
    "H_to_C": (["Human"], ["C.elegans"]),
    "B_D_H_to_C": (["BindingDB", "DrugBank", "Human"], ["C.elegans"]),
    "B_D_C_to_H": (["BindingDB", "DrugBank", "C.elegans"], ["Human"]),
    "B_H_C_to_D": (["BindingDB", "Human", "C.elegans"], ["DrugBank"]),
    "D_H_C_to_B": (["DrugBank", "Human", "C.elegans"], ["BindingDB"]),
}

DATASET_ALIASES = {
    "drugbank": "DrugBank",
    "drug_bank": "DrugBank",
    "human": "Human",
    "celegans": "C.elegans",
    "c.elegans": "C.elegans",
    "bindingdb": "BindingDB",
    "binding_db": "BindingDB",
}


def get_data_root(data_root=None):
    if data_root is not None:
        return Path(data_root).expanduser().resolve()
    return Path(os.getenv("DATA_ROOT", DEFAULT_DATA_ROOT)).expanduser().resolve()


def canonical_dataset_name(dataset):
    return DATASET_ALIASES.get(dataset.lower(), dataset)


def protocol_datasets(data_select):
    if data_select not in PROTOCOLS:
        valid = ", ".join(sorted(PROTOCOLS))
        raise ValueError(f"Unknown protocol '{data_select}'. Valid protocols: {valid}")
    return PROTOCOLS[data_select]


def source_count(data_select):
    train_list, _ = protocol_datasets(data_select)
    return len(train_list)


def load_tensor(file_path, dtype, device):
    data = np.load(str(file_path) + ".npy", allow_pickle=True)
    tensors = []
    for item in data:
        tensor = torch.as_tensor(item, dtype=dtype, device=device)
        tensors.append(tensor)
    return tensors


def load_split(dataset, split, device, data_root=None):
    dataset_dir = get_data_root(data_root) / canonical_dataset_name(dataset) / split
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Missing processed split directory: {dataset_dir}\n"
            "Run preprocess.py first or pass --data-root/DATA_ROOT to the processed data root."
        )

    molecule_words = load_tensor(dataset_dir / "molecule_words", torch.long, device)
    molecule_atoms = load_tensor(dataset_dir / "molecule_atoms", torch.float32, device)
    molecule_adjs = load_tensor(dataset_dir / "molecule_adjs", torch.float32, device)
    proteins = load_tensor(dataset_dir / "proteins", torch.long, device)
    sequences = np.load(dataset_dir / "sequences.npy", allow_pickle=True)
    smiles = np.load(dataset_dir / "smiles.npy", allow_pickle=True)

    labels = load_tensor(dataset_dir / "interactions", torch.long, device)

    with open(dataset_dir / "p_LM.pkl", "rb") as protein_file:
        protein_lm = pickle.load(protein_file)

    with open(dataset_dir / "d_LM.pkl", "rb") as drug_file:
        drug_lm = pickle.load(drug_file)

    return (
        molecule_words,
        molecule_atoms,
        molecule_adjs,
        proteins,
        sequences,
        smiles,
        protein_lm,
        drug_lm,
        labels,
    )


def shuffle_dataset(dataset, seed):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(dataset))
    return [dataset[index] for index in indices]


def source_ids(source_id, length, device):
    return [torch.tensor(source_id, dtype=torch.long, device=device) for _ in range(length)]


def merge(train_list, test_list, device, data_root=None, seed=1234):
    train_parts = {
        "molecule_words": [],
        "molecule_atoms": [],
        "molecule_adjs": [],
        "proteins": [],
        "sequences": [],
        "smiles": [],
        "labels": [],
        "sources": [],
    }
    test_parts = {
        "molecule_words": [],
        "molecule_atoms": [],
        "molecule_adjs": [],
        "proteins": [],
        "sequences": [],
        "smiles": [],
        "labels": [],
    }
    protein_lms, drug_lms = {}, {}

    for source_id, dataset in enumerate(train_list):
        (
            molecule_words,
            molecule_atoms,
            molecule_adjs,
            proteins,
            sequences,
            smiles,
            protein_lm,
            drug_lm,
            labels,
        ) = load_split(dataset, "train", device, data_root)

        train_parts["molecule_words"].extend(molecule_words)
        train_parts["molecule_atoms"].extend(molecule_atoms)
        train_parts["molecule_adjs"].extend(molecule_adjs)
        train_parts["proteins"].extend(proteins)
        train_parts["sequences"].extend(sequences)
        train_parts["smiles"].extend(smiles)
        train_parts["labels"].extend(labels)
        train_parts["sources"].extend(source_ids(source_id, len(labels), device))
        protein_lms.update(protein_lm)
        drug_lms.update(drug_lm)

    for dataset in test_list:
        (
            molecule_words,
            molecule_atoms,
            molecule_adjs,
            proteins,
            sequences,
            smiles,
            protein_lm,
            drug_lm,
            labels,
        ) = load_split(dataset, "test", device, data_root)

        test_parts["molecule_words"].extend(molecule_words)
        test_parts["molecule_atoms"].extend(molecule_atoms)
        test_parts["molecule_adjs"].extend(molecule_adjs)
        test_parts["proteins"].extend(proteins)
        test_parts["sequences"].extend(sequences)
        test_parts["smiles"].extend(smiles)
        test_parts["labels"].extend(labels)
        protein_lms.update(protein_lm)
        drug_lms.update(drug_lm)

    train_dataset = list(
        zip(
            train_parts["molecule_words"],
            train_parts["molecule_atoms"],
            train_parts["molecule_adjs"],
            train_parts["proteins"],
            train_parts["sequences"],
            train_parts["smiles"],
            train_parts["labels"],
            train_parts["sources"],
        )
    )
    test_dataset = list(
        zip(
            test_parts["molecule_words"],
            test_parts["molecule_atoms"],
            test_parts["molecule_adjs"],
            test_parts["proteins"],
            test_parts["sequences"],
            test_parts["smiles"],
            test_parts["labels"],
        )
    )

    return (
        shuffle_dataset(train_dataset, seed),
        shuffle_dataset(test_dataset, seed),
        protein_lms,
        drug_lms,
    )


def data_load(data_select, device, data_root=None, seed=1234):
    train_list, test_list = protocol_datasets(data_select)
    return merge(train_list, test_list, device, data_root=data_root, seed=seed)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataset, test_dataset, _, _ = data_load("D_to_D", device)
    print(f"Train samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
