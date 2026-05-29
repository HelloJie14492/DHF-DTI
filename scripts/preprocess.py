import argparse
import pickle
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem.rdchem import BondType
from transformers import AutoModel, AutoTokenizer

from dhf_dti.features.graph import atom_features


BONDTYPE_TO_INT = defaultdict(
    lambda: 0,
    {
        BondType.SINGLE: 0,
        BondType.DOUBLE: 1,
        BondType.TRIPLE: 2,
        BondType.AROMATIC: 3,
    },
)

PROTEIN_DICT = {
    "A": 1,
    "C": 2,
    "B": 3,
    "E": 4,
    "D": 5,
    "G": 6,
    "F": 7,
    "I": 8,
    "H": 9,
    "K": 10,
    "M": 11,
    "L": 12,
    "O": 13,
    "N": 14,
    "Q": 15,
    "P": 16,
    "S": 17,
    "R": 18,
    "U": 19,
    "T": 20,
    "W": 21,
    "V": 22,
    "Y": 23,
    "X": 24,
    "Z": 25,
}

CHAR_SMI_SET = {
    "(": 1,
    ".": 2,
    "0": 3,
    "2": 4,
    "4": 5,
    "6": 6,
    "8": 7,
    "@": 8,
    "B": 9,
    "D": 10,
    "F": 11,
    "H": 12,
    "L": 13,
    "N": 14,
    "P": 15,
    "R": 16,
    "T": 17,
    "V": 18,
    "Z": 19,
    "\\": 20,
    "b": 21,
    "d": 22,
    "f": 23,
    "h": 24,
    "l": 25,
    "n": 26,
    "r": 27,
    "t": 28,
    "#": 29,
    "%": 30,
    ")": 31,
    "+": 32,
    "-": 33,
    "/": 34,
    "1": 35,
    "3": 36,
    "5": 37,
    "7": 38,
    "9": 39,
    "=": 40,
    "A": 41,
    "C": 42,
    "E": 43,
    "G": 44,
    "I": 45,
    "K": 46,
    "M": 47,
    "O": 48,
    "S": 49,
    "U": 50,
    "W": 51,
    "Y": 52,
    "[": 53,
    "]": 54,
    "a": 55,
    "c": 56,
    "e": 57,
    "g": 58,
    "i": 59,
    "m": 60,
    "o": 61,
    "s": 62,
    "u": 63,
    "y": 64,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess raw DTI files for DHF-DTI.")
    parser.add_argument("--input", required=True, help="Raw text file to preprocess.")
    parser.add_argument("--output-dir", required=True, help="Directory where processed files will be written.")
    parser.add_argument(
        "--format",
        choices=["standard", "drugbank"],
        default="standard",
        help=(
            "standard: SMILES sequence label; "
            "drugbank: id target_id SMILES sequence label."
        ),
    )
    parser.add_argument("--protein-model", default="facebook/esm2_t36_3B_UR50D")
    parser.add_argument("--drug-model", default="ibm/MoLFormer-XL-both-10pct")
    parser.add_argument("--max-protein-len", type=int, default=1024)
    parser.add_argument("--max-drug-len", type=int, default=512)
    parser.add_argument("--device", default=None, help="Torch device, e.g. cuda:0 or cpu.")
    parser.add_argument("--progress-interval", type=int, default=100)
    return parser.parse_args()


def build_device(device_arg=None):
    if device_arg:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def smile_to_graph(smile):
    molecule = Chem.MolFromSmiles(smile)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smile}")
    n_atoms = molecule.GetNumAtoms()
    atoms = [molecule.GetAtomWithIdx(i) for i in range(n_atoms)]
    adjacency = Chem.rdmolops.GetAdjacencyMatrix(molecule)
    node_features = np.array([atom_features(atom) for atom in atoms])
    return node_features, adjacency


def first_sequence(sequence):
    return np.array([PROTEIN_DICT.get(amino_acid, PROTEIN_DICT["X"]) for amino_acid in sequence])


def smiles_to_words(smiles):
    unknown = CHAR_SMI_SET["?"] if "?" in CHAR_SMI_SET else 0
    return np.array([CHAR_SMI_SET.get(char, unknown) for char in smiles])


def load_models(protein_model_name, drug_model_name, device):
    protein_tokenizer = AutoTokenizer.from_pretrained(protein_model_name, do_lower_case=False)
    protein_model = AutoModel.from_pretrained(protein_model_name).to(device).eval()
    drug_tokenizer = AutoTokenizer.from_pretrained(drug_model_name, trust_remote_code=True)
    drug_model = AutoModel.from_pretrained(drug_model_name, trust_remote_code=True).to(device).eval()
    return protein_tokenizer, protein_model, drug_tokenizer, drug_model


def parse_line(line, data_format):
    parts = line.strip().split()
    if data_format == "standard":
        if len(parts) < 3:
            raise ValueError(f"Expected at least 3 fields for standard format, got: {line}")
        smiles, sequence, label = parts[0], parts[1], parts[2]
    else:
        if len(parts) < 5:
            raise ValueError(f"Expected at least 5 fields for {data_format} format, got: {line}")
        smiles, sequence, label = parts[2], parts[3], parts[4]
    return smiles, sequence, label


def encode_protein(sequence, tokenizer, model, device):
    protein_input = tokenizer(
        sequence,
        add_special_tokens=True,
        padding=True,
        return_tensors="pt",
    )
    protein_input = {key: value.to(device) for key, value in protein_input.items()}
    with torch.no_grad():
        outputs = model(**protein_input)
    return outputs.last_hidden_state.squeeze(0).cpu().numpy()


def encode_drug(smiles, tokenizer, model, device, max_length):
    chem_input = tokenizer(
        smiles,
        add_special_tokens=True,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    )
    chem_input = {key: value.to(device) for key, value in chem_input.items()}
    with torch.no_grad():
        outputs = model(**chem_input)
    return outputs.last_hidden_state.squeeze(0).cpu().numpy()


def save_array(output_dir, name, values):
    np.save(output_dir / name, np.asarray(values, dtype=object))


def preprocess_file(
    input_file,
    output_dir,
    data_format,
    protein_tokenizer,
    protein_model,
    drug_tokenizer,
    drug_model,
    device,
    max_protein_len=1024,
    max_drug_len=512,
    progress_interval=100,
):
    input_file = Path(input_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_list = input_file.read_text(encoding="utf-8").strip().splitlines()
    data_list = [line for line in data_list if "." not in parse_line(line, data_format)[0]]
    total = len(data_list)

    molecule_atoms, molecule_adjs, molecule_words = [], [], []
    proteins, sequences, smiles_values, labels = [], [], [], []
    protein_lm, drug_lm = {}, {}

    for index, line in enumerate(data_list, start=1):
        if index % progress_interval == 0 or index == total:
            print(f"{index}/{total}")

        smiles, sequence, label = parse_line(line, data_format)
        sequence = sequence[:max_protein_len]
        sequences.append(sequence)
        smiles_values.append(smiles)

        if sequence not in protein_lm:
            protein_lm[sequence] = encode_protein(sequence, protein_tokenizer, protein_model, device)
        if smiles not in drug_lm:
            drug_lm[smiles] = encode_drug(smiles, drug_tokenizer, drug_model, device, max_drug_len)

        atom_feature, adj = smile_to_graph(smiles)
        molecule_atoms.append(atom_feature)
        molecule_adjs.append(adj)
        molecule_words.append(smiles_to_words(smiles))
        proteins.append(first_sequence(sequence))
        labels.append(np.array([float(label)]))

    with open(output_dir / "p_LM.pkl", "wb") as handle:
        pickle.dump(protein_lm, handle)
    with open(output_dir / "d_LM.pkl", "wb") as handle:
        pickle.dump(drug_lm, handle)

    save_array(output_dir, "molecule_words", molecule_words)
    save_array(output_dir, "molecule_atoms", molecule_atoms)
    save_array(output_dir, "molecule_adjs", molecule_adjs)
    save_array(output_dir, "proteins", proteins)
    save_array(output_dir, "sequences", sequences)
    save_array(output_dir, "smiles", smiles_values)
    save_array(output_dir, "interactions", labels)


def main():
    args = parse_args()
    device = build_device(args.device)
    print(f"Using device: {device}")
    models = load_models(args.protein_model, args.drug_model, device)
    preprocess_file(
        args.input,
        args.output_dir,
        args.format,
        *models,
        device,
        max_protein_len=args.max_protein_len,
        max_drug_len=args.max_drug_len,
        progress_interval=args.progress_interval,
    )
    print("Preprocessing finished.")


if __name__ == "__main__":
    main()
