import argparse
import os
import sys
import timeit
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.optim as optim
from sklearn.metrics import auc, precision_recall_curve, precision_score, recall_score, roc_auc_score

from dhf_dti.data.loader import data_load, source_count
from dhf_dti.models import DHFDTI


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate DHF-DTI.")
    parser.add_argument("--protocol", default="D_to_D", help="Dataset protocol, e.g. D_to_D or B_D_H_to_C.")
    parser.add_argument("--data-select", dest="protocol", help="Deprecated alias for --protocol.")
    parser.add_argument("--data-root", default=None, help="Processed dataset root. Defaults to DATA_ROOT or data/processed.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for metrics and checkpoints.")
    parser.add_argument("--setting", default=None, help="Experiment name used in output files.")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.07)
    parser.add_argument("--lr-decay", type=float, default=0.5)
    parser.add_argument("--decay-interval", type=int, default=5)
    parser.add_argument("--layer-gnn", type=int, default=3)
    parser.add_argument("--source-number", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--protein-lm-dim", type=int, default=2560)
    parser.add_argument("--drug-lm-dim", type=int, default=768)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--device", default=None, help="Torch device, e.g. cuda:0 or cpu. Defaults to CUDA if available.")
    parser.add_argument("--cuda-visible-devices", default=None, help="Optional CUDA_VISIBLE_DEVICES value.")
    return parser.parse_args()


def pack(
    molecule_words,
    molecule_atoms,
    molecule_adjs,
    proteins,
    sequences,
    smiles,
    labels,
    protein_lms,
    drug_lms,
    device,
    protein_lm_dim,
    drug_lm_dim,
    sources=None,
):
    proteins_len = 1200
    words_len = 100
    protein_lm_len = 1200
    drug_lm_len = 100
    batch_size = len(molecule_atoms)

    molecule_words_new = torch.zeros((batch_size, words_len), dtype=torch.long, device=device)
    for i, molecule_word in enumerate(molecule_words):
        molecule_word_len = min(molecule_word.shape[0], words_len)
        molecule_words_new[i, :molecule_word_len] = molecule_word[:molecule_word_len].long()

    atoms_len = max(atom.shape[0] for atom in molecule_atoms)
    molecule_atoms_new = torch.zeros((batch_size, atoms_len, 75), dtype=torch.float32, device=device)
    for i, atom in enumerate(molecule_atoms):
        atom_len = atom.shape[0]
        molecule_atoms_new[i, :atom_len, :] = atom.float()

    molecule_adjs_new = torch.zeros((batch_size, atoms_len, atoms_len), dtype=torch.float32, device=device)
    for i, adj in enumerate(molecule_adjs):
        atom_len = adj.shape[0]
        adj = adj.float() + torch.eye(atom_len, device=device)
        molecule_adjs_new[i, :atom_len, :atom_len] = adj

    proteins_new = torch.zeros((batch_size, proteins_len), dtype=torch.long, device=device)
    for i, protein in enumerate(proteins):
        protein_len = min(protein.shape[0], proteins_len)
        proteins_new[i, :protein_len] = protein[:protein_len].long()

    protein_lm = torch.zeros((batch_size, protein_lm_len, protein_lm_dim), dtype=torch.float32, device=device)
    molecule_lm = torch.zeros((batch_size, drug_lm_len, drug_lm_dim), dtype=torch.float32, device=device)
    for i in range(batch_size):
        protein_feature = torch.as_tensor(protein_lms[sequences[i]], dtype=torch.float32, device=device)
        drug_feature = torch.as_tensor(drug_lms[smiles[i]], dtype=torch.float32, device=device)
        protein_len = min(protein_feature.shape[0], protein_lm_len)
        drug_len = min(drug_feature.shape[0], drug_lm_len)
        protein_dim = min(protein_feature.shape[1], protein_lm_dim)
        drug_dim = min(drug_feature.shape[1], drug_lm_dim)
        protein_lm[i, :protein_len, :protein_dim] = protein_feature[:protein_len, :protein_dim]
        molecule_lm[i, :drug_len, :drug_dim] = drug_feature[:drug_len, :drug_dim]

    labels_new = torch.zeros(batch_size, dtype=torch.long, device=device)
    for i, label in enumerate(labels):
        labels_new[i] = label.long().view(-1)[0]

    sources_new = torch.zeros(batch_size, dtype=torch.long, device=device)
    if sources is not None:
        for i, source in enumerate(sources):
            sources_new[i] = source.long().view(-1)[0]

    return (
        molecule_words_new,
        molecule_atoms_new,
        molecule_adjs_new,
        proteins_new,
        protein_lm,
        molecule_lm,
        labels_new,
        sources_new,
    )


class Trainer:
    def __init__(self, model, batch_size, lr, weight_decay, device, protein_lm_dim, drug_lm_dim):
        self.model = model
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.batch_size = batch_size
        self.device = device
        self.protein_lm_dim = protein_lm_dim
        self.drug_lm_dim = drug_lm_dim

    def train(self, dataset, protein_lms, drug_lms, epoch):
        np.random.shuffle(dataset)
        n_samples = len(dataset)
        loss_total = 0.0
        self.model.train()
        self.optimizer.zero_grad()

        batch = [[], [], [], [], [], [], [], []]
        for i, data in enumerate(dataset, start=1):
            for bucket, item in zip(batch, data):
                bucket.append(item)

            if i % self.batch_size != 0 and i != n_samples:
                continue

            if len(batch[0]) <= 1:
                batch = [[], [], [], [], [], [], [], []]
                continue

            packed_batch = pack(
                *batch[:7],
                protein_lms,
                drug_lms,
                self.device,
                self.protein_lm_dim,
                self.drug_lm_dim,
                sources=batch[7],
            )
            loss = self.model(packed_batch, epoch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10)
            self.optimizer.step()
            self.optimizer.zero_grad()
            loss_total += loss.item()
            batch = [[], [], [], [], [], [], [], []]

        return loss_total


class Tester:
    def __init__(self, model, batch_size, device, protein_lm_dim, drug_lm_dim):
        self.model = model
        self.batch_size = batch_size
        self.device = device
        self.protein_lm_dim = protein_lm_dim
        self.drug_lm_dim = drug_lm_dim

    def test(self, dataset, protein_lms, drug_lms):
        n_samples = len(dataset)
        true_labels, pred_labels, pred_scores = [], [], []
        pred_labels_lm, pred_scores_lm = [], []
        pred_labels_structure, pred_scores_structure = [], []
        batch = [[], [], [], [], [], [], []]
        self.model.eval()

        with torch.no_grad():
            for i, data in enumerate(dataset, start=1):
                for bucket, item in zip(batch, data):
                    bucket.append(item)

                if i % self.batch_size != 0 and i != n_samples:
                    continue

                packed_batch = pack(
                    *batch,
                    protein_lms,
                    drug_lms,
                    self.device,
                    self.protein_lm_dim,
                    self.drug_lm_dim,
                )
                correct_labels, ys1, ys2, ys3, _, _, _ = self.model(packed_batch, train=False)
                correct_labels = correct_labels.cpu().numpy()
                ys1 = ys1.cpu().numpy()
                ys2 = ys2.cpu().numpy()
                ys3 = ys3.cpu().numpy()

                true_labels.extend(correct_labels)
                pred_labels.extend(np.argmax(ys1, axis=1))
                pred_scores.extend(ys1[:, 1])
                pred_labels_lm.extend(np.argmax(ys2, axis=1))
                pred_scores_lm.extend(ys2[:, 1])
                pred_labels_structure.extend(np.argmax(ys3, axis=1))
                pred_scores_structure.extend(ys3[:, 1])
                batch = [[], [], [], [], [], [], []]

        roc_auc = roc_auc_score(true_labels, pred_scores)
        roc_auc_lm = roc_auc_score(true_labels, pred_scores_lm)
        roc_auc_structure = roc_auc_score(true_labels, pred_scores_structure)
        precision = precision_score(true_labels, pred_labels)
        recall = recall_score(true_labels, pred_labels)
        precision_curve, recall_curve, _ = precision_recall_curve(true_labels, pred_scores)
        aupr = auc(recall_curve, precision_curve)
        return roc_auc, precision, aupr, recall, roc_auc_lm, roc_auc_structure

    def save_aucs(self, aucs, filename):
        with open(filename, "a", encoding="utf-8") as handle:
            handle.write("\t".join(map(str, aucs)) + "\n")

    def save_model(self, model, filename):
        torch.save(model.state_dict(), filename)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True


def build_device(args):
    if args.cuda_visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    if args.device:
        return torch.device(args.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    args = parse_args()
    device = build_device(args)
    setup_seed(args.seed)
    setting = args.setting or f"{args.protocol}_dhf_dti"
    output_dir = Path(args.output_dir)
    result_dir = output_dir / "result"
    model_dir = output_dir / "model"
    result_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {device}")
    dataset_train, dataset_test, protein_lms, drug_lms = data_load(
        args.protocol,
        device,
        data_root=args.data_root,
        seed=args.seed,
    )
    inferred_source_number = source_count(args.protocol)
    source_number = args.source_number or inferred_source_number

    model = DHFDTI(
        layer_gnn=args.layer_gnn,
        source_number=source_number,
        device=device,
        dropout=args.dropout,
        protein_lm_dim=args.protein_lm_dim,
        drug_lm_dim=args.drug_lm_dim,
    ).to(device)
    trainer = Trainer(
        model,
        args.batch_size,
        args.lr,
        args.weight_decay,
        device,
        args.protein_lm_dim,
        args.drug_lm_dim,
    )
    tester = Tester(model, args.batch_size, device, args.protein_lm_dim, args.drug_lm_dim)

    auc_file = result_dir / f"AUCs--{setting}.txt"
    model_file = model_dir / setting
    header = "Epoch\tTime(sec)\tLoss_train\tAUC_test\tPrecision_test\tAUPR_test\tRecall_test\tAUC_LM\tAUC_Structure"
    with open(auc_file, "w", encoding="utf-8") as handle:
        handle.write(header + "\n")

    print("Training...")
    print(header)
    start = timeit.default_timer()
    best_auc = 0.0
    for epoch in range(1, args.epochs):
        if epoch % args.decay_interval == 0:
            trainer.optimizer.param_groups[0]["lr"] *= args.lr_decay

        loss_train = trainer.train(dataset_train, protein_lms, drug_lms, epoch)
        auc_test, precision_test, aupr_test, recall_test, auc_lm, auc_structure = tester.test(
            dataset_test,
            protein_lms,
            drug_lms,
        )
        elapsed = timeit.default_timer() - start
        aucs = [epoch, elapsed, loss_train, auc_test, precision_test, aupr_test, recall_test, auc_lm, auc_structure]
        tester.save_aucs(aucs, auc_file)
        print("\t".join(map(str, aucs)))
        if best_auc < auc_test:
            best_auc = auc_test
            tester.save_model(model, model_file)


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("spawn", force=True)
    main()
