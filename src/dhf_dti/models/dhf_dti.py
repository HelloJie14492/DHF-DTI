import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter

from dhf_dti.modules.attention import AttentionLayer, ProbAttention


class EncoderLayer(nn.Module):
    def __init__(self, in_channels, out_channels, growth_rate, groups, pad=7):
        super().__init__()
        kernel_size = 2 * pad + 1
        self.conv1 = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=1,
            groups=groups,
            padding=pad,
            bias=False,
        )
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(
            in_channels=out_channels,
            out_channels=growth_rate,
            kernel_size=kernel_size,
            stride=1,
            groups=groups,
            padding=pad,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        residual = self.relu(x)
        residual = self.conv1(residual)
        residual = self.bn2(residual)
        residual = self.relu(residual)
        residual = self.conv2(residual)
        return torch.cat([x, residual], dim=1)


class Encoder(nn.Module):
    def __init__(self, in_channels, out_channels, growth_rate, layers, groups, pad1=15, pad2=7):
        super().__init__()
        self.layers = layers
        self.relu = nn.ReLU(inplace=True)
        self.conv_in = nn.Conv1d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=2 * pad1 + 1,
            stride=1,
            padding=pad1,
            bias=False,
        )
        self.dense_cnn = nn.ModuleList(
            [
                EncoderLayer(
                    in_channels + growth_rate * layer_idx,
                    in_channels + (growth_rate // 2) * layer_idx,
                    growth_rate,
                    groups,
                    pad2,
                )
                for layer_idx in range(layers)
            ]
        )
        self.conv_out = nn.Conv1d(
            in_channels=in_channels + growth_rate * layers,
            out_channels=out_channels,
            kernel_size=2 * pad1 + 1,
            stride=1,
            padding=pad1,
            bias=False,
        )

    def forward(self, x):
        x = self.conv_in(x)
        for layer in self.dense_cnn:
            x = layer(x)
        x = self.relu(x)
        x = self.conv_out(x)
        return self.relu(x)


class DTLeNet(nn.Module):
    def __init__(self, hidden, classes, layers):
        super().__init__()
        self.cnns = nn.ModuleList(
            [nn.Conv1d(in_channels=hidden, out_channels=hidden, kernel_size=7, padding=3) for _ in range(layers)]
        )
        self.fc_layers = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.fc_down = nn.Linear(hidden, 128)
        self.fc_out = nn.Linear(128, classes)
        self.act = nn.ReLU()

    def forward(self, dti_feature):
        dti_feature = dti_feature.permute(0, 2, 1)
        for cnn in self.cnns:
            dti_feature = self.act(cnn(dti_feature)) + dti_feature
        dti_feature = dti_feature.permute(0, 2, 1)
        dti_feature = torch.mean(dti_feature, dim=1)
        branch_feature = dti_feature.clone()
        for fc_layer in self.fc_layers:
            dti_feature = self.act(fc_layer(dti_feature))
        dti_feature = self.fc_down(dti_feature)
        logits = self.fc_out(dti_feature)
        return logits, dti_feature, branch_feature


class GradientReverseLayer(nn.Module):
    def __init__(self, max_iter):
        super().__init__()
        self.iter_num = 0
        self.alpha = 10
        self.max_iter = max_iter

    def forward(self, inputs):
        self.iter_num += 1
        return inputs

    def coeff(self):
        return 2.0 / (1.0 + math.exp(-self.alpha * self.iter_num / self.max_iter)) - 1.0


class Discriminator(nn.Module):
    def __init__(self, source_number, device):
        super().__init__()
        self.fc1 = Parameter(torch.empty(256, 128))
        self.fc2 = Parameter(torch.empty(75, 128))
        self.fc3 = Parameter(torch.empty(128, source_number))
        self.drop_lm = nn.Dropout(0.0)
        self.drop_sty = nn.Dropout(0.0)
        self.drop = nn.Dropout(0.5)
        self.grl_layer = GradientReverseLayer(10000)
        self.grl_layer2 = GradientReverseLayer(100)
        self.source_number = source_number
        self.device = device
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.fc1)
        nn.init.xavier_uniform_(self.fc2)
        nn.init.xavier_uniform_(self.fc3)

    def forward(self, feature1, feature2):
        if self.source_number <= 2:
            return torch.zeros((feature1.shape[0], 1), device=self.device)

        adversarial_out1 = self.grl_layer(self.drop_lm(feature1.detach()))
        adversarial_out2 = self.grl_layer2(self.drop_sty(feature2))
        adversarial_out1 = torch.matmul(adversarial_out1, self.fc1)
        adversarial_out2 = torch.matmul(adversarial_out2, self.fc2)
        adversarial_out = adversarial_out2 * torch.sigmoid(adversarial_out1)
        adversarial_out = torch.matmul(self.drop(torch.relu(adversarial_out)), self.fc3)
        return adversarial_out


class SupervisedContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.3):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        device = features.device
        batch_size = features.size(0)
        labels = labels.contiguous().view(-1, 1)

        mask = torch.eq(labels, labels.T).float().to(device)
        mask.fill_diagonal_(0)
        valid = mask.sum(1) > 0
        if not valid.any():
            return torch.tensor(0.0, device=device)

        anchor_dot_contrast = torch.matmul(features, features.T) / self.temperature
        logits_max, _ = anchor_dot_contrast.max(dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        logits_mask = 1 - torch.eye(batch_size, device=device)
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-12)
        return -mean_log_prob_pos[valid].mean()


class SmoothLoss(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, logits, labels):
        confidence = 1 - self.smoothing
        logprobs = F.log_softmax(logits, dim=-1)
        nll_loss = -logprobs.gather(dim=-1, index=labels.unsqueeze(1)).squeeze(1)
        smooth_loss = -logprobs.mean(dim=-1)
        loss = confidence * nll_loss + self.smoothing * smooth_loss
        return loss.mean()


class CABFusion(nn.Module):
    def __init__(self, dropout=0.05):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.combine = nn.Linear(128 * 4, 128)
        self.drop = nn.Dropout(p=dropout)

    def forward(self, lm_feature, structure_feature):
        scale = torch.mean(lm_feature).abs() / (torch.mean(structure_feature).abs() + 1e-12)
        structure_feature_norm = structure_feature * scale
        fusion_stack = torch.cat((lm_feature.unsqueeze(1), structure_feature_norm.unsqueeze(1)), dim=1)
        fusion_gate = self.sigmoid(torch.mean(fusion_stack, dim=1))
        fusion_feature = torch.cat(
            (
                lm_feature,
                structure_feature,
                lm_feature * fusion_gate,
                structure_feature * fusion_gate,
            ),
            dim=1,
        )
        return self.combine(self.drop(fusion_feature))


class DHFDTI(nn.Module):
    def __init__(
        self,
        layer_gnn,
        device,
        source_number,
        protein_lm_dim=2560,
        drug_lm_dim=768,
        hidden1=256,
        hidden2=75,
        n_layers=1,
        attn_heads=1,
        dropout=0.0,
    ):
        super().__init__()
        self.device = device
        self.layer_gnn = layer_gnn
        self.hidden = hidden1
        self.n_layers = n_layers
        self.attn_heads = attn_heads
        self.source_number = source_number

        self.embed_protein = nn.Embedding(26, hidden2)
        self.w_drug = nn.ModuleList([nn.Linear(hidden2, hidden2) for _ in range(layer_gnn)])
        self.w_protein = nn.ModuleList([nn.Linear(hidden2, hidden2) for _ in range(layer_gnn)])
        self.gnn_act = nn.GELU()
        self.graph_conv = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=hidden2,
                    out_channels=hidden2,
                    kernel_size=3,
                    padding=1,
                    groups=hidden2,
                    bias=False,
                )
                for _ in range(layer_gnn)
            ]
        )
        self.encoder_protein_gnn = Encoder(hidden2, hidden2, 15, 5, groups=1, pad1=15, pad2=7)
        self.bn_a = nn.ModuleList([nn.BatchNorm1d(hidden2) for _ in range(layer_gnn)])
        self.bn_b = nn.ModuleList([nn.BatchNorm1d(hidden2) for _ in range(layer_gnn)])
        self.bn_c = nn.ModuleList([nn.BatchNorm1d(hidden2) for _ in range(layer_gnn)])
        self.bn_d = nn.ModuleList([nn.BatchNorm1d(hidden2) for _ in range(layer_gnn)])

        self.encoder_protein_lm = Encoder(protein_lm_dim, hidden1, 128, 3, groups=64, pad1=7, pad2=3)
        self.encoder_drug_lm = Encoder(drug_lm_dim, hidden1, 128, 3, groups=32, pad1=7, pad2=3)
        self.attention_blocks = nn.ModuleList(
            [
                AttentionLayer(ProbAttention(None, 3, 0), hidden1, attn_heads),
                AttentionLayer(ProbAttention(None, 5, 0), hidden1, attn_heads),
            ]
        )

        self.softmax_protein_to_drug = nn.Softmax(-1)
        self.softmax_drug_to_protein = nn.Softmax(-1)
        self.dropout = nn.Dropout(p=dropout)
        self.fusion = CABFusion(dropout=dropout)
        self.fc_out_lm = DTLeNet(hidden1, 2, 3)
        self.fc_out_structure = DTLeNet(hidden2, 2, 3)
        self.dti_feature_layers = nn.ModuleList([nn.Linear(128, 128) for _ in range(2)])
        self.act = nn.ReLU()
        self.dti_predictor = nn.Linear(128, 2)
        self.discriminator = Discriminator(source_number, device)
        self.lamda = Parameter(torch.tensor([0.8, 0.1, 0.1], dtype=torch.float32))
        self.sup_con_loss = SupervisedContrastiveLoss(temperature=0.3)

    def style_extract(self, drug_feature, drug_adj, protein_feature, layer):
        for i in range(layer):
            drug_state = self.gnn_act(self.w_drug[i](drug_feature))
            protein_state = self.gnn_act(self.w_protein[i](protein_feature))
            protein_graph = self.bn_a[i](self.graph_conv[i](protein_state.permute(0, 2, 1))).permute(0, 2, 1)
            protein_to_drug = torch.matmul(protein_feature, drug_feature.permute(0, 2, 1))
            drug_context = self.bn_b[i](
                torch.matmul(self.softmax_protein_to_drug(protein_to_drug), drug_state).permute(0, 2, 1)
            ).permute(0, 2, 1)
            drug_graph = self.bn_c[i](torch.matmul(drug_adj, drug_state).permute(0, 2, 1)).permute(0, 2, 1)
            drug_to_protein = torch.matmul(drug_feature, protein_feature.permute(0, 2, 1))
            protein_context = self.bn_d[i](
                torch.matmul(self.softmax_drug_to_protein(drug_to_protein), protein_state).permute(0, 2, 1)
            ).permute(0, 2, 1)
            protein_feature = protein_graph + drug_context + protein_feature
            drug_feature = drug_graph + protein_context + drug_feature
        return torch.cat((protein_feature, drug_feature), dim=1)

    def _forward_features(self, inputs):
        molecule_smiles, molecule_atoms, molecule_adjs, proteins, protein_lm, molecule_lm = inputs
        batch_size = molecule_smiles.shape[0]

        protein_lm_feature = self.encoder_protein_lm(protein_lm.permute(0, 2, 1)).permute(0, 2, 1)
        molecule_lm_feature = self.encoder_drug_lm(molecule_lm.permute(0, 2, 1)).permute(0, 2, 1)
        dti_lm_feature = torch.cat((protein_lm_feature, molecule_lm_feature), dim=1)
        protein_attention = self.dropout(
            self.attention_blocks[0](dti_lm_feature, protein_lm_feature, protein_lm_feature, None)
        )
        drug_attention = self.dropout(
            self.attention_blocks[1](dti_lm_feature, molecule_lm_feature, molecule_lm_feature, None)
        )
        dti_lm_feature = protein_attention + drug_attention

        protein_gnn_feature = self.embed_protein(proteins.long())
        protein_gnn_feature = self.encoder_protein_gnn(protein_gnn_feature.permute(0, 2, 1)).permute(0, 2, 1)
        dti_structure_feature = torch.zeros((batch_size, 1300, 75), device=self.device)
        extracted_structure = self.style_extract(molecule_atoms, molecule_adjs, protein_gnn_feature, self.layer_gnn)
        structure_len = extracted_structure.shape[1]
        if structure_len < 1300:
            dti_structure_feature[:, :structure_len, :] = extracted_structure
        else:
            dti_structure_feature = extracted_structure[:, :1300, :]

        dti_lm, dti_lm_branch_feature, lm_feature = self.fc_out_lm(dti_lm_feature)
        dti_structure, dti_structure_branch_feature, structure_feature = self.fc_out_structure(dti_structure_feature)
        discriminator_out = self.discriminator(lm_feature, structure_feature)
        dti_feature = self.fusion(dti_lm_branch_feature, dti_structure_branch_feature)
        dti_feature_normalized = dti_feature.clone()
        for feature_layer in self.dti_feature_layers:
            dti_feature = self.act(feature_layer(dti_feature))
        dti_logits = self.dti_predictor(dti_feature)
        lambda_dti = self.lamda[0] * dti_logits.detach() + self.lamda[1] * dti_lm.detach() + self.lamda[2] * dti_structure.detach()
        return (
            dti_logits,
            dti_lm,
            dti_structure,
            dti_lm_branch_feature,
            dti_structure_branch_feature,
            dti_feature_normalized,
            lambda_dti,
            self.lamda,
            discriminator_out,
        )

    def forward(self, data, epoch=1, train=True):
        inputs, correct_interaction, source_id = data[:-2], data[-2], data[-1]
        correct_interaction = correct_interaction.long().to(self.device).view(-1)
        source_id = source_id.long().to(self.device).view(-1)
        lace = SmoothLoss()
        (
            protein_drug_interaction,
            dti_lm,
            dti_structure,
            dti_lm_feature,
            dti_structure_feature,
            dti_feature_normalized,
            _lambda_dti,
            _lambda,
            discriminator_out,
        ) = self._forward_features(inputs)

        if train:
            loss1 = F.cross_entropy(protein_drug_interaction, correct_interaction)
            loss2 = F.cross_entropy(dti_lm, correct_interaction)
            loss3 = F.cross_entropy(dti_structure, correct_interaction)
            loss4 = lace(discriminator_out, source_id)
            loss5 = self.sup_con_loss(F.normalize(dti_feature_normalized, p=2, dim=1), correct_interaction)
            return loss1 + loss2 + loss3 * 1.25 + loss4 + loss5

        correct_labels = correct_interaction
        ys1 = F.softmax(protein_drug_interaction * 0.4 + dti_lm * 0.27 + dti_structure * 0.33, 1)
        ys2 = F.softmax(dti_lm, 1)
        ys3 = F.softmax(dti_structure, 1)
        return correct_labels, ys1, ys2, ys3, dti_lm_feature, dti_structure_feature, dti_feature_normalized
