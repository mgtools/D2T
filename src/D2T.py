from collections import OrderedDict
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from rotary_embedding import RotaryEmbedding


class RotaryTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.1, batch_first=True):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first,)
        self.nhead = nhead
        self.head_dim = d_model // nhead
        if self.head_dim * nhead != d_model:
            raise ValueError(f"d_model must be divisible by nhead (got d_model={d_model}, nhead={nhead})")
        self.rotary = RotaryEmbedding(self.head_dim)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = F.relu

    def _merge_masks(self, attn_mask, key_padding_mask, batch_size, seq_len):
        merged = None
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                merged = attn_mask
            else:
                merged = attn_mask <= -1e4
        if key_padding_mask is not None:
            key_mask = key_padding_mask[:, None, :]
            if merged is None:
                merged = key_mask
            else:
                if merged.dim() == 2:
                    merged = merged[None, :, :].expand(batch_size, -1, -1)
                merged = merged | key_mask
        if merged is not None:
            if merged.dim() == 2:
                merged = merged[None, None, :, :]
            elif merged.dim() == 3:
                merged = merged[:, None, :, :]
        return merged

    def _sa_block(self, x, attn_mask, key_padding_mask, is_causal=False):
        batch_size, seq_len, _ = x.shape
        qkv = F.linear(x, self.self_attn.in_proj_weight, self.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(batch_size, seq_len, self.nhead, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.nhead, self.head_dim).transpose(1, 2)

        q, k = self.rotary(q, k)
        q = q / math.sqrt(self.head_dim)

        combined_mask = self._merge_masks(attn_mask, key_padding_mask, batch_size, seq_len)
        attn_output = F.scaled_dot_product_attention(q, k, v, attn_mask=combined_mask, dropout_p=self.self_attn.dropout if self.training else 0.0, is_causal=is_causal,)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        attn_output = self.self_attn.out_proj(attn_output)
        return self.dropout1(attn_output)

    def _ff_block(self, x):
        return self.dropout2(self.linear2(self.dropout(self.activation(self.linear1(x)))))

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        x = src
        x = x + self._sa_block(x, src_mask, src_key_padding_mask, is_causal=is_causal)
        x = self.norm1(x)
        x = x + self._ff_block(x)
        x = self.norm2(x)
        return x

class DomainTransformer(nn.Module):
    def __init__(self, hidden_dim=480, nhead=4, num_layers=2, use_rotary=True):
        super().__init__()
        self.input_proj = nn.Identity()
        if use_rotary is False:
            print("Ignoring use_rotary=False; rotary embeddings are always enabled.")
        self.use_rotary = True

        encoder_layer = RotaryTransformerEncoderLayer(d_model=hidden_dim, nhead=nhead, dim_feedforward=hidden_dim * 2, dropout=0.1, batch_first=True,)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)

    def forward(self, x, idx, pad_mask):
        x_proj = self.input_proj(x)
        out = self.transformer(x_proj, src_key_padding_mask=pad_mask)
        return out


class MLPDomainEncoder(nn.Module):
    def __init__(self, input_dim=480, hidden_dim=480):
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.act = nn.ReLU()

    def forward(self, x, idx=None, pad_mask=None):
        h = self.act(self.norm(self.proj(x)))
        if pad_mask is not None:
            # Keep padded tokens at zero so pooling ignores them.
            h = h.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        return h


class AttentivePooling(nn.Module):
    def __init__(self, hidden_dim=480):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, hidden_dim))

    def forward(self, domain_out, pad_mask):
        B, _, H = domain_out.shape
        q = self.query.unsqueeze(0).expand(B, 1, H)
        energy = torch.bmm(q, domain_out.transpose(1, 2))
        all_pad = None
        if pad_mask is not None:
            energy = energy.masked_fill(pad_mask.unsqueeze(1), float('-inf'))
            all_pad = pad_mask.all(dim=1)
            if all_pad.any():
                energy = energy.clone()
                energy[all_pad] = 0.0
        attn_weights = F.softmax(energy, dim=-1)
        if all_pad is not None and all_pad.any():
            attn_weights = attn_weights.clone()
            attn_weights[all_pad] = 0.0
        virus_emb = torch.bmm(attn_weights, domain_out).squeeze(1)
        return virus_emb


class GatedAttentionPooling(nn.Module):
    def __init__(self, hidden_dim=480, attention_hidden_dim=128):
        super().__init__()
        self.attention_V = nn.Sequential(nn.Linear(hidden_dim, attention_hidden_dim), nn.LayerNorm(attention_hidden_dim), nn.Tanh())
        self.attention_gate = nn.Sequential(nn.Linear(hidden_dim, attention_hidden_dim), nn.LayerNorm(attention_hidden_dim), nn.Sigmoid())
        self.attention_w = nn.Linear(attention_hidden_dim, 1)

    def forward(self, domain_out, pad_mask):
        u_k = self.attention_V(domain_out)
        g_k = self.attention_gate(domain_out)
        e_k = self.attention_w(u_k * g_k).squeeze(-1)

        if pad_mask is not None:
            e_k = e_k.masked_fill(pad_mask, -1e9)

        alpha_k = torch.softmax(e_k, dim=1)
        virus_emb = torch.sum(alpha_k.unsqueeze(-1) * domain_out, dim=1)
        return virus_emb


class HierarchicalClassifier(nn.Module):
    def __init__(self, hidden_dim=480, label_dicts=None, level_weights=None):
        super().__init__()

        if not label_dicts:
            raise ValueError("label_dicts must be provided for hierarchical classification")

        self.levels = list(label_dicts.keys())
        self.heads = nn.ModuleDict()
        self.loss_fns = nn.ModuleDict()

        for level in self.levels:
            num_classes = len(label_dicts[level])
            if num_classes == 0:
                raise ValueError(f"No classes found for level '{level}'")
            self.heads[level] = nn.Linear(hidden_dim, num_classes)
            self.loss_fns[level] = nn.CrossEntropyLoss(reduction='none', ignore_index=-100)

        if level_weights is None:
            weights = torch.ones(len(self.levels), dtype=torch.float)
        else:
            if len(level_weights) != len(self.levels):
                raise ValueError(f"level_weights length ({len(level_weights)}) must match number of levels ({len(self.levels)})")
            weights = torch.tensor(level_weights, dtype=torch.float)

        self.register_buffer('level_weights', weights)

    def forward(self, virus_emb):
        logits = OrderedDict()
        for level in self.levels:
            logits[level] = self.heads[level](virus_emb)
        return logits

    def hierarchical_loss(self, logits, labels):
        if labels.size(1) < len(self.levels):
            raise ValueError("Label tensor does not contain enough hierarchy levels")

        losses_per_level = {}
        for idx, level in enumerate(self.levels):
            # Missing labels are marked as -100 and ignored later.
            level_labels = labels[:, idx]
            losses_per_level[level] = self.loss_fns[level](logits[level], level_labels)

        B = labels.size(0)
        if B == 0:
            return torch.tensor(0.0, device=labels.device, dtype=next(iter(logits.values())).dtype)

        total_loss = next(iter(logits.values())).new_zeros(())
        valid_weight_sum = next(iter(logits.values())).new_zeros(())

        for idx, level in enumerate(self.levels):
            valid_mask = labels[:, idx] != -100
            if not valid_mask.any():
                continue
            level_loss = losses_per_level[level][valid_mask].mean()
            weight = self.level_weights[idx]
            total_loss = total_loss + level_loss * weight
            valid_weight_sum = valid_weight_sum + weight

        if valid_weight_sum == 0:
            return next(iter(logits.values())).new_zeros(())

        final_loss = total_loss / valid_weight_sum
        return final_loss


def taxonomy_distance_prefix(labels: torch.Tensor, rank_weights: torch.Tensor = None, eps: float = 1e-8):
    B, L = labels.shape
    device = labels.device

    has_label = labels != -100
    both_known = has_label.unsqueeze(1) & has_label.unsqueeze(0)

    # Only a contiguous shared prefix is considered valid for LCA.
    prefix_known = torch.ones((B, B), dtype=torch.bool, device=device)
    prefix_same = torch.ones((B, B), dtype=torch.bool, device=device)

    weights = None
    if rank_weights is None:
        prefix_len = torch.zeros((B, B), dtype=torch.long, device=device)
        lca_depth = torch.zeros((B, B), dtype=torch.long, device=device)
    else:
        weights = rank_weights.to(device=device, dtype=torch.float)
        if weights.numel() != L:
            raise ValueError(f"rank_weights length ({weights.numel()}) must match label depth ({L})")
        prefix_len = torch.zeros((B, B), dtype=torch.float, device=device)
        lca_depth = torch.zeros((B, B), dtype=torch.float, device=device)

    for level in range(L):
        level_known = both_known[:, :, level]
        prefix_known = prefix_known & level_known

        if weights is None:
            prefix_len = prefix_len + prefix_known.long()
        else:
            prefix_len = prefix_len + prefix_known * weights[level]

        level_same = (labels[:, level].unsqueeze(1) == labels[:, level].unsqueeze(0)) & level_known
        prefix_same = prefix_same & level_same & prefix_known

        if weights is None:
            lca_depth = lca_depth + prefix_same.long()
        else:
            lca_depth = lca_depth + prefix_same * weights[level]

    if weights is None:
        valid_mask = prefix_len > 0
        denom = prefix_len.to(dtype=torch.float).clamp_min(1.0)
        dist = torch.ones((B, B), dtype=torch.float, device=device)
        dist = torch.where(valid_mask, 1.0 - (lca_depth.to(dtype=torch.float) / denom), dist)
    else:
        valid_mask = prefix_len > 0
        denom = prefix_len.clamp_min(eps)
        dist = torch.ones((B, B), dtype=torch.float, device=device)
        dist = torch.where(valid_mask, 1.0 - (lca_depth / denom), dist)

    full_match = prefix_known & prefix_same
    return dist, valid_mask, full_match


def taxonomy_aware_contrastive_learning(virus_emb: torch.Tensor, labels: torch.Tensor, margins=None, pull_weight: float = 1.0, virus_emb_b: torch.Tensor = None, temperature: float = 0.1, neg_weight_mode: str = "exp", neg_weight_lambda: float = 1.0, margin_mode: str = "linear", margin_min: float = 0.0, margin_max: float = 1.0, taxonomy_positive: str = "genus", taxonomy_positive_weight: float = 0.5, rank_weights: torch.Tensor = None, margin_rounding: str = "round", loss_mode: str = "logsumexp", eps: float = 1e-8):
    if virus_emb_b is None:
        virus_emb_b = virus_emb

    B, _ = labels.shape
    device = virus_emb.device

    z = torch.cat([virus_emb, virus_emb_b], dim=0)
    z = F.normalize(z, dim=1)
    N = z.size(0)

    labels_2 = labels.repeat(2, 1)

    dist_tax, valid_mask, full_match = taxonomy_distance_prefix(labels_2, rank_weights=rank_weights, eps=eps)

    sim = z @ z.T

    eye = torch.eye(N, dtype=torch.bool, device=device)
    pos_weight = sim.new_zeros((N, N))

    idx = torch.arange(B, device=device)
    pos_weight[idx, idx + B] = pull_weight
    pos_weight[idx + B, idx] = pull_weight

    if taxonomy_positive and taxonomy_positive.lower() != "none":
        if taxonomy_positive.lower() in ("lineage_full"):
            tax_pos_mask = full_match
        elif taxonomy_positive.lower() == "genus":
            genus_lab = labels_2[:, -1]
            genus_known = genus_lab != -100
            tax_pos_mask = (
                (genus_lab.unsqueeze(1) == genus_lab.unsqueeze(0))
                & genus_known.unsqueeze(1)
                & genus_known.unsqueeze(0)
            )
        else:
            raise ValueError(f"Unknown taxonomy_positive mode: {taxonomy_positive}")

        tax_pos_mask = tax_pos_mask & (~eye)
        # Do not overwrite stronger aug positives
        pos_weight = torch.where(tax_pos_mask & (pos_weight == 0.0), pos_weight.new_tensor(taxonomy_positive_weight), pos_weight,)

    dist_tax = torch.where(valid_mask, dist_tax, dist_tax.new_zeros(dist_tax.shape))

    if neg_weight_mode.lower() == "exp":
        neg_weight = torch.exp(neg_weight_lambda * dist_tax)
    elif neg_weight_mode.lower() == "linear":
        neg_weight = 1.0 + neg_weight_lambda * dist_tax
    else:
        raise ValueError(f"Unknown neg_weight_mode: {neg_weight_mode}")

    if margins is not None:
        margin_values = torch.as_tensor(margins, dtype=dist_tax.dtype, device=device)
        if margin_values.ndim == 0 or margin_values.numel() == 1:
            margin = margin_values.reshape(1)[0]
        else:
            num_levels = margin_values.numel()
            rounding = (margin_rounding or "round").lower()
            if rounding == "round":
                level_idx = torch.clamp((dist_tax * (num_levels - 1)).round().long(), 0, num_levels - 1)
            elif rounding == "floor":
                level_idx = torch.clamp((dist_tax * (num_levels - 1)).floor().long(), 0, num_levels - 1)
            else:
                raise ValueError(f"Unknown margin_rounding mode: {margin_rounding}")
            margin = margin_values[level_idx]
    elif margin_mode and margin_mode.lower() != "none":
        margin = margin_min + (margin_max - margin_min) * dist_tax
    else:
        margin = dist_tax.new_zeros(dist_tax.shape)

    pos_mask = pos_weight > 0
    neg_mask = (~eye) & valid_mask & (~pos_mask) & (dist_tax > 0)

    logits = sim / temperature
    neg_logits = (sim + margin) / temperature
    mode = (loss_mode or "legacy").lower()
    if mode in ("legacy", "exp"):
        numerator = (torch.exp(logits) * pos_weight).sum(dim=1)
        denom_pos = torch.exp(logits) * pos_weight
        denom_neg = torch.exp(neg_logits) * neg_weight * neg_mask.float()
        denominator = denom_pos.sum(dim=1) + denom_neg.sum(dim=1)

        valid_anchor = numerator > 0
        if valid_anchor.any():
            contrastive_loss = -torch.log((numerator[valid_anchor] + eps) / (denominator[valid_anchor] + eps)).mean()
        else:
            contrastive_loss = sim.new_tensor(0.0)
    elif mode in ("logsumexp", "lse"):
        neg_inf = sim.new_tensor(float("-inf"))
        pos_log = logits + pos_weight.clamp_min(eps).log()
        pos_log = pos_log.masked_fill(~pos_mask, neg_inf)

        neg_log = neg_logits + neg_weight.clamp_min(eps).log()
        neg_log = neg_log.masked_fill(~neg_mask, neg_inf)

        log_num = torch.logsumexp(pos_log, dim=1)
        log_den = torch.logaddexp(log_num, torch.logsumexp(neg_log, dim=1))

        valid_anchor = torch.isfinite(log_num)
        if valid_anchor.any():
            contrastive_loss = -(log_num - log_den)[valid_anchor].mean()
        else:
            contrastive_loss = sim.new_tensor(0.0)
    else:
        raise ValueError(f"Unknown loss_mode: {loss_mode}")

    return contrastive_loss
