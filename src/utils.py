import os
import shlex
import sys
from datetime import datetime, timedelta
import random
from typing import List

import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef, precision_score,recall_score
from D2T import taxonomy_aware_contrastive_learning

LOSS_PART_KEYS = ("loss_clf", "loss_con")

def set_seed(seed=42, deterministic=True):
    """
    Fix seeds across random, numpy, and torch to improve reproducibility.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=False)
        except TypeError:
            torch.use_deterministic_algorithms(True)


def generate_timestamp():
    """
    Return the current time as a formatted string.
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def format_duration(start_time: datetime, end_time: datetime) -> str:
    """
    Format the elapsed time between start and end as hh:mm:ss.
    """
    duration = end_time - start_time
    return str(timedelta(seconds=int(duration.total_seconds())))

#############################
# For Training and validation
#############################

def build_margin_schedule(num_levels: int, max_margin: float = 0.9) -> List[float]:
    """
    Return evenly spaced margins for the given taxonomy depth.
    """
    if num_levels < 1:
        raise ValueError("num_levels must be at least 1 to build a margin schedule")

    margins = np.linspace(0.0, max_margin, num_levels + 1, dtype=np.float32)
    return margins.tolist()


def apply_domain_dropout(padded_emb: torch.Tensor, pad_mask: torch.Tensor, drop_prob: float) -> tuple:
    """
    Randomly drop non-padding tokens by updating pad_mask and zeroing embeddings.
    Ensures each sample keeps at least one token when possible.
    """
    if drop_prob <= 0.0:
        return padded_emb, pad_mask

    device = padded_emb.device
    keep_mask = ~pad_mask
    drop_mask = (torch.rand_like(pad_mask.float(), device=device) < drop_prob) & keep_mask
    new_pad_mask = pad_mask | drop_mask

    # Ensure at least one token remains per sample
    fully_dropped = new_pad_mask.all(dim=1)
    if fully_dropped.any():
        for i in torch.nonzero(fully_dropped, as_tuple=False).squeeze(1):
            valid_idx = torch.nonzero(keep_mask[i], as_tuple=False).squeeze(1)
            if valid_idx.numel() == 0:
                continue
            pick = valid_idx[torch.randint(0, valid_idx.numel(), (1,), device=device)]
            new_pad_mask[i, pick] = False

    dropped_emb = padded_emb.masked_fill(new_pad_mask.unsqueeze(-1), 0.0)
    return dropped_emb, new_pad_mask


def encode_virus_embeddings(padded_emb, padded_idx, pad_mask, domain_transformer, attn_pooler):
    """
    Encode virus embeddings for one-stage models.
    """
    domain_out = domain_transformer(padded_emb, padded_idx, pad_mask)
    virus_emb = attn_pooler(domain_out, pad_mask)
    return virus_emb


# Contrastive settings (taxonomy-aware NT-Xent)
def compute_loss(padded_emb, padded_idx, pad_mask, labels, domain_transformer, attn_pooler, classifier, contrastive=True, alpha_contrast=0.05, contrastive_pull_weight=1.0, margin_vals=None, cl_temperature=0.1, cl_neg_weight_mode="exp", cl_neg_weight_lambda=1.0, cl_margin_mode="linear", cl_margin_min=0.0, cl_margin_max=None, cl_taxpos_mode="genus", cl_taxpos_weight=0.5, cl_rank_weights=None, cl_view_drop_prob=0.1, cl_use_views=True, cl_loss_mode="legacy", cl_margin_rounding="round", return_parts: bool = False):
    """
    For a single batch:
      1) Run the Transformer to compute ``domain_out``
      2) Apply attentive pooling to obtain ``virus_emb``
      3) Compute taxonomy-aware contrastive loss with ``virus_emb`` and ``labels``
      4) Pass embeddings through the classifier to compute the hierarchical loss
      5) Combine ``contrastive_loss`` and ``classification_loss``

    Returns:
      loss (tensor, shape=[])
    """
    # 1) Encoder -> virus embedding
    virus_emb = encode_virus_embeddings(padded_emb, padded_idx, pad_mask, domain_transformer, attn_pooler)

    # 2) Contrastive Loss
    if contrastive:
        if cl_margin_max is None:
            cl_margin_max = float(max(margin_vals)) if margin_vals else 0.5

        drop_prob = cl_view_drop_prob if domain_transformer.training else 0.0
        if cl_use_views:
            view1_emb, view1_mask = apply_domain_dropout(padded_emb, pad_mask, drop_prob)
            view2_emb, view2_mask = apply_domain_dropout(padded_emb, pad_mask, drop_prob)

            virus_emb_a = encode_virus_embeddings(view1_emb, padded_idx, view1_mask, domain_transformer, attn_pooler)
            virus_emb_b = encode_virus_embeddings(view2_emb, padded_idx, view2_mask, domain_transformer, attn_pooler)
        else:
            virus_emb_a = virus_emb
            virus_emb_b = virus_emb

        loss_con = taxonomy_aware_contrastive_learning(virus_emb_a, labels, margin_vals, pull_weight=contrastive_pull_weight, virus_emb_b=virus_emb_b, temperature=cl_temperature, neg_weight_mode=cl_neg_weight_mode, neg_weight_lambda=cl_neg_weight_lambda, margin_mode=cl_margin_mode, margin_min=cl_margin_min, margin_max=cl_margin_max, taxonomy_positive=cl_taxpos_mode, taxonomy_positive_weight=cl_taxpos_weight, rank_weights=cl_rank_weights, margin_rounding=cl_margin_rounding, loss_mode=cl_loss_mode,)
    else:
        loss_con = torch.tensor(0.0, device=virus_emb.device)

    # 3) Classification
    logits = classifier(virus_emb)
    loss_clf = classifier.hierarchical_loss(logits, labels)

    # 4) Final loss
    loss = loss_clf + alpha_contrast * loss_con
    if return_parts:
        parts = {
            "loss_clf": loss_clf.detach().item(),
            "loss_con": loss_con.detach().item(),
        }
        return loss, parts
    return loss


# Contrastive settings
def inference(loader, domain_transformer, attn_pooler, classifier, contrastive=True, alpha_contrast=0.05, contrastive_pull_weight=1.0, margin_vals=None, device='cpu', cl_temperature=0.1, cl_neg_weight_mode="exp", cl_neg_weight_lambda=1.0, cl_margin_mode="linear", cl_margin_min=0.0, cl_margin_max=None, cl_taxpos_mode="genus", cl_taxpos_weight=0.5, cl_rank_weights=None, cl_view_drop_prob=0.1, cl_use_views=True, cl_loss_mode="legacy", cl_margin_rounding="round", return_parts: bool = False):
    """
    Compute the average loss over the validation or test loader.
    The loss combines cross-entropy and contrastive terms when ``contrastive`` is True.

    alpha_contrast: Weight applied to the contrastive loss.
    margin_vals: Margin values per taxonomy distance, e.g., [margin0, margin1, margin2, margin3].

    returns: average loss over ``loader``
    """
    # Evaluation mode
    domain_transformer.eval()
    attn_pooler.eval()
    classifier.eval()

    total_loss = 0.0
    count = 0
    parts_sum = {k: 0.0 for k in LOSS_PART_KEYS}

    with torch.no_grad():
        for padded_emb, padded_idx, pad_mask, labels, _virus_ids in loader:
            padded_emb = padded_emb.to(device)
            padded_idx = padded_idx.to(device)
            pad_mask   = pad_mask.to(device)
            labels     = labels.to(device)

            loss, parts = compute_loss(padded_emb, padded_idx, pad_mask, labels, domain_transformer, attn_pooler, classifier, contrastive=contrastive, alpha_contrast=alpha_contrast, contrastive_pull_weight=contrastive_pull_weight, margin_vals=margin_vals, cl_temperature=cl_temperature, cl_neg_weight_mode=cl_neg_weight_mode, cl_neg_weight_lambda=cl_neg_weight_lambda, cl_margin_mode=cl_margin_mode, cl_margin_min=cl_margin_min, cl_margin_max=cl_margin_max, cl_taxpos_mode=cl_taxpos_mode, cl_taxpos_weight=cl_taxpos_weight, cl_rank_weights=cl_rank_weights, cl_view_drop_prob=cl_view_drop_prob, cl_use_views=cl_use_views, cl_loss_mode=cl_loss_mode, cl_margin_rounding=cl_margin_rounding, return_parts=True,)

            total_loss += loss.item()
            count += 1
            for k in LOSS_PART_KEYS:
                parts_sum[k] += parts.get(k, 0.0)

    avg_loss = total_loss / max(count, 1)
    if return_parts:
        avg_parts = {k: v / max(count, 1) for k, v in parts_sum.items()}
        return avg_loss, avg_parts
    return avg_loss

# Contrastive settings
def train_with_val_and_scheduler(train_loader, val_loader, domain_transformer, attn_pooler, classifier, contrastive=True, alpha_contrast=0.05, contrastive_pull_weight=1.0, margin_vals=None, cl_temperature=0.1, cl_neg_weight_mode="exp", cl_neg_weight_lambda=1.0, cl_margin_mode="linear", cl_margin_min=0.0, cl_margin_max=None, cl_taxpos_mode="genus", cl_taxpos_weight=0.5, cl_rank_weights=None, cl_view_drop_prob=0.1, cl_use_views=True, cl_loss_mode="legacy", cl_margin_rounding="round", cl_warmup_epochs=0, cl_warmup_start=0.0, num_epochs=10, lr=1e-4, factor=0.1, patience=2, min_lr=1e-6, early_stop_patience=5, save_best_path='best_model.pt'):
    """
    Train using both the training and validation loaders.
    - Schedule with ReduceLROnPlateau (tracking ``val_loss``)
    - Apply early stopping based on ``val_loss``
    - Save the best model checkpoint

    save_best_path: File path where the best model will be stored.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    domain_transformer.to(device)
    attn_pooler.to(device)
    classifier.to(device)
    # Optimizer
    params = list(domain_transformer.parameters()) + list(attn_pooler.parameters()) + list(classifier.parameters())
    # Use AdamW with weight decay for better generalization
    optimizer = optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=factor, patience=patience, min_lr=min_lr)

    best_loss = float('inf')
    epochs_no_improve = 0
    log_lines = []

    for epoch in range(num_epochs):
        domain_transformer.train()
        attn_pooler.train()
        classifier.train()

        if hasattr(train_loader, "batch_sampler") and hasattr(train_loader.batch_sampler, "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)

        if cl_warmup_epochs and cl_warmup_epochs > 0:
            warmup = min(epoch + 1, cl_warmup_epochs) / float(cl_warmup_epochs)
            epoch_alpha = cl_warmup_start + (alpha_contrast - cl_warmup_start) * warmup
        else:
            epoch_alpha = alpha_contrast

        total_loss = 0.0
        parts_sum = {k: 0.0 for k in LOSS_PART_KEYS}
        
        # Train Loop
        for padded_emb, padded_idx, pad_mask, labels, _virus_ids in tqdm(train_loader, desc=f"[Train] Epoch {epoch+1}/{num_epochs}"):
            
            padded_emb = padded_emb.to(device)
            padded_idx = padded_idx.to(device)
            pad_mask   = pad_mask.to(device)
            labels     = labels.to(device)

            optimizer.zero_grad()  # reset gradients
            loss, parts = compute_loss(padded_emb, padded_idx, pad_mask, labels, domain_transformer, attn_pooler, classifier, contrastive=contrastive, alpha_contrast=epoch_alpha, contrastive_pull_weight=contrastive_pull_weight, margin_vals=margin_vals, cl_temperature=cl_temperature, cl_neg_weight_mode=cl_neg_weight_mode, cl_neg_weight_lambda=cl_neg_weight_lambda, cl_margin_mode=cl_margin_mode, cl_margin_min=cl_margin_min, cl_margin_max=cl_margin_max, cl_taxpos_mode=cl_taxpos_mode, cl_taxpos_weight=cl_taxpos_weight, cl_rank_weights=cl_rank_weights, cl_view_drop_prob=cl_view_drop_prob, cl_use_views=cl_use_views, cl_loss_mode=cl_loss_mode, cl_margin_rounding=cl_margin_rounding, return_parts=True,)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            for k in LOSS_PART_KEYS:
                parts_sum[k] += parts.get(k, 0.0)

        avg_train_loss = total_loss / len(train_loader)
        avg_parts = {k: v / max(len(train_loader), 1) for k, v in parts_sum.items()}

        # -- validation --
        val_loss, val_parts = inference(val_loader, domain_transformer, attn_pooler, classifier, contrastive=contrastive, alpha_contrast=alpha_contrast, contrastive_pull_weight=contrastive_pull_weight, margin_vals=margin_vals, device=device, cl_temperature=cl_temperature, cl_neg_weight_mode=cl_neg_weight_mode, cl_neg_weight_lambda=cl_neg_weight_lambda, cl_margin_mode=cl_margin_mode, cl_margin_min=cl_margin_min, cl_margin_max=cl_margin_max, cl_taxpos_mode=cl_taxpos_mode, cl_taxpos_weight=cl_taxpos_weight, cl_rank_weights=cl_rank_weights, cl_view_drop_prob=cl_view_drop_prob, cl_use_views=cl_use_views, cl_loss_mode=cl_loss_mode, cl_margin_rounding=cl_margin_rounding, return_parts=True,)

        print(f"[Epoch {epoch+1}/{num_epochs}] train_loss={avg_train_loss:.4f}, val_loss={val_loss:.4f}, " f"train_clf={avg_parts['loss_clf']:.4f}, train_con={avg_parts['loss_con']:.4f}, " f"val_clf={val_parts['loss_clf']:.4f}, val_con={val_parts['loss_con']:.4f}")
        log_lines.append(f"[Epoch {epoch+1}/{num_epochs}] train_loss={avg_train_loss:.4f}, val_loss={val_loss:.4f}, " f"train_clf={avg_parts['loss_clf']:.4f}, train_con={avg_parts['loss_con']:.4f}, " f"val_clf={val_parts['loss_clf']:.4f}, val_con={val_parts['loss_con']:.4f}")
        
        scheduler.step(val_loss)  # adjust the learning rate based on val_loss
        current_lr = scheduler.optimizer.param_groups[0]['lr']  # current learning rate
        print(f"Epoch {epoch+1}: current LR={current_lr}")
        log_lines.append(f"Epoch {epoch+1}: current LR={current_lr}")
        
        # Early stopping and best model tracking
        if val_loss < best_loss - 1e-8:
            best_loss = val_loss
            epochs_no_improve = 0
            # Save the best model
            torch.save({
                'domain_transformer': domain_transformer.state_dict(),
                'attn_pooler': attn_pooler.state_dict(),
                'classifier': classifier.state_dict(),
            }, save_best_path)
            print(f"Best model saved with val_loss={val_loss:.4f}")
            log_lines.append(f"Best model saved with val_loss={val_loss:.4f}")
        else:
            epochs_no_improve += 1
            print(f"No improvement. epochs_no_improve={epochs_no_improve}/{early_stop_patience}")
            log_lines.append(f"No improvement. epochs_no_improve={epochs_no_improve}/{early_stop_patience}")

        if epochs_no_improve >= early_stop_patience:
            print("Early stopping triggered!")
            log_lines.append("Early stopping triggered!")
            break

    print("Training Done!")
    log_lines.append("Training Done!")
    return log_lines, best_loss


######################################
# [For Test Set] Virus-level inference
######################################
def inference_bag_batch(batch, domain_transformer, attn_pooler, classifier, device='cpu'):
    """
    Inference for MIL-style batches (one virus = one padded sequence).
    """
    domain_transformer.eval()
    attn_pooler.eval()
    classifier.eval()

    padded_emb, padded_idx, pad_mask, labels, virus_ids = batch
    padded_emb = padded_emb.to(device, dtype=torch.float32)
    padded_idx = padded_idx.to(device)
    pad_mask = pad_mask.to(device, dtype=torch.bool)
    labels = labels.to(device)

    domain_out = domain_transformer(padded_emb, padded_idx, pad_mask)
    virus_emb = attn_pooler(domain_out, pad_mask)
    logits = classifier(virus_emb)

    results = []
    for i in range(len(virus_ids)):
        per_level = {level: logits[level][i].detach().cpu() for level in classifier.levels}
        results.append((per_level, labels[i].detach().cpu(), virus_ids[i]))
    return results


def inference_loss_bag(test_loader, domain_transformer, attn_pooler, classifier, device='cpu'):
    domain_transformer.eval()
    attn_pooler.eval()
    classifier.eval()

    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for padded_emb, padded_idx, pad_mask, labels, _virus_ids in test_loader:
            padded_emb = padded_emb.to(device, dtype=torch.float32)
            padded_idx = padded_idx.to(device)
            pad_mask = pad_mask.to(device, dtype=torch.bool)
            labels = labels.to(device)

            domain_out = domain_transformer(padded_emb, padded_idx, pad_mask)
            virus_emb = attn_pooler(domain_out, pad_mask)
            logits = classifier(virus_emb)
            loss = classifier.hierarchical_loss(logits, labels)
            total_loss += loss.item()
            count += 1
    return total_loss / max(count, 1)


def performance_report_fusion(results, levels, save_path=None, log_lines=None, args_dict=None, label_status=None):
    """
    Print and save performance metrics for virus-level logit fusion results.

    results: list of tuples
      (level_logits_dict, label_tensor, sid)
    """
    level_predictions = {level: [] for level in levels}
    level_targets = {level: [] for level in levels}
    known_correct = {level: 0 for level in levels}
    unknown_counts = {level: 0 for level in levels}
    missing_counts = {level: 0 for level in levels}

    for fused_logits, label, sid in results:
        status_for_sid = label_status.get(sid, {}) if label_status else {}
        for idx, level in enumerate(levels):
            true_label = label[idx].item()
            status = status_for_sid.get(level, "missing") if label_status else None
            if label_status:
                if status == "unknown":
                    unknown_counts[level] += 1
                    continue
                if status == "missing":
                    missing_counts[level] += 1
                    continue
            if true_label == -100:
                if label_status:
                    missing_counts[level] += 1
                continue
            pred_label = torch.argmax(fused_logits[level]).item()
            level_predictions[level].append(pred_label)
            level_targets[level].append(true_label)
            if pred_label == true_label:
                known_correct[level] += 1

    def compute_metrics(y_true, y_pred):
        acc = accuracy_score(y_true, y_pred)
        bacc = balanced_accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
        recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        mcc = matthews_corrcoef(y_true, y_pred)
        return acc, bacc, precision, recall, f1, mcc

    # Compute metrics per level
    metrics = {}
    overall_metrics = {}
    for level in levels:
        true_vals = level_targets[level]
        pred_vals = level_predictions[level]

        if len(true_vals) == 0:
            metrics[level] = (None, None, None, None, None, None)
        else:
            y_true = np.array(true_vals)
            y_pred = np.array(pred_vals)
            metrics[level] = compute_metrics(y_true, y_pred)

        if label_status:
            denom = len(true_vals) + unknown_counts[level]
            if denom > 0:
                overall_acc = known_correct[level] / denom
                unknown_rate = unknown_counts[level] / denom
            else:
                overall_acc = None
                unknown_rate = None
            overall_metrics[level] = (overall_acc, unknown_rate)
        else:
            overall_metrics[level] = (None, None)

    # Save metrics if requested
    if save_path:
        with open(save_path, 'w') as f:
            header = "Level,Acc(Known),Balanced Accuracy,Precision,Recall,Macro F1,MCC"
            if label_status:
                header += ",Acc(All), Novel Rate"
            f.write(header + "\n")
            for level, vals in metrics.items():
                vals_fmt = [f"{v:.4f}" if v is not None else "NA" for v in vals]
                row = f"{level}," + ",".join(vals_fmt)
                if label_status:
                    overall_acc, unknown_rate = overall_metrics[level]
                    overall_fmt = [overall_acc, unknown_rate]
                    overall_fmt = [f"{v:.4f}" if v is not None else "NA" for v in overall_fmt]
                    row += "," + ",".join(overall_fmt)
                f.write(row + "\n")

            f.write("\n# Command Line\n")
            f.write(" ".join(shlex.quote(arg) for arg in sys.argv) + "\n")

            if args_dict:
                f.write("\n# Experiment Settings\n")
                for k, v in args_dict.items():
                    f.write(f"{k},{v}\n")
                    
            if log_lines:
                f.write("\n# Training Log\n")
                for line in log_lines:
                    f.write(line + "\n")

        print(f"Virus-level Report + log saved to: {save_path}")
