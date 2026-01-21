import argparse
import csv
import os
import random
from datetime import datetime

import numpy as np
import torch
from sklearn.model_selection import KFold, train_test_split
from torch.utils.data import DataLoader

from D2T import AttentivePooling, DomainTransformer, GatedAttentionPooling, HierarchicalClassifier, MLPDomainEncoder
from load_data import VirusBagDataset, VirusInferenceDataset, build_label_dicts, build_label_status, collate_fn_virus_bag, load_label_dicts, load_or_create_viral_data, save_label_dicts
from utils import build_margin_schedule, format_duration,generate_timestamp, inference_bag_batch, inference_loss_bag, performance_report_fusion, set_seed,train_with_val_and_scheduler

ALL_LEVELS = ["Realm", "Kingdom", "Phylum", "Class", "Order", "Family", "Genus"]
LEVEL_LOOKUP = {lvl.lower(): lvl for lvl in ALL_LEVELS}

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npzfile", type=str, default=None, help="Primary NPZ file (combined dataset)")
    parser.add_argument("--taxcsv", type=str, default=None, help="Primary taxonomy CSV")
    parser.add_argument("--train_npzfile", type=str, default=None, help="Path to a pre-split training NPZ file")
    parser.add_argument("--train_taxcsv", type=str, default=None, help="Path to a pre-split training taxonomy CSV")
    parser.add_argument("--test_npzfile", type=str, default=None, help="Path to a pre-split test NPZ file")
    parser.add_argument("--test_taxcsv", type=str, default=None, help="Path to a pre-split test taxonomy CSV")
    parser.add_argument("--split_by_taxcsv", action="store_true", help="Split a combined --npzfile using train/test taxonomy CSV IDs")
    parser.add_argument("--inference_only", action="store_true", help="Skip training and evaluate using the provided checkpoint")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to a trained model checkpoint")
    # -------------
    parser.add_argument("--accession_column", type=str, default="Isolate ID", help="Accession column name to use from the taxonomy CSV")
    parser.add_argument("--max_level", type=str, default="Genus", help="Highest taxonomy level to supervise/predict (Realm, Kingdom, Phylum, Class, Order, Family, Genus).")
    # -------------
    contrastive_group = parser.add_mutually_exclusive_group()
    contrastive_group.add_argument("--contrastive", dest="contrastive", action="store_true", help="Enable contrastive loss")
    contrastive_group.add_argument("--no_contrastive", dest="contrastive", action="store_false", help="Disable contrastive loss")
    parser.set_defaults(contrastive=True)
    parser.add_argument("--alpha_contrast", type=float, default=0.05)
    parser.add_argument("--contrastive_pull_weight", type=float, default=1.0, help="Weight for positive-pair pull term in the contrastive loss")
    # ------------- Taxonomy-aware contrastive options
    parser.add_argument("--cl_temperature", type=float, default=0.1, help="NT-Xent temperature")
    parser.add_argument("--cl_neg_weight_mode", type=str, default="exp", choices=["exp", "linear"], help="Negative weight function")
    parser.add_argument("--cl_neg_weight_lambda", type=float, default=1.0, help="Scaling factor for negative weights")
    parser.add_argument("--cl_margin_mode", type=str, default="linear", choices=["none", "linear"], help="Margin schedule based on taxonomy distance")
    parser.add_argument("--cl_margin_min", type=float, default=0.0, help="Minimum margin for taxonomy-aware contrastive loss")
    parser.add_argument("--cl_margin_max", type=float, default=None, help="Maximum margin for taxonomy-aware contrastive loss")
    parser.add_argument("--cl_taxpos_mode", type=str, default="genus", choices=["lineage_full", "genus"], help="Extra taxonomy positives")
    parser.add_argument("--cl_taxpos_weight", type=float, default=0.5, help="Weight for taxonomy-based positives")
    parser.add_argument("--cl_rank_weights", type=str, default="", help="Comma-separated weights per rank (Realm..Genus)")
    parser.add_argument("--cl_view_drop_prob", type=float, default=0.1, help="Domain dropout probability for contrastive views")
    parser.add_argument("--cl_use_views", type=int, default=1, choices=[0, 1], help="Use two stochastic views for contrastive loss")
    parser.add_argument("--cl_loss_mode", type=str, default="logsumexp", choices=["legacy", "logsumexp"], help="Contrastive loss aggregation mode")
    parser.add_argument("--cl_margin_rounding", type=str, default="round", choices=["round", "floor"], help="Rounding rule for margin-bin mapping")
    parser.add_argument("--cl_warmup_epochs", type=int, default=0, help="Warm-up epochs for contrastive weight (0 disables)")
    parser.add_argument("--cl_warmup_start", type=float, default=0.0, help="Starting contrastive weight for warm-up")
    # -------------
    parser.add_argument("--token_unit", type=str, default="domain", choices=["domain", "protein"], help="Attention token unit: 'domain' uses per-domain embeddings (excluding the last global row when present); 'protein' uses the last global embedding per protein.")
    parser.add_argument("--min_domains", type=int, default=1, help="Minimum domains per virus for training/validation (<=0 disables).")
    parser.add_argument("--encoder_type", type=str, default="transformer", choices=["transformer", "mlp"], help="Domain encoder: transformer or mlp (MLP + attention pooling).")
    parser.add_argument("--attention_type", type=str, default="gated", choices=["dot", "gated"], help="Pooling attention: dot-product or gated MIL attention (default).")
    parser.add_argument("--attention_hidden_dim", type=int, default=256, help="Hidden size for gated attention (used when attention_type=gated).")
    # -------------
    parser.add_argument("--realm_weight", type=float, default=0.18)
    parser.add_argument("--kingdom_weight", type=float, default=0.17)
    parser.add_argument("--phylum_weight", type=float, default=0.15)
    parser.add_argument("--class_weight", type=float, default=0.13)
    parser.add_argument("--order_weight", type=float, default=0.11)
    parser.add_argument("--family_weight", type=float, default=0.10)
    parser.add_argument("--genus_weight", type=float, default=0.16)
    # -------------
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader worker count (set 0 for reproducibility)")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--factor", type=float, default=0.1, help="Multiplicative factor for LR reductions")
    parser.add_argument("--scheduler_patience", type=int, default=5, help="Patience before reducing LR")
    parser.add_argument("--min_lr", type=float, default=1e-6, help="Lower bound for the learning rate")
    parser.add_argument("--early_stop_patience", type=int, default=10, help="Number of unimproved epochs before stopping training")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--deterministic", action="store_true", help="Enable deterministic training (may reduce speed)")
    parser.add_argument("--cv_folds", type=int, default=5, help="Number of cross-validation folds (default=5)")
    parser.add_argument("--max_margin", type=float, default=1.0, help="Maximum value for the automatic margin schedule")
    parser.add_argument("--label_cache", type=str, default=None, help="Optional path to cache label mappings as JSON")
    parser.add_argument("--eval_label_cache", type=str, default=None, help="Optional label cache for calculate novel% (auto-created from train CSV/NPZ if missing)")
    return parser


def resolve_levels(args) -> list:
    max_level_key = args.max_level.lower()
    if max_level_key not in LEVEL_LOOKUP:
        raise ValueError(f"--max_level must be one of {ALL_LEVELS}, but got '{args.max_level}'.")
    max_level_name = LEVEL_LOOKUP[max_level_key]
    max_level_index = ALL_LEVELS.index(max_level_name)
    levels = ALL_LEVELS[: max_level_index + 1]
    args.max_level = max_level_name
    args.levels = levels
    return levels


def parse_cl_rank_weights(raw_weights: str, levels: list):
    if not raw_weights:
        return None
    parsed = [float(x) for x in raw_weights.split(",")]
    if len(parsed) != len(levels):
        raise ValueError(f"cl_rank_weights length ({len(parsed)}) must match levels ({len(levels)})")
    return torch.tensor(parsed, dtype=torch.float)


def normalize_level_weights(levels: list, args) -> list:
    weight_map = {"Realm": args.realm_weight, "Kingdom": args.kingdom_weight, "Phylum": args.phylum_weight, "Class": args.class_weight, "Order": args.order_weight, "Family": args.family_weight, "Genus": args.genus_weight}
    level_weights = [weight_map[level] for level in levels]
    weight_sum = sum(level_weights)
    if weight_sum <= 0:
        return [1.0 / len(levels)] * len(levels)
    return [w / weight_sum for w in level_weights]


def _normalize_fieldname(name: str) -> str:
    if name is None:
        return name
    return name.lstrip("\ufeff").strip()


def read_csv_ids(csv_path: str, accession_column: str):
    with open(csv_path, "r", encoding="utf8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file {csv_path} has no header row.")
        normalized = [_normalize_fieldname(name) for name in reader.fieldnames]
        if normalized != reader.fieldnames:
            reader.fieldnames = normalized

        selected_accession = _normalize_fieldname(accession_column)
        if selected_accession not in reader.fieldnames:
            if "Isolate ID" in reader.fieldnames:
                selected_accession = "Isolate ID"
            elif "NC" in reader.fieldnames:
                selected_accession = "NC"
            else:
                raise KeyError(f"Required column '{accession_column}' not found in {csv_path}")
            print(f"[SplitByTaxCSV] Using '{selected_accession}' column for virus IDs in {csv_path}")

        ids = []
        for row in reader:
            sid = (row.get(selected_accession) or "").strip()
            if sid:
                ids.append(sid)
    return ids, selected_accession


def select_eval_taxcsv(args):
    if args.test_taxcsv:
        return [args.test_taxcsv]
    if args.taxcsv:
        return [args.taxcsv]
    if args.train_taxcsv:
        return [args.train_taxcsv]
    return []


def unique_preserve(items):
    seen = set()
    result = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def write_id_list(path: str, ids):
    if not ids:
        return None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        for sid in ids:
            f.write(f"{sid}\n")
    return path


def build_missing_report_path(report_dir: str, npz_name: str, csv_path: str, suffix: str) -> str:
    csv_base = "unknown"
    if csv_path:
        csv_base = os.path.splitext(os.path.basename(csv_path))[0]
    return os.path.join(report_dir, f"{npz_name}-{csv_base}-{suffix}.txt")


def derive_trainonly_cache(label_cache_path: str) -> str:
    if not label_cache_path:
        return ""
    if label_cache_path.endswith("-labels.json"):
        candidate = label_cache_path.replace("-labels.json", "-trainonly-labels.json")
    else:
        base, ext = os.path.splitext(label_cache_path)
        candidate = f"{base}-trainonly{ext or '.json'}"
    return candidate if os.path.exists(candidate) else ""


def resolve_eval_label_cache(args, levels, labels_dir, npz_name, auto_label_cache):
    eval_cache_path = args.eval_label_cache or ""
    if not eval_cache_path:
        derived_cache = derive_trainonly_cache(args.label_cache or auto_label_cache)
        if derived_cache:
            return derived_cache
        eval_cache_path = os.path.join(labels_dir, f"{npz_name}-trainonly-labels.json")

    if eval_cache_path and os.path.exists(eval_cache_path):
        return eval_cache_path

    train_csvs = []
    allowed_ids = None
    if args.train_taxcsv:
        train_csvs = [args.train_taxcsv]
    elif args.train_npzfile and args.taxcsv:
        train_csvs = [args.taxcsv]
        try:
            _, _, _, _, virus_groups = load_or_create_viral_data(args.train_npzfile, cache_path=f"{args.train_npzfile}.pkl")
            allowed_ids = set(virus_groups.keys())
        except Exception as e:
            print(f"Warning: failed to load train NPZ for eval label cache: {e}")
            return ""
    else:
        if eval_cache_path:
            print("Warning: no train CSV/NPZ available to build eval label cache.")
        return ""

    try:
        train_label_dicts, _ = build_label_dicts(train_csvs, levels, existing_label_dicts=None, freeze_labels=False, accession_column=args.accession_column, allowed_ids=allowed_ids)
        if eval_cache_path:
            save_label_dicts(eval_cache_path, train_label_dicts)
            print(f"Saved eval label cache to {eval_cache_path}")
            return eval_cache_path
    except Exception as e:
        print(f"Warning: failed to build eval label cache: {e}")

    return ""


def make_train_dataset(args, viral_map, groups_subset, seqid2labels, log_prefix="", log_if_clean=True):
    return VirusBagDataset(viral_map, groups_subset, seqid2labels, min_domains=args.min_domains, token_unit=args.token_unit, log_prefix=log_prefix, log_if_clean=log_if_clean)


def make_infer_dataset(args, viral_map, groups_subset, seqid2labels, log_prefix="", log_if_clean=True):
    return VirusInferenceDataset(viral_map, groups_subset, seqid2labels, token_unit=args.token_unit, log_prefix=log_prefix, log_if_clean=log_if_clean)


def init_models(args, device, label_dicts, level_weights):
    encoder_choice = (args.encoder_type or "transformer").lower()
    attn_choice = (args.attention_type or "dot").lower()
    use_rotary = True

    if encoder_choice == "mlp":
        print("Initializing MLP encoder (Transformer-free).")
        domain_encoder = MLPDomainEncoder(input_dim=480, hidden_dim=480).to(device)
    else:
        print("Initializing DomainTransformer with rotary embeddings.")
        domain_encoder = DomainTransformer(hidden_dim=480, nhead=4, num_layers=2, use_rotary=use_rotary, ).to(device)

    if attn_choice == "gated":
        pooler = GatedAttentionPooling(hidden_dim=480, attention_hidden_dim=args.attention_hidden_dim).to(device)
    else:
        pooler = AttentivePooling(hidden_dim=480).to(device)

    classifier = HierarchicalClassifier(hidden_dim=480, label_dicts=label_dicts, level_weights=level_weights, ).to(device)
    return domain_encoder, pooler, classifier


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloader(dataset, batch_size, shuffle, num_workers, collate_fn, seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, collate_fn=collate_fn, worker_init_fn=seed_worker, generator=generator)


def build_train_loader(args, train_dataset, collate_train, seed):
    return build_dataloader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_train, seed=seed)


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    inference_only = args.inference_only or (args.checkpoint is not None)
    args.inference_only = inference_only

    set_seed(args.seed)
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)
        if args.num_workers != 0:
            print("[Deterministic] Forcing --num_workers 0 for reproducibility.")
            args.num_workers = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    primary_npz = args.train_npzfile or args.npzfile or args.test_npzfile
    if not primary_npz:
        raise ValueError("At least one NPZ file path must be provided.")

    npz_name = os.path.splitext(os.path.basename(primary_npz))[0]
    npz_name = npz_name.replace("-dct", "")

    pt_dir = os.path.join("results", "pt")
    csv_dir = os.path.join("results", "test")
    labels_dir = os.path.join("results", "labels")
    os.makedirs(pt_dir, exist_ok=True)
    os.makedirs(csv_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    start_time = datetime.now()
    timestamp = generate_timestamp()
    args.save_best = os.path.join(pt_dir, f"{timestamp}-best-{npz_name}.pt")
    report_csv_path = os.path.join(csv_dir, f"{timestamp}-best-{npz_name}.csv")
    if not args.inference_only:
        print(f"Best model path template: {args.save_best}")

    levels = resolve_levels(args)

    if args.cl_margin_max is None:
        args.cl_margin_max = args.max_margin

    args.cl_rank_weights = parse_cl_rank_weights(args.cl_rank_weights, levels)

    csv_sources = []
    for path in [args.taxcsv, args.train_taxcsv, args.test_taxcsv]:
        if path and path not in csv_sources:
            csv_sources.append(path)
    if not csv_sources:
        raise ValueError("At least one taxonomy CSV path must be provided.")

    # Decide a deterministic label-cache path based on training data name
    auto_label_cache = os.path.join(labels_dir, f"{npz_name}-labels.json")

    cached_label_dicts = None
    if args.label_cache and os.path.exists(args.label_cache):
        loaded_label_dicts = load_label_dicts(args.label_cache)
        cached_label_dicts = loaded_label_dicts
        missing_levels = [lvl for lvl in levels if lvl not in loaded_label_dicts]
        if missing_levels:
            print(f"Warning: cached labels missing {missing_levels}; will prefer cached labels for inference but levels may be limited.")
    elif (not args.label_cache) and os.path.exists(auto_label_cache):
        loaded_label_dicts = load_label_dicts(auto_label_cache)
        cached_label_dicts = loaded_label_dicts
        missing_levels = [lvl for lvl in levels if lvl not in loaded_label_dicts]
        if missing_levels:
            print(f"Warning: auto cache missing {missing_levels}; will prefer cached labels for inference but levels may be limited.")
        args.label_cache = auto_label_cache
        print(f"Loaded label dictionaries from auto cache {auto_label_cache}")

    # If inference-only and a cache exists, prefer the cached levels/classes to avoid shape mismatch.
    if args.inference_only and cached_label_dicts:
        cached_levels = list(cached_label_dicts.keys())
        if cached_levels:
            levels = cached_levels
            args.levels = levels
            args.max_level = levels[-1]
            print(f"Inference-only: using cached label levels {levels}")

    freeze_labels = bool(args.inference_only and cached_label_dicts is not None)
    label_dicts, seqid2labels = build_label_dicts(csv_sources, levels, existing_label_dicts=cached_label_dicts, freeze_labels=freeze_labels, accession_column=args.accession_column)

    # Persist label cache deterministically by training data name (avoid duplicates)
    target_cache_path = args.label_cache if args.label_cache else auto_label_cache
    try:
        if not os.path.exists(target_cache_path):
            save_label_dicts(target_cache_path, label_dicts)
            print(f"Saved label dictionaries to {target_cache_path}")
        else:
            print(f"Reusing existing label cache: {target_cache_path}")
    except Exception as e:
        print(f"Warning: failed to save label cache: {e}")
    if not args.label_cache:
        args.label_cache = target_cache_path

    margin_vals = build_margin_schedule(len(levels), max_margin=args.max_margin)
    print(f"Using automatic margin schedule ({len(margin_vals)} values): {margin_vals}")
    log_lines = [f"Active levels: {levels}", f"Automatic margin schedule: {margin_vals}"]

    label_status = None
    status_csvs = select_eval_taxcsv(args)
    if status_csvs:
        eval_label_dicts = None
        eval_label_cache_path = resolve_eval_label_cache(args, levels, labels_dir, npz_name, auto_label_cache)
        if eval_label_cache_path:
            eval_label_dicts = load_label_dicts(eval_label_cache_path)
            missing_levels = [lvl for lvl in levels if lvl not in eval_label_dicts]
            if missing_levels:
                print(f"Warning: eval label cache missing {missing_levels}; treating labels as known for those levels.")
            print(f"Metrics label cache: {eval_label_cache_path}")
        if eval_label_dicts is None:
            if args.eval_label_cache and not os.path.exists(args.eval_label_cache):
                print(f"Warning: eval label cache not found: {args.eval_label_cache}; falling back.")
            eval_label_dicts = cached_label_dicts or label_dicts

        label_status = build_label_status(status_csvs, levels, eval_label_dicts, accession_column=args.accession_column)
        log_lines.append("Metrics note: Accuracy/Balanced-Acc/Precision/Recall/F1 are computed on known labels; " "Overall Accuracy includes unknown labels; missing labels are excluded.")
        if eval_label_cache_path:
            log_lines.append(f"Metrics label cache: {eval_label_cache_path}")

    level_weights = normalize_level_weights(levels, args)
    args.level_weights = level_weights

    collate_train = collate_fn_virus_bag

    train_plans = []
    if args.inference_only:
        if not args.checkpoint:
            raise ValueError("The --checkpoint path is required in inference_only mode.")
        if args.split_by_taxcsv:
            if not args.test_taxcsv:
                raise ValueError("--split_by_taxcsv requires --test_taxcsv in inference_only mode.")
            source_npz = args.test_npzfile or args.npzfile
            if not source_npz:
                raise ValueError("--split_by_taxcsv requires --npzfile or --test_npzfile in inference_only mode.")
            test_map, _, _, _, test_groups_all = load_or_create_viral_data(source_npz, cache_path=f"{source_npz}.pkl")
            test_ids, _ = read_csv_ids(args.test_taxcsv, args.accession_column)
            test_ids = unique_preserve(test_ids)
            missing = [sid for sid in test_ids if sid not in test_groups_all]
            if missing:
                print(f"[SplitByTaxCSV] Test IDs missing in NPZ: {len(missing)}")
                report_dir = os.path.join("results", "split_reports")
                report_path = build_missing_report_path(report_dir, npz_name, args.test_taxcsv, "missing_test_ids")
                if os.path.exists(report_path):
                    print(f"[SplitByTaxCSV] Missing test ID report already exists: {report_path}")
                else:
                    saved_path = write_id_list(report_path, missing)
                    if saved_path:
                        print(f"[SplitByTaxCSV] Saved missing test IDs to: {saved_path}")
            test_groups = {sid: test_groups_all[sid] for sid in test_ids if sid in test_groups_all}
            if not test_groups:
                raise ValueError("No test IDs from --test_taxcsv were found in the NPZ data.")
        else:
            if not args.test_npzfile:
                raise ValueError("The --test_npzfile path is required in inference_only mode.")
            test_map, _, _, _, test_groups = load_or_create_viral_data(args.test_npzfile, cache_path=f"{args.test_npzfile}.pkl")
        print("[Test] VirusInferenceDataset init:")
        test_dataset = make_infer_dataset(args, test_map, test_groups, seqid2labels, log_prefix="[Test]", log_if_clean=False)
        checkpoint_path = args.checkpoint
    else:
        if args.split_by_taxcsv:
            if args.train_npzfile or args.test_npzfile:
                raise ValueError("When using --split_by_taxcsv, do not set --train_npzfile/--test_npzfile.")
            if not args.npzfile:
                raise ValueError("--split_by_taxcsv requires --npzfile.")
            if not args.train_taxcsv or not args.test_taxcsv:
                raise ValueError("--split_by_taxcsv requires --train_taxcsv and --test_taxcsv.")

            dct_map, _, _, _, virus_groups = load_or_create_viral_data(args.npzfile, cache_path=f"{args.npzfile}.pkl")
            train_ids, _ = read_csv_ids(args.train_taxcsv, args.accession_column)
            test_ids, _ = read_csv_ids(args.test_taxcsv, args.accession_column)
            train_ids = unique_preserve(train_ids)
            test_ids = unique_preserve(test_ids)

            overlap = set(train_ids) & set(test_ids)
            if overlap:
                print(f"[SplitByTaxCSV] Overlap between train/test IDs: {len(overlap)} (dropping from test)")
                test_ids = [sid for sid in test_ids if sid not in overlap]

            missing_train = [sid for sid in train_ids if sid not in virus_groups]
            missing_test = [sid for sid in test_ids if sid not in virus_groups]
            if missing_train:
                print(f"[SplitByTaxCSV] Train IDs missing in NPZ: {len(missing_train)}")
                report_dir = os.path.join("results", "split_reports")
                report_path = build_missing_report_path(report_dir, npz_name, args.train_taxcsv, "missing_train_ids")
                if os.path.exists(report_path):
                    print(f"[SplitByTaxCSV] Missing train ID report already exists: {report_path}")
                else:
                    saved_path = write_id_list(report_path, missing_train)
                    if saved_path:
                        print(f"[SplitByTaxCSV] Saved missing train IDs to: {saved_path}")
            if missing_test:
                print(f"[SplitByTaxCSV] Test IDs missing in NPZ: {len(missing_test)}")
                report_dir = os.path.join("results", "split_reports")
                report_path = build_missing_report_path(report_dir, npz_name, args.test_taxcsv, "missing_test_ids")
                if os.path.exists(report_path):
                    print(f"[SplitByTaxCSV] Missing test ID report already exists: {report_path}")
                else:
                    saved_path = write_id_list(report_path, missing_test)
                    if saved_path:
                        print(f"[SplitByTaxCSV] Saved missing test IDs to: {saved_path}")

            train_ids = [sid for sid in train_ids if sid in virus_groups]
            test_ids = [sid for sid in test_ids if sid in virus_groups]

            if not train_ids:
                raise ValueError("No train IDs from --train_taxcsv were found in the NPZ data.")
            if not test_ids:
                raise ValueError("No test IDs from --test_taxcsv were found in the NPZ data.")

            train_groups_full = {sid: virus_groups[sid] for sid in train_ids}
            test_groups = {sid: virus_groups[sid] for sid in test_ids}

            if len(train_ids) < args.cv_folds:
                raise ValueError("cv_folds cannot exceed the number of training samples.")

            splitter = KFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
            for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(train_ids), start=1):
                train_subset_ids = [train_ids[i] for i in train_idx]
                val_subset_ids = [train_ids[i] for i in val_idx]

                train_groups_subset = {v: train_groups_full[v] for v in train_subset_ids}
                val_groups_subset = {v: train_groups_full[v] for v in val_subset_ids}
                train_dataset = make_train_dataset(args, dct_map, train_groups_subset, seqid2labels, log_prefix=f"[Fold {fold_idx}][Train]", log_if_clean=False)
                val_dataset = make_train_dataset(args, dct_map, val_groups_subset, seqid2labels, log_prefix=f"[Fold {fold_idx}][Val]", log_if_clean=False)
                print(f"[Fold {fold_idx}] Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")
                train_loader = build_train_loader(args, train_dataset, collate_train, seed=args.seed + fold_idx)
                val_loader = build_dataloader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_train, seed=args.seed + fold_idx)
                fold_save = os.path.join(pt_dir, f"{timestamp}-fold{fold_idx}-best-{npz_name}.pt")
                train_plans.append((fold_idx, train_loader, val_loader, fold_save))

            print("[Test] VirusInferenceDataset init:")
            test_dataset = make_infer_dataset(args, dct_map, test_groups, seqid2labels, log_prefix="[Test]", log_if_clean=False)
        else:
            if args.train_npzfile and not args.test_npzfile:
                raise ValueError("When using pre-split training files, you must also provide --test_npzfile.")

            if args.train_npzfile:
                train_map, _, _, _, train_groups_full = load_or_create_viral_data(args.train_npzfile, cache_path=f"{args.train_npzfile}.pkl")
                test_map, _, _, _, test_groups = load_or_create_viral_data(args.test_npzfile, cache_path=f"{args.test_npzfile}.pkl")

                train_ids = list(train_groups_full.keys())
                if len(train_ids) < args.cv_folds:
                    raise ValueError("cv_folds cannot exceed the number of training samples.")

                splitter = KFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
                for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(train_ids), start=1):
                    train_subset_ids = [train_ids[i] for i in train_idx]
                    val_subset_ids = [train_ids[i] for i in val_idx]

                    train_groups_subset = {v: train_groups_full[v] for v in train_subset_ids}
                    val_groups_subset = {v: train_groups_full[v] for v in val_subset_ids}
                    train_dataset = make_train_dataset(args, train_map, train_groups_subset, seqid2labels, log_prefix=f"[Fold {fold_idx}][Train]", log_if_clean=False)
                    val_dataset = make_train_dataset(args, train_map, val_groups_subset, seqid2labels, log_prefix=f"[Fold {fold_idx}][Val]", log_if_clean=False)
                    print(f"[Fold {fold_idx}] Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")
                    train_loader = build_train_loader(args, train_dataset, collate_train, seed=args.seed + fold_idx)
                    val_loader = build_dataloader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_train, seed=args.seed + fold_idx)
                    fold_save = os.path.join(pt_dir, f"{timestamp}-fold{fold_idx}-best-{npz_name}.pt")
                    train_plans.append((fold_idx, train_loader, val_loader, fold_save))

                print("[Test] VirusInferenceDataset init:")
                test_dataset = make_infer_dataset(args, test_map, test_groups, seqid2labels, log_prefix="[Test]", log_if_clean=False)
            else:
                dct_map, _, _, _, virus_groups = load_or_create_viral_data(args.npzfile, cache_path=f"{args.npzfile}.pkl")
                unique_virus_ids = list(virus_groups.keys())

                if len(unique_virus_ids) <= args.cv_folds:
                    raise ValueError("The total number of samples must exceed the number of CV folds.")

                train_val_ids, test_ids = train_test_split(unique_virus_ids, test_size=0.2, random_state=args.seed)

                if len(train_val_ids) < args.cv_folds:
                    raise ValueError("The number of training samples must exceed the number of CV folds.")

                splitter = KFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
                for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(train_val_ids), start=1):
                    train_subset = [train_val_ids[i] for i in train_idx]
                    val_subset = [train_val_ids[i] for i in val_idx]

                    train_groups_subset = {v: virus_groups[v] for v in train_subset}
                    val_groups_subset = {v: virus_groups[v] for v in val_subset}
                    train_dataset = make_train_dataset(args, dct_map, train_groups_subset, seqid2labels, log_prefix=f"[Fold {fold_idx}][Train]", log_if_clean=False)
                    val_dataset = make_train_dataset(args, dct_map, val_groups_subset, seqid2labels, log_prefix=f"[Fold {fold_idx}][Val]", log_if_clean=False)
                    print(f"[Fold {fold_idx}] Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")
                    train_loader = build_train_loader(args, train_dataset, collate_train, seed=args.seed + fold_idx)
                    val_loader = build_dataloader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_train, seed=args.seed + fold_idx)
                    fold_save = os.path.join(pt_dir, f"{timestamp}-fold{fold_idx}-best-{npz_name}.pt")
                    train_plans.append((fold_idx, train_loader, val_loader, fold_save))

                print("[Test] VirusInferenceDataset init:")
                test_dataset = make_infer_dataset(args, dct_map, {v: virus_groups[v] for v in test_ids}, seqid2labels, log_prefix="[Test]", log_if_clean=False)

        if not train_plans:
            raise ValueError("No training plan was generated.")

        if len(train_plans) > 1:
            log_lines.append(f"Cross validation folds: {len(train_plans)}")

        best_checkpoint_path = None
        best_val_loss = float("inf")
        total_folds = len(train_plans)

        for fold_idx, train_loader, val_loader, save_path in train_plans:
            print("-" * 60)
            print(f"[Fold {fold_idx}/{total_folds}] Training start")
            domain_transformer, attn_pooler, classifier = init_models(args, device, label_dicts, level_weights)

            fold_logs, fold_best_loss = train_with_val_and_scheduler(train_loader, val_loader, domain_transformer, attn_pooler, classifier, contrastive=args.contrastive, alpha_contrast=args.alpha_contrast, contrastive_pull_weight=args.contrastive_pull_weight, margin_vals=margin_vals, cl_temperature=args.cl_temperature, cl_neg_weight_mode=args.cl_neg_weight_mode, cl_neg_weight_lambda=args.cl_neg_weight_lambda, cl_margin_mode=args.cl_margin_mode, cl_margin_min=args.cl_margin_min, cl_margin_max=args.cl_margin_max, cl_taxpos_mode=args.cl_taxpos_mode, cl_taxpos_weight=args.cl_taxpos_weight, cl_rank_weights=args.cl_rank_weights, cl_view_drop_prob=args.cl_view_drop_prob, cl_use_views=bool(args.cl_use_views), cl_loss_mode=args.cl_loss_mode, cl_margin_rounding=args.cl_margin_rounding, cl_warmup_epochs=args.cl_warmup_epochs, cl_warmup_start=args.cl_warmup_start, num_epochs=args.epochs, lr=args.lr, factor=args.factor, patience=args.scheduler_patience, min_lr=args.min_lr, early_stop_patience=args.early_stop_patience, save_best_path=save_path)
            log_lines.extend([f"[Fold {fold_idx}] {line}" for line in fold_logs])
            if fold_best_loss < best_val_loss:
                best_val_loss = fold_best_loss
                best_checkpoint_path = save_path

        checkpoint_path = best_checkpoint_path
        if checkpoint_path is None:
            raise RuntimeError("Training did not produce a checkpoint file.")
        print(f"Selected best checkpoint: {checkpoint_path} (val_loss={best_val_loss:.4f})")
        log_lines.append(f"Selected best checkpoint: {checkpoint_path} (val_loss={best_val_loss:.4f})")
        # Clean up other fold checkpoints so only the best remains
        all_fold_paths = [p for _, _, _, p in train_plans]
        for p in all_fold_paths:
            if p != checkpoint_path and os.path.exists(p):
                os.remove(p)
                print(f"Removed non-best checkpoint: {p}")

    test_loader = build_dataloader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn_virus_bag, seed=args.seed)

    domain_transformer, attn_pooler, classifier = init_models(args, device, label_dicts, level_weights)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    domain_transformer.load_state_dict(checkpoint["domain_transformer"])
    attn_pooler.load_state_dict(checkpoint["attn_pooler"])
    classifier.load_state_dict(checkpoint["classifier"])

    results = []
    for batch in test_loader:
        batch_results = inference_bag_batch(batch, domain_transformer, attn_pooler, classifier, device)
        results.extend(batch_results)
    test_loss = inference_loss_bag(test_loader, domain_transformer, attn_pooler, classifier, device)
    print(f"Final test_loss={test_loss:.4f}")
    log_lines.append(f"Final test_loss={test_loss:.4f}")

    print(f"Model checkpoint used: {checkpoint_path}")
    log_lines.append(f"Model checkpoint used: {checkpoint_path}")

    end_time = datetime.now()
    duration_str = format_duration(start_time, end_time)
    log_lines.append(f"# Start Time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    log_lines.append(f"# End Time: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    log_lines.append(f"# Duration: {duration_str}")

    performance_report_fusion(results, classifier.levels, save_path=report_csv_path, log_lines=log_lines, args_dict=vars(args), label_status=label_status)

    print("All Done!")


if __name__ == "__main__":
    main()
