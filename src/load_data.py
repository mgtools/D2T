import csv
import json
import os
import pickle
from collections import OrderedDict
from copy import deepcopy
from typing import Dict, Iterable, List, Optional, Set, Union

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

IGNORE_LABEL = -100
DEFAULT_TOKEN_UNIT = "domain"  # "domain": use per-domain rows (exclude global when possible); "protein": use global row per protein

################################
# Viral data loading and caching
################################
def _decode_pid(pid) -> str:
    if isinstance(pid, (bytes, bytearray)):
        return pid.decode("utf8", errors="replace")
    return str(pid)

def _extract_virus_id(pid: str) -> str:
    raw_id = pid.split("|")[0] if pid else pid
    return raw_id.split(".", 1)[0]

def load_or_create_viral_data(npzfile: str, cache_path: str):
    if os.path.exists(cache_path):
        print(f"Loading cached viral data from {cache_path}")
        with open(cache_path, 'rb') as f:
            viral_map, protein_ids, embed_dim, dom_info, virus_groups = pickle.load(f)
    else:
        print("Cache not found. Loading data from NPZ file...")
        viral_map, protein_ids, embed_dim, dom_info, virus_groups = load_viral_data(npzfile)
        with open(cache_path, 'wb') as f:
            pickle.dump((viral_map, protein_ids, embed_dim, dom_info, virus_groups), f)
        print(f"Viral data cached to {cache_path}")
    return viral_map, protein_ids, embed_dim, dom_info, virus_groups


def load_viral_data(npzfile: str):
    data_all = np.load(npzfile, allow_pickle=True)
    protein_ids = data_all['sid']         # list of protein IDs
    domidx = data_all['idx']              # domain indices
    dct_all = data_all['dct']             # domain embedding array
    dom_info = data_all['dom']            # additional domain information
    
    dct_map = {}
    tot = len(protein_ids)
    if len(domidx) < tot + 1:
        raise ValueError(f"Invalid 'idx' array: expected len(idx) >= len(sid)+1, got len(idx)={len(domidx)} and len(sid)={tot}")
    for i in range(tot):
        s = int(domidx[i])
        e = int(domidx[i + 1])
        arr = dct_all[s:e, :]
        pid = _decode_pid(protein_ids[i])
        dct_map[pid] = arr
        protein_ids[i] = pid
    protein_ids = list(protein_ids)
    embed_dim = dct_all.shape[1]
    
    # Group protein IDs by virus
    virus_groups = group_domains_by_virus(protein_ids)
    return dct_map, protein_ids, embed_dim, dom_info, virus_groups

#################################################
# virus-level grouping, label extraction, caching
#################################################

def _ensure_iterable_csvs(tax_csv: Union[str, Iterable[str]]) -> List[str]:
    if isinstance(tax_csv, str):
        csv_paths = [tax_csv]
    else:
        csv_paths = list(tax_csv)
    return [path for path in csv_paths if path]


def _normalize_fieldname(name: str) -> str:
    if name is None:
        return name
    return name.lstrip("\ufeff").strip()


def save_label_dicts(path: str, label_dicts: Dict[str, Dict[str, int]]):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, 'w', encoding='utf8') as f:
        json.dump(label_dicts, f, ensure_ascii=False, indent=2)


def load_label_dicts(path: str) -> Dict[str, Dict[str, int]]:
    with open(path, 'r', encoding='utf8') as f:
        data = json.load(f)
    return {level: {label: int(idx) for label, idx in mapping.items()} for level, mapping in data.items()}


def build_label_dicts(tax_csv: Union[str, Iterable[str]], levels: list, existing_label_dicts: Dict[str, Dict[str, int]] = None, freeze_labels: bool = False, accession_column: str = "Virus GENBANK accession", allowed_ids: Optional[Set[str]] = None):
    """
    Build label dictionaries for each taxonomy level from one or more CSV files.
    - Reads columns such as Realm/Kingdom/Phylum and maps strings to integer indices.
    - Empty values become -100 (ignored during training).
    - When allowed_ids is provided, only rows with accession IDs in the set are used.

    Returns:
      label_dicts: {level: {label_str: idx, ...}}
      seqid2labels: {seqid: [realm_idx, kingdom_idx, phylum_idx, ...]}
    """
    csv_paths = _ensure_iterable_csvs(tax_csv)
    if not csv_paths:
        raise ValueError("At least one taxonomy CSV must be provided")

    if existing_label_dicts is None:
        label_dicts = {lv: {} for lv in levels}
    else:
        label_dicts = {lv: deepcopy(existing_label_dicts.get(lv, {})) for lv in levels}

    next_index: Dict[str, int] = {}
    for lv, mapping in label_dicts.items():
        next_index[lv] = max(mapping.values()) + 1 if mapping else 0

    seqid2labels: Dict[str, List[int]] = {}
    warned_sids = set()
    for csv_path in csv_paths:
        with open(csv_path, 'r', encoding='utf8') as f:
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
                print(f"[LabelDicts] Using '{selected_accession}' column for virus IDs in {csv_path}")
            missing_levels = [lv for lv in levels if lv not in reader.fieldnames]
            if missing_levels:
                raise KeyError(f"Missing taxonomy columns {missing_levels} in {csv_path}")

            for row in reader:
                sid = row.get(selected_accession, "").strip()
                if not sid:
                    continue
                if allowed_ids is not None and sid not in allowed_ids:
                    continue

                label_indices: List[int] = []
                for lv in levels:
                    label_str = row.get(lv, "").strip()
                    if not label_str:
                        label_indices.append(IGNORE_LABEL)
                        continue

                    mapping = label_dicts[lv]
                    if label_str not in mapping:
                        if freeze_labels:
                            label_idx = IGNORE_LABEL
                        else:
                            label_idx = next_index[lv]
                            mapping[label_str] = label_idx
                            next_index[lv] += 1
                    else:
                        label_idx = mapping[label_str]
                    label_indices.append(label_idx)

                existing = seqid2labels.get(sid)
                if existing is not None:
                    conflict = False
                    for old_idx, new_idx in zip(existing, label_indices):
                        if old_idx == IGNORE_LABEL or new_idx == IGNORE_LABEL:
                            continue
                        if old_idx != new_idx:
                            conflict = True
                            break
                    if conflict:
                        if sid not in warned_sids:
                            print(f"[LabelDicts] Warning: conflicting labels for '{sid}' in {csv_path}; keeping last.")
                            warned_sids.add(sid)

                seqid2labels[sid] = label_indices

    return label_dicts, seqid2labels


def build_label_status(tax_csv: Union[str, Iterable[str]], levels: list, label_dicts: Dict[str, Dict[str, int]], accession_column: str = "Virus GENBANK accession"):
    """
    Track per-sequence label status for evaluation.

    Returns:
      seqid2status: {seqid: {level: "known"|"unknown"|"missing"}}
    """
    csv_paths = _ensure_iterable_csvs(tax_csv)
    if not csv_paths:
        raise ValueError("At least one taxonomy CSV must be provided")

    seqid2status: Dict[str, Dict[str, str]] = {}
    for csv_path in csv_paths:
        with open(csv_path, 'r', encoding='utf8') as f:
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
                print(f"[LabelStatus] Using '{selected_accession}' column for virus IDs in {csv_path}")

            missing_levels = [lv for lv in levels if lv not in reader.fieldnames]
            if missing_levels:
                raise KeyError(f"Missing taxonomy columns {missing_levels} in {csv_path}")

            for row in reader:
                sid = row.get(selected_accession, "").strip()
                if not sid:
                    continue

                status_for_sid = seqid2status.get(sid, {})
                for lv in levels:
                    label_str = row.get(lv, "").strip()
                    if not label_str:
                        status = "missing"
                    else:
                        mapping = label_dicts.get(lv)
                        if not mapping:
                            status = "known"
                        elif label_str in mapping:
                            status = "known"
                        else:
                            status = "unknown"
                    status_for_sid[lv] = status
                seqid2status[sid] = status_for_sid

    return seqid2status


def group_domains_by_virus(protein_ids):
    """
    From protein_id (e.g., "IsolateID|Accession|Protein"), extract the unique virus ID
    (first field, Isolate ID) and group proteins belonging to the same virus.
    """
    virus_groups = OrderedDict()
    for pid in protein_ids:
        try:
            virus_id = _extract_virus_id(pid)
        except Exception as e:
            print(f"Error parsing protein id {pid}: {e}")
            continue

        virus_groups.setdefault(virus_id, []).append(pid)
    return virus_groups


def get_virus_label(protein_id, tax_label_map):
    """From protein_id, extract the virus accession, and find the matching label in tax_label_map, returning it as a tensor."""
    virus_id = _extract_virus_id(protein_id)

    if virus_id not in tax_label_map:
        raise KeyError(f"No matching tax label for protein id: {protein_id}")
    return torch.tensor(tax_label_map[virus_id], dtype=torch.long)

#############################
# Token extraction utilities
#############################

def extract_tokens_from_dct(arr_t: torch.Tensor, token_unit: str = DEFAULT_TOKEN_UNIT) -> torch.Tensor:
    """
    Convert a per-protein DCTdomain tensor into token embeddings.

    Expected DCTdomain convention in this repo:
      - arr_t.shape == [num_rows, D]
      - the last row is the global (protein-level) embedding
      - rows before that are per-domain embeddings

    token_unit:
      - "domain": return per-domain rows only (exclude global row when possible)
      - "protein": return a single token [1, D] = global embedding (last row)
    """
    if arr_t.ndim != 2:
        raise ValueError(f"Expected a 2D tensor [L,D], got shape={tuple(arr_t.shape)}")

    token_unit = (token_unit or DEFAULT_TOKEN_UNIT).lower()
    if token_unit not in {"domain", "protein"}:
        raise ValueError(f"token_unit must be 'domain' or 'protein', got {token_unit!r}")

    if arr_t.size(0) == 0:
        return arr_t

    # If there's more than 1 row, drop the last global embedding.
    # If there's only 1 row, keep it (some proteins may have only a global embedding).
    return arr_t[:-1].contiguous() if arr_t.size(0) > 1 else arr_t.contiguous()

def print_virus_summary(prefix: str, used: int, omitted_no_label: int, omitted_no_tokens: int, omitted_too_small: int = 0, include_min_domains: bool = True, no_tokens_label: str = "no tokens after filtering", print_if_clean: bool = True):
    prefix = f"{prefix} " if prefix else ""
    if omitted_no_label or omitted_no_tokens or omitted_too_small:
        msg = (
            f"{prefix}Used viruses: {used}, "
            f"Omitted (without any labels): {omitted_no_label}, "
            f"Omitted ({no_tokens_label}): {omitted_no_tokens}"
        )
        print(msg)
    else:
        if print_if_clean:
            print(f"{prefix}Used viruses: {used}")


######################################
# Dataset classes for virus-level data
#######################################

class VirusBagDataset(Dataset):
    """
    Concatenates all tokens for a virus (all proteins),
    Padding to batch max length and the pad mask are created in the collate fn,
    so attention can be applied over every token at once.
    """
    def __init__(self, viral_map, virus_groups, tax_label_map, token_unit: str = DEFAULT_TOKEN_UNIT, min_domains: int = 0, log_prefix: str = "", log_if_clean: bool = True):
        super().__init__()
        self.samples = []
        self.token_unit = token_unit
        self.min_domains = int(min_domains or 0)
        omitted_no_label = 0
        omitted_no_tokens = 0
        omitted_too_small = 0
        used_viruses = 0

        for virus_id, pids in virus_groups.items():
            try:
                label_tensor = get_virus_label(pids[0], tax_label_map)
            except KeyError:
                continue
            if torch.all(label_tensor.eq(-100)):
                omitted_no_label += 1
                continue

            dom_list = []
            for pid in pids:
                arr_np = viral_map.get(pid)
                if arr_np is None:
                    continue
                arr_t = torch.from_numpy(arr_np)
                dom_list.append(extract_tokens_from_dct(arr_t, token_unit=self.token_unit))
            if not dom_list:
                omitted_no_tokens += 1
                continue

            combined = torch.cat(dom_list, dim=0)  # [L, D], all domains for the virus
            if self.min_domains > 0 and combined.size(0) < self.min_domains:
                omitted_too_small += 1
                continue

            self.samples.append((combined, label_tensor, virus_id))
            used_viruses += 1

        self.omitted_no_label = omitted_no_label
        self.omitted_no_tokens = omitted_no_tokens
        self.omitted_too_small = omitted_too_small
        self.used_viruses = used_viruses
        print_virus_summary(log_prefix, used_viruses, omitted_no_label, omitted_no_tokens, omitted_too_small, print_if_clean=log_if_clean,)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        combined, label_tensor, virus_id = self.samples[idx]
        return combined.float(), label_tensor, virus_id


class VirusInferenceDataset(Dataset):
    """
    Inference dataset: concatenate all tokens per virus (all proteins).
    """
    def __init__(self, viral_map, virus_groups, tax_label_map, token_unit: str = DEFAULT_TOKEN_UNIT, log_prefix: str = "", log_if_clean: bool = True):
        self.samples = []
        self.token_unit = token_unit
        omitted_no_label = 0
        omitted_no_tokens = 0
        used_viruses = 0
        for virus_id, pids in virus_groups.items():
            try:
                label_tensor = get_virus_label(pids[0], tax_label_map)
            except KeyError:
                continue
            if torch.all(label_tensor.eq(-100)):
                omitted_no_label += 1
                continue

            dom_tensors = []
            for pid in pids:
                arr_np = viral_map.get(pid)
                if arr_np is None:
                    continue
                arr_t = torch.from_numpy(arr_np)
                dom_tensors.append(extract_tokens_from_dct(arr_t, token_unit=self.token_unit))
            if not dom_tensors:
                omitted_no_tokens += 1
                continue
            full = torch.cat(dom_tensors, dim=0)  # [L, D]

            self.samples.append((full, label_tensor, virus_id))
            used_viruses += 1

        print_virus_summary(log_prefix, used_viruses, omitted_no_label, omitted_no_tokens, include_min_domains=False, print_if_clean=log_if_clean,)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        full, label_tensor, virus_id = self.samples[idx]
        return full.float(), label_tensor, virus_id

########################################
# Collate functions for batch processing
########################################

def _pad_tokens(token_tensors: List[torch.Tensor]):
    """
    Pad a list of [L_i, D] token tensors to a [B, Lmax, D] batch.

    Returns:
      padded:   [B, Lmax, D]
      indices:  [B, Lmax]  (0..L_i-1 for each sample)
      pad_mask: [B, Lmax]  (True = pad)
      lengths:  [B]
    """
    lengths = torch.tensor([t.size(0) for t in token_tensors], dtype=torch.long)
    padded = pad_sequence(token_tensors, batch_first=True)  # [B, Lmax, D]
    indices = pad_sequence([torch.arange(l) for l in lengths.tolist()], batch_first=True)
    max_len = padded.size(1)
    pad_mask = torch.arange(max_len).expand(len(lengths), max_len) >= lengths.unsqueeze(1)
    return padded, indices, pad_mask, lengths


def collate_fn_virus_bag(batch):
    """Collate for VirusBagDataset (fixed-length padded domains with mask)."""
    dom_tensors, labels, virus_ids = zip(*batch)
    padded_dom, domain_indices, pad_mask, _ = _pad_tokens(list(dom_tensors))
    return padded_dom, domain_indices, pad_mask, torch.stack(labels), list(virus_ids)