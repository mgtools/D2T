# D2T
Domain-based Transformer for Viral Taxonomy Classification. 

---

## Installation

```
git clone https://github.com/mgtools/D2T.git
cd D2T
conda env create -f D2T.yaml
conda activate D2T
```

---

## Data and Model Availability
Due to file size limitations, the processed datasets are hosted on Google Drive.

**[Download Domain Embeddings](https://drive.google.com/drive/folders/1iWVh7Mpr0fwzrpia5q5-KkF89p33ArKC?usp=sharing)**

This dataset contains pre-computed protein domain embeddings generated using DCTdomain.

---

## Usage
### 1. Inference with Pre-trained Model
The results/ directory contains the model checkpoint (.pt) trained on the MSL39 closed training set.

1) **MSL39 Closed-Test**. Evaluation on the held-out test set within the MSL39 taxonomy.
```
 python src/main.py \
  --inference_only \
  --checkpoint results/pt/ICTV_MSL39_NCBI+prodigal.pt \
  --npzfile data/ICTV_MSL39_NCBI+prodigal-dct.npz \
  --test_taxcsv data/MSL39_closed_test.csv \
  --label_cache results/labels/ICTV_MSL39_NCBI+prodigal-labels.json \
  --eval_label_cache results/labels/MSL39_closed_train-labels.json \
  --split_by_taxcsv
```

2) **MSL39 Open-Set**. Evaluation on viruses from singleton genera in MSL39 that are excluded from the training label set.
```
python src/main.py \
  --inference_only \
  --checkpoint results/pt/ICTV_MSL39_NCBI+prodigal.pt \
  --npzfile data/ICTV_MSL39_NCBI+prodigal-dct.npz \
  --test_taxcsv data/MSL39_openset.csv \
  --label_cache results/labels/ICTV_MSL39_NCBI+prodigal-labels.json \
  --eval_label_cache results/labels/MSL39_closed_train-labels.json \
  --split_by_taxcsv
```

3) **MSL40 New Genera (Open-Set)**. Evaluation on isolates belonging to newly introduced genera in MSL40.
```
python src/main.py \
  --inference_only \
  --checkpoint results/pt/ICTV_MSL39_NCBI+prodigal.pt \
  --npzfile data/ICTV_MSL40_newly_introduced_NCBI+prodigal-dct.npz \
  --test_taxcsv data/VMR_MSL40_newly_introduced_genera.csv \
  --label_cache results/labels/ICTV_MSL39_NCBI+prodigal-labels.json \
  --eval_label_cache results/labels/MSL39_closed_train-labels.json \
  --split_by_taxcsv
```

### 2. Training the model with new data
To train the model from scratch, prepare an .npz file (via DCTdomain) and taxonomy CSV files.
```
python src/main.py \
  --npzfile data/ICTV_MSL39_NCBI+prodigal-dct.npz \
  --train_taxcsv data/MSL39_closed_train.csv \
  --test_taxcsv data/MSL39_closed_test.csv \
  --split_by_taxcsv
```

### 3. K+D2T
The results/Kraken2/ directory contains Kraken2 classification results. To compare Kraken2 and D2T, or to run the hybrid K+D2T method, please use the provided notebook:
**src/Kraken2+D2T.ipynb**
