## Train
python src/main.py \
  --npzfile data/ICTV_MSL39_NCBI+prodigal-dct.npz \
  --train_taxcsv data/MSL39_closed_train.csv \
  --test_taxcsv data/MSL39_closed_test.csv \
  --split_by_taxcsv


## MSL39 Inference (load a checkpoint)
# MSL39 closed-test
python src/main.py \
  --inference_only \
  --checkpoint results/pt/ICTV_MSL39_NCBI+prodigal.pt \
  --npzfile data/ICTV_MSL39_NCBI+prodigal-dct.npz \
  --test_taxcsv data/MSL39_closed_test.csv \
  --label_cache results/labels/ICTV_MSL39_NCBI+prodigal-labels.json \
  --eval_label_cache results/labels/MSL39_closed_train-labels.json \
  --split_by_taxcsv

# MSL39 openset
python src/main.py \
  --inference_only \
  --checkpoint results/pt/ICTV_MSL39_NCBI+prodigal.pt \
  --npzfile data/ICTV_MSL39_NCBI+prodigal-dct.npz \
  --test_taxcsv data/MSL39_openset.csv \
  --label_cache results/labels/ICTV_MSL39_NCBI+prodigal-labels.json \
  --eval_label_cache results/labels/MSL39_closed_train-labels.json \
  --split_by_taxcsv

# MSL40 new genera
python src/main.py \
  --inference_only \
  --checkpoint results/pt/ICTV_MSL39_NCBI+prodigal.pt \
  --npzfile data/ICTV_MSL40_newly_introduced_NCBI+prodigal-dct.npz \
  --test_taxcsv data/VMR_MSL40_newly_introduced_genera.csv \
  --label_cache results/labels/ICTV_MSL39_NCBI+prodigal-labels.json \
  --eval_label_cache results/labels/MSL39_closed_train-labels.json \
  --split_by_taxcsv