# Reproducibility sheet
Seed 42. Frozen splits 80/10/10; word vocabulary 38,931, neural input 38,932 with padding. Verify SHA-256 against logs/dataset_sha256.json. Subsets use results/part4/training_subset_indices.json. Original Colab: Tesla T4, 14.56 GiB usable GPU memory, Python 3.13.16, torch 2.14.1+cu130, CUDA 13.0, transformers 5.24.0, datasets 4.8.5, numpy 2.4.6, pandas 2.2.3; NLTK initially 3.9.1, upgraded to 3.10.4 for alignment. See logs/colab_environment.json. Local CPU snapshot in requirements.txt.

Neural: embedding 64, hidden 128, FFNN context 3, dropout .2, Adam .001, 10 epochs maximum, patience 3, recurrent clip 1. FFNN batch 1024; recurrent batch 32 with 1024 padded-token budget. Select best validation loss. BERT: DistilBERT, max length 64, 15% MLM, batch 32, AdamW 2e-5, 3 epochs, mixed precision. Validation-selected configuration; 8,518 filtered test examples. Original GPU checkpoints are excluded from uploads. CPU/GPU timing boundaries differ; pretrained BERT cost excluded.

Run notebooks 01–03 to view classical results; original 00,04,05,06 use Colab/Drive and require checkpoint access or retraining. Expected outputs: toy probabilities .75/.5625/.5625; LSTM PPL 189.65; BERT zero-shot top-5 42.19%. Additional E4 uses fixed saved indices and Laplace k=1 versus unsmoothed; full-size 4-gram and Chain Rule metrics reused from original Part 4. Ablation uses frozen encoded tokens, sklearn English stopword list and Porter stemming, train-only transformed vocabulary. WikiText-2 Raw provenance was verified by exact reproduction of all three dataset splits. No neural retraining performed in this completion pass.

## Additional verification

- Dataset provenance: logs/dataset_provenance.json.
- Raw rows: 44,836.
- Cleaned lines: 21,582.
- Final sentences: 99,100.
- All 20 morphological examples occur in training data.
- Full-token statistical evaluation: 256,334 targets.
- Top-k ties: ascending vocabulary IDs.
- Statistical evaluation command:
  python -m src.statistical_topk
- Results: results/part2/statistical_topk.csv.
- Context examples: results/part2/context_length_examples.csv.
- Add-one smoothing preserves within-context rankings.
- Unseen contexts use deterministic tied-score predictions.
