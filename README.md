# Comparative Language Modeling & Next-Word Prediction

NLP complex computing project: count-based Chain Rule and Markov/N-gram models, FFNN, RNN, LSTM and DistilBERT. The frozen corpus contains 99,100 sentences; 79,280/9,910/9,910 train/validation/test and 38,931 word-level vocabulary entries.

## Setup
Create a Python environment and install `requirements.txt` (the supplied local environment snapshot). For GPU use the Colab setup notebook instead of the CPU PyTorch pin. From the repository root run `jupyter notebook` after installing Jupyter Notebook if necessary. The first three notebooks display saved measured outputs; 04–06 retain the original Colab experiments and their Drive paths. Checkpoints are not included; training or access to the original Drive is needed to regenerate neural predictions. Do not run the legacy preprocessing script over the frozen dataset.

## Layout
- `dataset/processed`: frozen inputs; verify against `logs/dataset_sha256.json`.
- `src`: model implementations and training utilities; `statistical_legacy.py` preserves original script.
- `notebooks/00–06`: setup, exploration, preprocessing, statistical models, neural models, BERT, comparison.
- `results/part2`: additional classical experiments; `results/part3a`, `part3b`, `part4`: original experiment outputs.
- `plots`: figures; `REPRODUCIBILITY.md`: environment and limitations.

## Results
One-layer LSTM achieves test perplexity 189.65 versus 396.79 for the validation-selected interpolated bigram (52.2% reduction). Zero-shot DistilBERT achieves 15.36% top-1 and 42.19% top-5 on 8,518 shared last-word examples. Fine-tuning improves the synthetic dependency task but reduces shared last-word accuracy. BERT perplexity is not comparable.

## Status and limitations
Raw corpus provenance is unresolved (scripts request WikiText-2, earlier note says WikiText-103). Raw document counts and original before/after evidence cannot be verified from frozen processed files. E3 uses shared filtered last-word accuracy; full-token statistical top-k is not independently measured here. The saved best N-gram predictions have not been exhaustively cross-checked. See report and reproducibility sheet. AI assistance was used for coding, analysis and drafting; students must verify and explain the submission.
