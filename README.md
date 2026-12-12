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

## Dataset verification

The dataset is Salesforce/wikitext, configuration
wikitext-2-raw-v1 (WikiText-2 Raw).

All 99,100 sentences were reproduced from the original
dataset using the cleaning pipeline and seed 42.
All three splits matched the frozen dataset exactly.

Verification evidence: logs/dataset_provenance.json.

## Additional statistical results

All 256,334 test targets were evaluated, including EOS and UNK.

| Model | Top-1 | Top-5 | Unseen contexts |
|---|---:|---:|---:|
| Bigram | 20.32% | 37.93% | 0.00% |
| Trigram | 19.60% | 30.44% | 19.26% |
| 4-gram | 12.08% | 16.73% | 54.88% |
| Chain Rule | 3.19% | 4.83% | 87.45% |

Longer contexts increase sparsity. Four real test examples
demonstrate situations where longer contexts help or hurt.

All 20 stemming and lemmatization examples were verified
against the training corpus.

## Reproduce statistical experiments

Run from the repository root:

    python -m src.run_statistical_size
    python -m src.statistical_topk

## Status and limitations

The statistical top-k evaluation covers non-interpolated
models. Ties are resolved using ascending vocabulary IDs.
The shared BERT evaluation uses a separate filtered test set.

Exact duplicate sentences across splits remain a limitation.
The saved best interpolated N-gram predictions have not been
exhaustively cross-checked. Neural checkpoints are not included.

AI assistance was used for coding, analysis and drafting;
students must verify and explain the submission.
