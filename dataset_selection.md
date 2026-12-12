# Dataset selection
The selected dataset is Salesforce/wikitext, configuration
wikitext-2-raw-v1 (WikiText-2 Raw).

Source: https://huggingface.co/datasets/Salesforce/wikitext

Dataset provenance was verified by reproducing the original
cleaning, sentence tokenization and 80/10/10 splitting
with random seed 42. All three generated splits exactly
matched the saved dataset in content and order.

| Original split | Raw rows | Cleaned lines | Sentences |
|---|---:|---:|---:|
| Training | 36718 | 17556 | 80699 |
| Validation | 3760 | 1841 | 8423 |
| Testing | 4358 | 2185 | 9978 |
| Total | 44836 | 21582 | 99100 |

The dataset contains Wikipedia-derived text distributed
under CC BY-SA/GFDL licensing as described by the dataset card.

The frozen corpus has 99,100 sentences, 2,454,596 lexical tokens and 38,931 vocabulary entries (including boundary and unknown tokens). Train/validation/test counts are 79,280/9,910/9,910. All seven input hashes match the original Colab log. Wikipedia prose supports next-word prediction and sequence modeling. Risks include cultural/topic imbalance and rare-word sparsity; mitigate with subgroup auditing and train-only vocabulary/UNK handling. Exact duplicate sentences across splits are a limitation.

Reference: Merity et al. (2016), Pointer Sentinel Mixture Models, arXiv:1609.07843.
