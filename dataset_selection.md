# Dataset selection
The source scripts request Salesforce/wikitext, configuration wikitext-2-raw-v1 (https://huggingface.co/datasets/Salesforce/wikitext). The earlier note identified WikiText-103; raw provenance cannot be established from the uploaded processed files. Confirm the actual download with the dataset owner before submission. The dataset card describes Wikipedia-derived text and CC BY-SA/GFDL licensing; confirm applicable version before redistribution.

The frozen corpus has 99,100 sentences, 2,454,596 lexical tokens and 38,931 vocabulary entries (including boundary and unknown tokens). Train/validation/test counts are 79,280/9,910/9,910. All seven input hashes match the original Colab log. Wikipedia prose supports next-word prediction and sequence modeling. Risks include cultural/topic imbalance and rare-word sparsity; mitigate with subgroup auditing and train-only vocabulary/UNK handling. Exact duplicate sentences across splits are a limitation.

Reference: Merity et al. (2016), Pointer Sentinel Mixture Models, arXiv:1609.07843.
