# Dataset Selection — NLP Project

## 1. Dataset Name
WikiText-103 Raw (wikitext-103-raw-v1)

## 2. Dataset Source
- Platform: Hugging Face
- Dataset owner: Salesforce
- Dataset link: https://huggingface.co/datasets/Salesforce/wikitext
- Original content source: Wikipedia articles

## 3. Dataset Description
WikiText-103 is an English text dataset containing more than 100 million tokens extracted from verified Good and Featured Wikipedia articles.

It contains three splits: training, validation, and testing.

## 4. Dataset Statistics

| Split | Number of sentences |
|---|---:|
| Training | 3,985,205 |
| Validation | 8,448 |
| Testing | 9,990 |
| **Total** | **4,003,643** |

Sentence counts were calculated using NLTK sentence tokenization after removing empty lines and Wikipedia heading lines.

## 5. License
The Hugging Face dataset card lists CC BY-SA 3.0 and GFDL in its metadata. Its licensing section also refers to CC BY-SA 4.0. This difference should be checked before redistribution.

## 6. Why We Selected This Dataset
- It contains more than the required 20,000 sentences.
- It provides a large amount of English text.
- It contains complete Wikipedia article text.
- It is suitable for language modelling and next-word prediction.
- It can be used for statistical and deep learning models.

## 7. Intended Use
This dataset will be used for:
- Text preprocessing and tokenization.
- Vocabulary creation.
- Unigram, Bigram, and Trigram models.
- FFNN, RNN, and LSTM models.
- BERT next-word prediction experiments.

## 8. Citation
Merity, S., Xiong, C., Bradbury, J., and Socher, R. (2016). *Pointer Sentinel Mixture Models*. arXiv:1609.07843.

Dataset card: https://huggingface.co/datasets/Salesforce/wikitext
