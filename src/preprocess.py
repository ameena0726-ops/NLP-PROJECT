import re
import nltk
import pandas as pd
import matplotlib.pyplot as plt
import unicodedata

from collections import Counter
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.model_selection import train_test_split
from datasets import load_dataset

# Download required NLTK resources
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

print("All libraries imported successfully!")

# Load WikiText-103 Raw dataset
dataset = load_dataset(
    "Salesforce/wikitext",
    "wikitext-2-raw-v1"
)

print("Dataset loaded successfully!")

for split in dataset:
    print(split, ":", len(dataset[split]), "rows")

# Extract text from training data

# Extract text from all dataset splits
raw_data = {}

for split in dataset:
    raw_data[split] = dataset[split]["text"]

    print(
        split,
        "original rows:",
        len(raw_data[split])
    )


# Text cleaning and normalization function
def clean_text(text):
    # Unicode normalization
    text = unicodedata.normalize("NFKC", text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove control characters
    text = "".join(
        char for char in text
        if unicodedata.category(char) != "Cc" or char in "\t\n"
    )

    # Remove WikiText article headings
    text = text.strip()
    if text.startswith("=") and text.endswith("="):
        return ""

    # Replace WikiText special symbols
    text = text.replace("’", "'")
    text = text.replace("@-@", "-")
    text = text.replace("@.@", ".")
    text = text.replace("@,@", ",")

    # Convert to lowercase
    text = text.lower()

    # Normalize numbers
    text = re.sub(r"\d+", "<NUM>", text)

    # Expand common English contractions
    contractions = {
        "can't": "cannot",
        "won't": "will not",
        "n't": " not",
        "'re": " are",
        "'ve": " have",
        "'ll": " will",
        "'d": " would",
        "'m": " am",
    }

    for contraction, replacement in contractions.items():
        text = text.replace(contraction, replacement)

    # Remove emojis and other symbols
    text = "".join(
        char for char in text
        if not (0x1F000 <= ord(char) <= 0x1FAFF)
    )

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


#
# Clean all dataset splits
cleaned_data = {}

for split in raw_data:
    cleaned_lines = []

    for line in raw_data[split]:
        cleaned = clean_text(line)

        if cleaned:
            cleaned_lines.append(cleaned)

    cleaned_data[split] = cleaned_lines

    print(f"\n{split.upper()}")
    print("Original rows:", len(raw_data[split]))
    print("Cleaned lines:", len(cleaned_lines))

# Sentence tokenization for all splits
sentences_data = {}

for split in cleaned_data:
    sentences = []

    for line in cleaned_data[split]:
        sentences.extend(sent_tokenize(line))

    sentences_data[split] = sentences

    print(f"\n{split.upper()} sentences:", len(sentences))

total_sentences = sum(
    len(sentences) for sentences in sentences_data.values()
)

print("\nTOTAL SENTENCES:", total_sentences)

# Combine sentences from all dataset splits
all_sentences = []

for split in sentences_data:
    all_sentences.extend(sentences_data[split])

# Create 80/10/10 split
train_sentences, temp_sentences = train_test_split(
    all_sentences,
    test_size=0.20,
    random_state=42
)

validation_sentences, test_sentences = train_test_split(
    temp_sentences,
    test_size=0.50,
    random_state=42
)

print("\nFINAL DATA SPLIT")
print("Training:", len(train_sentences))
print("Validation:", len(validation_sentences))
print("Testing:", len(test_sentences))

# Save final dataset splits
import os

os.makedirs("dataset/processed", exist_ok=True)

splits_to_save = {
    "train.txt": train_sentences,
    "validation.txt": validation_sentences,
    "test.txt": test_sentences
}

for filename, sentences in splits_to_save.items():
    output_path = os.path.join("dataset/processed", filename)

    with open(output_path, "w", encoding="utf-8") as file:
        file.write("\n".join(sentences))

    print(f"Saved {output_path}: {len(sentences)} sentences")

# Tokenize training sentences
tokenized_train = [
    word_tokenize(sentence)
    for sentence in train_sentences
]

print("\nTOKENIZATION CHECK")
print("First sentence:", train_sentences[0])
print("Tokens:", tokenized_train[0])
print("Total training sentences:", len(tokenized_train))

# Create vocabulary from training data
from collections import Counter

word_counts = Counter()

for sentence_tokens in tokenized_train:
    word_counts.update(sentence_tokens)

print("\nVOCABULARY CHECK")
print("Total tokens:", sum(word_counts.values()))
print("Unique words:", len(word_counts))
print("Top 20 words:", word_counts.most_common(20))

# Create vocabulary and handle rare words

MIN_FREQ = 2

vocabulary = {
    word
    for word, count in word_counts.items()
    if count >= MIN_FREQ
}

vocabulary.add("<UNK>")

print("Vocabulary size:", len(vocabulary))

# Replace rare and unknown words with UNK

def replace_unk(tokenized_sentences, vocabulary):
    return [
        [
            token if token in vocabulary else "<UNK>"
            for token in sentence
        ]
        for sentence in tokenized_sentences
    ]


# Apply to training data
processed_train = replace_unk(tokenized_train, vocabulary)

# Tokenize validation and test data
tokenized_validation = [
    word_tokenize(sentence)
    for sentence in validation_sentences
]

tokenized_test = [
    word_tokenize(sentence)
    for sentence in test_sentences
]

# Apply training vocabulary to validation and test
processed_validation = replace_unk(tokenized_validation, vocabulary)
processed_test = replace_unk(tokenized_test, vocabulary)

print("\nUNK REPLACEMENT CHECK")
print("Training first sentence:", processed_train[0])
print("Validation sentences:", len(processed_validation))
print("Testing sentences:", len(processed_test))

print("Training UNK count:", sum(
    token == "<UNK>"
    for sentence in processed_train
    for token in sentence
))

print("Validation UNK count:", sum(
    token == "<UNK>"
    for sentence in processed_validation
    for token in sentence
))

print("Testing UNK count:", sum(
    token == "<UNK>"
    for sentence in processed_test
    for token in sentence
))

from collections import Counter

# Build trigram counts
ngram_counts = Counter()
context_counts = Counter()

for sentence in tokenized_train:
    tokens = ["<s>", "<s>"] + sentence + ["</s>"]

    for i in range(2, len(tokens)):
        context = tuple(tokens[i-2:i])
        word = tokens[i]

        ngram_counts[context + (word,)] += 1
        context_counts[context] += 1

# Top-1 and Top-5 accuracy
top1_correct = 0
top5_correct = 0
total = 0

k = 0.1
V = len(set(word for sentence in tokenized_train for word in sentence)) + 3

for sentence in tokenized_test:
    tokens = ["<s>", "<s>"] + sentence + ["</s>"]

    for i in range(2, len(tokens)):
        context = tuple(tokens[i-2:i])
        actual_word = tokens[i]

        context_count = context_counts[context]

        # Only observed next words are needed for top predictions.
        candidates = [
            (ngram[-1], count)
            for ngram, count in ngram_counts.items()
            if ngram[:-1] == context
        ]

        # Add-0.1 smoothing gives unseen words equal probability.
        # For ranking, observed candidates have higher probabilities.
        candidates.sort(key=lambda item: item[1], reverse=True)

        predictions = [word for word, count in candidates[:5]]

        # If fewer than 5 observed candidates, fill with UNK.
        while len(predictions) < 5:
            predictions.append("<UNK>")

        if predictions[0] == actual_word:
            top1_correct += 1

        if actual_word in predictions:
            top5_correct += 1

        total += 1

print("\nTOP-1 AND TOP-5 ACCURACY")
print("Total predictions:", total)
print("Top-1 Accuracy:", round(top1_correct / total * 100, 2), "%")
print("Top-5 Accuracy:", round(top5_correct / total * 100, 2), "%")

# Add sentence boundary markers

vocabulary.add("<s>")
vocabulary.add("</s>")

def add_sentence_markers(tokenized_sentences):
    return [
        ["<s>"] + sentence + ["</s>"]
        for sentence in tokenized_sentences
    ]

marked_train = add_sentence_markers(processed_train)
marked_validation = add_sentence_markers(processed_validation)
marked_test = add_sentence_markers(processed_test)

print("\nSENTENCE MARKERS CHECK")
print("First sentence:", marked_train[0])
print("Start marker:", marked_train[0][0])
print("End marker:", marked_train[0][-1])
print("Updated vocabulary size:", len(vocabulary))

# Create word-to-index mapping

word_to_id = {
    word: index
    for index, word in enumerate(sorted(vocabulary))
}

# Convert sentences into numerical IDs

def encode_sentences(sentences, word_to_id):
    return [
        [word_to_id[token] for token in sentence]
        for sentence in sentences
    ]

encoded_train = encode_sentences(marked_train, word_to_id)
encoded_validation = encode_sentences(marked_validation, word_to_id)
encoded_test = encode_sentences(marked_test, word_to_id)

print("\nNUMERICAL ENCODING CHECK")
print("First sentence tokens:", marked_train[0])
print("First sentence IDs:", encoded_train[0])
print("Vocabulary size:", len(word_to_id))
print("Training sentences:", len(encoded_train))
print("Validation sentences:", len(encoded_validation))
print("Testing sentences:", len(encoded_test))

# Save vocabulary and encoded data

import json
import os

os.makedirs("dataset/processed", exist_ok=True)

# Save vocabulary
with open("dataset/processed/vocabulary.json", "w", encoding="utf-8") as file:
    json.dump(word_to_id, file, ensure_ascii=False, indent=4)

# Save encoded datasets
encoded_data = {
    "train": encoded_train,
    "validation": encoded_validation,
    "test": encoded_test
}

with open("dataset/processed/tokenized_data.json", "w", encoding="utf-8") as file:
    json.dump(encoded_data, file)

print("\nFILES SAVED SUCCESSFULLY!")
print("vocabulary.json")
print("tokenized_data.json")

# Stopword analysis

from nltk.corpus import stopwords

stop_words = set(stopwords.words("english"))

all_train_tokens = [
    token
    for sentence in tokenized_train
    for token in sentence
]

stopword_count = sum(
    1 for token in all_train_tokens
    if token in stop_words
)

print("\nSTOPWORD ANALYSIS")
print("Total stopwords:", stopword_count)
print("Top 20 stopwords:", [
    (word, count)
    for word, count in word_counts.most_common()
    if word in stop_words
][:20])


from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.corpus import wordnet

# Download required NLTK resources
nltk.download("wordnet")
nltk.download("omw-1.4")

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

sample_words = [
    "playing", "played", "plays",
    "studies", "studying", "cars",
    "better", "running", "connected",
    "mice", "happily", "happiness",
    "beautiful", "beauties", "relational",
    "computing", "computed", "wolves",
    "children", "went"
]

print("\nSTEMMING VS LEMMATIZATION")
print("-" * 55)
print(f"{'Original':<15}{'Stemmed':<15}{'Lemmatized':<15}")

for word in sample_words:
    stemmed = stemmer.stem(word)
    lemmatized = lemmatizer.lemmatize(word, pos=wordnet.VERB)

    print(f"{word:<15}{stemmed:<15}{lemmatized:<15}")


from collections import Counter
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords

# Use training data only
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

# Original training tokens
original_tokens = [
    token
    for sentence in tokenized_train
    for token in sentence
]

# Ablation 1: Stopword removal
without_stopwords = [
    token for token in original_tokens
    if token not in stop_words
]

# Ablation 2: Stemming
with_stemming = [
    stemmer.stem(token)
    for token in original_tokens
]

# Compare vocabulary sizes
print("\nPREPROCESSING ABLATION")
print("-" * 45)

print("Original tokens:", len(original_tokens))
print("Tokens after stopword removal:", len(without_stopwords))
print("Tokens after stemming:", len(with_stemming))

print("\nOriginal vocabulary:", len(set(original_tokens)))
print("Vocabulary without stopwords:", len(set(without_stopwords)))
print("Vocabulary after stemming:", len(set(with_stemming)))

# Save separate ablation datasets
import json

ablation_data = {
    "original": original_tokens,
    "without_stopwords": without_stopwords,
    "with_stemming": with_stemming
}

with open("dataset/processed/ablation_data.json", "w") as f:
    json.dump(ablation_data, f)

print("\nAblation data saved successfully!")


import matplotlib.pyplot as plt
from collections import Counter
import os

# Count words in original training data
all_tokens = [
    token
    for sentence in tokenized_train
    for token in sentence
]

word_counts = Counter(all_tokens)

# 1. Dataset statistics
total_sentences = len(tokenized_train)
total_tokens = len(all_tokens)
vocabulary_size = len(word_counts)

average_sentence_length = (
    total_tokens / total_sentences
    if total_sentences else 0
)

# 2. Hapax legomena: words occurring exactly once
hapax_words = [
    word for word, count in word_counts.items()
    if count == 1
]

# 3. Top 20 frequent words
top_20 = word_counts.most_common(20)

print("\nDATASET EXPLORATION")
print("-" * 45)

print("Training sentences:", total_sentences)
print("Total tokens:", total_tokens)
print("Average sentence length:", round(average_sentence_length, 2))
print("Vocabulary size:", vocabulary_size)
print("Hapax legomena count:", len(hapax_words))

print("\nTop 20 frequent words:")
for word, count in top_20:
    print(word, ":", count)

# 4. Frequency-rank plot
frequencies = sorted(word_counts.values(), reverse=True)
ranks = range(1, len(frequencies) + 1)

os.makedirs("results/plots", exist_ok=True)

plt.figure(figsize=(10, 6))
plt.plot(ranks, frequencies)
plt.xscale("log")
plt.yscale("log")
plt.xlabel("Word Rank (log scale)")
plt.ylabel("Word Frequency (log scale)")
plt.title("Word Frequency-Rank Distribution")
plt.grid(True)
plt.tight_layout()

plt.savefig("results/plots/frequency_rank.png")
plt.show()

print("\nFrequency-rank plot saved successfully!")


import random
import math
from collections import Counter

def calculate_bigram_perplexity(train_data, test_data):
    unigram_counts = Counter()
    bigram_counts = Counter()

    for sentence in train_data:
        tokens = ["<s>"] + sentence + ["</s>"]

        for i in range(1, len(tokens)):
            unigram_counts[tokens[i-1]] += 1
            bigram_counts[(tokens[i-1], tokens[i])] += 1

    vocabulary = set(
        word for sentence in train_data for word in sentence
    )
    vocabulary.update(["<s>", "</s>", "<UNK>"])
    V = len(vocabulary)

    total_log_prob = 0
    total_words = 0
    k = 0.1

    for sentence in test_data:
        tokens = ["<s>"] + sentence + ["</s>"]

        for i in range(1, len(tokens)):
            previous = tokens[i-1]
            current = tokens[i]

            if previous not in vocabulary:
                previous = "<UNK>"

            if current not in vocabulary:
                current = "<UNK>"
            

            probability = (
                bigram_counts[(previous, current)] + k
            ) / (
                unigram_counts[previous] + k * V
            )

            total_log_prob += math.log(probability)
            total_words += 1

    return math.exp(-total_log_prob / total_words)
print("\nBIGRAM PREPROCESSING ABLATION")
print("-" * 55)

# Setting 1: Original data (stopwords included)
original_vocab_size = len(
    set(word for sentence in tokenized_train for word in sentence)
    | {"<s>", "</s>", "<UNK>"}
)

original_ppl = calculate_bigram_perplexity(
    tokenized_train,
    tokenized_test
)

# Setting 2: Stopwords removed
stop_words = set(stopwords.words("english"))

train_no_stop = [
    [word for word in sentence if word not in stop_words]
    for sentence in tokenized_train
]

test_no_stop = [
    [word for word in sentence if word not in stop_words]
    for sentence in tokenized_test
]

stop_vocab_size = len(
    set(word for sentence in train_no_stop for word in sentence)
    | {"<s>", "</s>", "<UNK>"}
)

stop_ppl = calculate_bigram_perplexity(
    train_no_stop,
    test_no_stop
)

print(f"Original: Vocab={original_vocab_size}, PPL={original_ppl:.2f}")
print(f"Stopwords removed: Vocab={stop_vocab_size}, PPL={stop_ppl:.2f}")

print("\nDATA SPARSITY EXPERIMENT")

random.seed(42)

for percentage in [10, 25, 50, 100]:
    sample_size = int(len(tokenized_train) * percentage / 100)

    sample_train = random.sample(tokenized_train, sample_size)

    perplexity = calculate_bigram_perplexity(
        sample_train,
        tokenized_test
    )

    print(f"{percentage}% training data - Perplexity: {perplexity:.2f}")


from collections import Counter

print("\nCONTEXT GROWTH EXPERIMENT")

for n in [1, 2, 3, 4]:
    contexts = set()

    for sentence in tokenized_train:
        tokens = ["<s>"] * (n - 1) + sentence + ["</s>"]

        for i in range(n - 1, len(tokens)):
            context = tuple(tokens[i-n+1:i]) if n > 1 else ()
            contexts.add(context)

    print(f"{n}-gram distinct contexts: {len(contexts)}")


print("\nMARKOV TRANSITION FORECASTING")
print("-" * 45)

from collections import Counter, defaultdict

transition_counts = defaultdict(Counter)

for sentence in tokenized_train:
    tokens = sentence + ["</s>"]

    for i in range(len(tokens) - 1):
        current_word = tokens[i]
        next_word = tokens[i + 1]

        transition_counts[current_word][next_word] += 1

# Select a sample word
sample_word = "the"

if sample_word in transition_counts:
    total = sum(transition_counts[sample_word].values())

    predictions = transition_counts[sample_word].most_common(5)

    print("Current word:", sample_word)
    print("Next-word predictions:")

    for word, count in predictions:
        probability = count / total
        print(word, "Probability:", round(probability, 4))
else:
    print("Sample word not found.")


# QUANTITATIVE STEMMING VS LEMMATIZATION

from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.corpus import wordnet
from collections import Counter

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

original_tokens = [
    token
    for sentence in tokenized_train
    for token in sentence
]

stemmed_tokens = [
    stemmer.stem(token)
    for token in original_tokens
]

lemmatized_tokens = [
    lemmatizer.lemmatize(token, pos=wordnet.VERB)
    for token in original_tokens
]

print("\nSTEMMING VS LEMMATIZATION QUANTITATIVE COMPARISON")
print("-" * 55)

print("Original token count:", len(original_tokens))
print("Stemmed token count:", len(stemmed_tokens))
print("Lemmatized token count:", len(lemmatized_tokens))

print("Original vocabulary:", len(set(original_tokens)))
print("Stemmed vocabulary:", len(set(stemmed_tokens)))
print("Lemmatized vocabulary:", len(set(lemmatized_tokens)))

print("Quantitative comparison completed!")




