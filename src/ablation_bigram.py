import math
from collections import Counter
from nltk.corpus import stopwords

# Load saved sentences
def load_data(path):
    with open(path, "r", encoding="utf-8") as file:
        return [line.strip().split() for line in file if line.strip()]


train_data = load_data("dataset/processed/train.txt")
test_data = load_data("dataset/processed/test.txt")


def bigram_perplexity(train, test, k=0.1):
    unigram_counts = Counter()
    bigram_counts = Counter()

    for sentence in train:
        tokens = ["<s>"] + sentence + ["</s>"]

        for i in range(1, len(tokens)):
            unigram_counts[tokens[i - 1]] += 1
            bigram_counts[(tokens[i - 1], tokens[i])] += 1

    vocabulary = {
        word for sentence in train for word in sentence
    }
    vocabulary.update(["<s>", "</s>", "<UNK>"])
    V = len(vocabulary)

    total_log_prob = 0
    total_words = 0

    for sentence in test:
        tokens = ["<s>"] + sentence + ["</s>"]

        for i in range(1, len(tokens)):
            previous = tokens[i - 1]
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

    return math.exp(-total_log_prob / total_words), V


# Experiment 1: Original data
original_ppl, original_vocab = bigram_perplexity(
    train_data, test_data
)

# Experiment 2: Stopwords removed
stop_words = set(stopwords.words("english"))

train_no_stop = [
    [word for word in sentence if word not in stop_words]
    for sentence in train_data
]

test_no_stop = [
    [word for word in sentence if word not in stop_words]
    for sentence in test_data
]

stop_ppl, stop_vocab = bigram_perplexity(
    train_no_stop, test_no_stop
)

print("\nBIGRAM PREPROCESSING ABLATION")
print("-" * 50)
print(f"{'Setting':<25}{'Vocabulary':<12}{'Perplexity'}")
print("-" * 50)
print(f"{'Original':<25}{original_vocab:<12}{original_ppl:.2f}")
print(f"{'Stopwords removed':<25}{stop_vocab:<12}{stop_ppl:.2f}")