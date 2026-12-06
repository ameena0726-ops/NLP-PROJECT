
from collections import Counter

sentences = (
    [["Ali", "plays", "with", "bat"]] * 6
    + [["Sara", "plays", "with", "racket"]] * 2
)

def train_ngram(order):
    ngrams = Counter()
    contexts = Counter()

    for sentence in sentences:
        tokens = ["<s>"] * (order - 1) + sentence + ["</s>"]

        for i in range(order - 1, len(tokens)):
            ngram = tuple(tokens[i-order+1:i+1])
            context = ngram[:-1]

            ngrams[ngram] += 1
            contexts[context] += 1

    return ngrams, contexts

bigram_counts, bigram_contexts = train_ngram(2)
trigram_counts, trigram_contexts = train_ngram(3)

def calculate(sentence, order):
    tokens = ["<s>"] * (order - 1) + sentence + ["</s>"]
    probability = 1.0

    if order == 2:
        counts, contexts = bigram_counts, bigram_contexts
    else:
        counts, contexts = trigram_counts, trigram_contexts

    for i in range(order - 1, len(tokens)):
        ngram = tuple(tokens[i-order+1:i+1])
        context = ngram[:-1]

        denominator = contexts[context]

        if denominator == 0:
            return 0.0

        probability *= counts[ngram] / denominator

    return probability

tests = [
    ["Ali", "plays", "with", "bat"],
    ["Sara", "plays", "with", "racket"],
    ["Ali", "plays", "with", "racket"]
]

for sentence in tests:
    print("\nSentence:", " ".join(sentence))
    print("Chain Rule:", sentences.count(sentence) / 8)
    print("Bigram:", calculate(sentence, 2))
    print("Trigram:", calculate(sentence, 3))
