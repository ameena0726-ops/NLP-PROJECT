import json
import math
from collections import Counter
from pathlib import Path
from collections import Counter, defaultdict


class NGramLM:
    def __init__(self, sentences, vocab_size, order=2,
                 unk_id=1772, bos_id=1773, smoothing_k=1.0,
                 interpolation=False):

        self.order = order
        self.vocab_size = vocab_size
        self.unk_id = unk_id
        self.bos_id = bos_id
        self.eos_id = 1771
        self.smoothing_k = smoothing_k
        self.interpolation = interpolation

        # Store n-gram counts for orders 1 to N
        self.ngram_counts = {
            n: Counter() for n in range(1, order + 1)
        }

        self.context_counts = {
            n: Counter() for n in range(1, order + 1)
        }

        # Train models
        for sentence in sentences:

            # Remove existing BOS, then add padding for each order
            tokens = sentence[1:]

            for n in range(1, order + 1):

                padded = [bos_id] * (n - 1) + tokens

                for i in range(n - 1, len(padded)):

                    ngram = tuple(padded[i-n+1:i+1])
                    context = ngram[:-1]

                    self.ngram_counts[n][ngram] += 1
                    self.context_counts[n][context] += 1

    def get_probability(self, word, context, n):

        context = list(context)

        if n == 1:
            context = []
        else:
            context = (
                [self.bos_id] * max(0, n - 1 - len(context))
                + context[-(n - 1):]
            )

        context = tuple(context)
        ngram = context + (word,)

        count = self.ngram_counts[n][ngram]
        context_count = self.context_counts[n][context]
        k = self.smoothing_k

        denominator = context_count + k * self.vocab_size

        if denominator == 0:
            return 0.0

        return (count + k) / denominator

    def word_probability(self, word, context=()):

        if not self.interpolation:
            useful_context = context[-(self.order - 1):]
            return self.get_probability(
                word, useful_context, self.order
            )

        # Equal-weight interpolation of all available orders
        probabilities = []

        for n in range(1, self.order + 1):
            probabilities.append(
                self.get_probability(
                    word, context, n
                )
            )

        return sum(probabilities) / len(probabilities)

    def log_prob(self, tokens):

        total_log_probability = 0.0
        history = [self.bos_id]

        # Predict words and EOS; do not predict BOS
        for word in tokens[1:]:

            probability = self.word_probability(
                word, history
            )

            if probability <= 0:
                return float("-inf")

            total_log_probability += math.log(probability)
            history.append(word)

        return total_log_probability

    def next_word_probs(self, context=()):

        probabilities = {}

        for word_id in range(self.vocab_size):

            probabilities[word_id] = self.word_probability(
                word_id, context
            )

        return probabilities



def evaluate_model(model, test_sentences):

    total_log_probability = 0.0
    total_words = 0
    zero_probability_count = 0

    for sentence in test_sentences:

        history = [model.bos_id]

        # Exclude BOS, include EOS
        for word in sentence[1:]:

            probability = model.word_probability(
                word, history
            )

            total_words += 1

            if probability <= 0:
                zero_probability_count += 1
            else:
                total_log_probability += math.log(probability)

            history.append(word)

    if zero_probability_count > 0:
        perplexity = float("inf")
    else:
        perplexity = math.exp(
            -total_log_probability / total_words
        )

    zero_rate = (
        zero_probability_count / total_words
    ) * 100

    return perplexity, zero_rate

class ChainRuleLM:
    def __init__(self, sentences, vocab_size, smoothing_k=0.0):
        self.vocab_size, self.smoothing_k = vocab_size, smoothing_k
        self.root = [0, {}]
        for sentence in sentences:
            node = self.root
            for word in sentence[1:]:
                child = node[1].setdefault(word, [0, {}])
                child[0] += 1
                node = child
    def counts(self, context):
        node = self.root
        for word in context:
            if word not in node[1]: return {}, 0
            node = node[1][word]
        return node[1], sum(c[0] for c in node[1].values())
    def word_probability(self, word, context):
        children, total = self.counts(context)
        den = total + self.smoothing_k * self.vocab_size
        return (children.get(word,[0])[0]+self.smoothing_k)/den if den else 0.0
    def log_prob(self, tokens):
        total = 0.0
        for i in range(1,len(tokens)):
            p = self.word_probability(tokens[i],tokens[1:i])
            if not p: return float('-inf')
            total += math.log(p)
        return total
    def next_word_probs(self, context):
        return {i:self.word_probability(i,context) for i in range(self.vocab_size)}

class WordModelAdapter:
    def __init__(self, model, vocabulary):
        self.model, self.vocabulary = model, vocabulary
        self.unk = vocabulary['<UNK>']
    def encode(self, tokens):
        return [self.vocabulary.get(w,self.unk) for w in tokens]
    def log_prob(self, tokens):
        tokens = list(tokens)
        if not tokens or tokens[0] != '<s>': tokens.insert(0,'<s>')
        return self.model.log_prob(self.encode(tokens))
    def next_word_probs(self, context):
        ids = self.encode(context)
        if isinstance(self.model,ChainRuleLM) and ids and ids[0]==self.vocabulary['<s>']: ids=ids[1:]
        probs=self.model.next_word_probs(ids)
        return {w:probs[i] for w,i in self.vocabulary.items()}

def two_step_forecast(model, start):
    if model.order != 2 or model.smoothing_k != 0 or model.interpolation:
        raise ValueError('Use an unsmoothed non-interpolated bigram')
    transitions = defaultdict(dict)
    for (a,b), count in model.ngram_counts[2].items():
        transitions[a][b] = count/model.context_counts[2][(a,)]
    result=Counter()
    for middle,p in transitions.get(start,{}).items():
        for end,q in transitions.get(middle,{}).items(): result[end]+=p*q
    return dict(result)
