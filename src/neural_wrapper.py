import math

import torch
import torch.nn.functional as F

from .language_model import LanguageModel


class NeuralLanguageModel(LanguageModel):

    def __init__(
        self,
        model,
        vocab,
        model_type,
        device,
        context_size=3
    ):

        self.model = model.to(device)
        self.model.eval()

        self.vocab = vocab

        self.id_to_word = {
            idx: word
            for word, idx in vocab.items()
        }

        self.model_type = model_type
        self.device = device
        self.context_size = context_size

        self.vocab_size = len(vocab)

        self.pad_id = vocab["<pad>"]
        self.unk_id = vocab["<unk>"]
        self.sos_id = vocab["<s>"]
        self.eos_id = vocab["</s>"]

        if model_type not in ["ffnn", "rnn", "lstm"]:
            raise ValueError(
                f"Unsupported model type: {model_type}"
            )

        if set(vocab.values()) != set(range(len(vocab))):
            raise ValueError(
                "Vocabulary IDs must be contiguous."
            )

        if model.vocab_size != len(vocab):
            raise ValueError(
                "Model and vocabulary sizes do not match."
            )

    # ==========================================
    # Vocabulary encoding
    # ==========================================

    def encode(self, tokens):

        return [
            self.vocab.get(token, self.unk_id)
            for token in tokens
        ]

    # ==========================================
    # Vocabulary decoding
    # ==========================================

    def decode(self, token_ids):

        return [
            self.id_to_word.get(idx, "<unk>")
            for idx in token_ids
        ]

    # ==========================================
    # Next-token logits
    # ==========================================

    def _next_token_logits(self, context):

        self.model.eval()

        context = list(context)

        # Ensure sentence-start context
        if not context or context[0] != "<s>":
            context = ["<s>"] + context

        context_ids = self.encode(context)

        with torch.no_grad():

            if self.model_type == "ffnn":

                # Keep only the most recent k tokens
                context_ids = context_ids[
                    -self.context_size:
                ]

                # Left-pad short contexts
                padding_needed = (
                    self.context_size
                    - len(context_ids)
                )

                context_ids = (
                    [self.pad_id] * padding_needed
                    + context_ids
                )

                inputs = torch.tensor(
                    [context_ids],
                    dtype=torch.long,
                    device=self.device
                )

                logits = self.model(inputs)

                return logits[0]

            else:

                inputs = torch.tensor(
                    [context_ids],
                    dtype=torch.long,
                    device=self.device
                )

                logits, _ = self.model(inputs)

                # Prediction at the final timestep
                return logits[0, -1, :]

    # ==========================================
    # Next-word probability distribution
    # ==========================================

    def next_word_probs(self, context):

        logits = self._next_token_logits(context)

        probabilities = F.softmax(
            logits,
            dim=-1
        )

        probabilities = probabilities.cpu().tolist()

        return {
            self.id_to_word[idx]: probability
            for idx, probability in enumerate(
                probabilities
            )
        }

    # ==========================================
    # Sentence log-probability
    # ==========================================

    def log_prob(self, tokens):

        tokens = list(tokens)

        if not tokens or tokens[0] != "<s>":
            tokens = ["<s>"] + tokens

        total_log_prob = 0.0

        for position in range(1, len(tokens)):

            context = tokens[:position]

            target = tokens[position]

            target_id = self.vocab.get(
                target,
                self.unk_id
            )

            logits = self._next_token_logits(
                context
            )

            log_probabilities = F.log_softmax(
                logits,
                dim=-1
            )

            total_log_prob += (
                log_probabilities[target_id].item()
            )

        return total_log_prob

    # ==========================================
    # Temperature-based sentence generation
    # ==========================================

    def generate_sentence(
        self,
        prompt=None,
        max_new_tokens=20,
        temperature=1.0,
        seed=None
    ):

        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(
                "Temperature must be finite and positive."
            )

        if prompt is None:

            tokens = ["<s>"]

        else:

            tokens = list(prompt)

            if not tokens or tokens[0] != "<s>":
                tokens = ["<s>"] + tokens

        generator = None

        if seed is not None:

            generator = torch.Generator(
                device=self.device
            )

            generator.manual_seed(seed)

        for _ in range(max_new_tokens):

            if tokens[-1] == "</s>":
                break

            logits = self._next_token_logits(
                tokens
            ).clone()

            # Prevent unwanted special tokens
            logits[self.pad_id] = float("-inf")
            logits[self.sos_id] = float("-inf")
            logits[self.unk_id] = float("-inf")

            # Apply temperature
            scaled_logits = logits / temperature

            probabilities = F.softmax(
                scaled_logits,
                dim=-1
            )

            # Sample the next token
            next_id = torch.multinomial(
                probabilities,
                num_samples=1,
                generator=generator
            ).item()

            next_word = self.id_to_word[next_id]

            tokens.append(next_word)

            # Stop at sentence end
            if next_word == "</s>":
                break

        # Remove special tokens from output
        generated_words = [
            word
            for word in tokens
            if word not in [
                "<s>",
                "</s>",
                "<pad>"
            ]
        ]

        return " ".join(generated_words)