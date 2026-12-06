import torch
import torch.nn.functional as F

from .language_model import LanguageModel


class BertLanguageModel(LanguageModel):

    def __init__(
        self,
        model,
        tokenizer,
        device,
        max_length=64
    ):

        self.model = model.to(device)
        self.model.eval()

        self.tokenizer = tokenizer
        self.device = device
        self.max_length = max_length

        self.vocab_size = len(tokenizer)

        self.special_tokens = {
            "<s>",
            "</s>",
            "<pad>"
        }

        if max_length < 3:
            raise ValueError(
                "Maximum length must be at least 3."
            )

        if max_length > model.config.max_position_embeddings:
            raise ValueError(
                "Maximum length exceeds model capacity."
            )

    def prepare_masked_input(self, context):

        # Remove word-level sentence boundary tokens
        context = [
            token
            for token in context
            if token not in self.special_tokens
        ]

        # Support both toy and actual unknown tokens
        context = [
            self.tokenizer.unk_token
            if token in {"<unk>", "<UNK>"}
            else token
            for token in context
        ]

        context_text = " ".join(context)

        context_ids = self.tokenizer.encode(
            context_text,
            add_special_tokens=False,
            verbose=False
        )

        # Reserve space for CLS, MASK and SEP
        available_length = self.max_length - 3

        if available_length == 0:
            context_ids = []
        else:
            context_ids = context_ids[-available_length:]

        input_ids = (
            [self.tokenizer.cls_token_id]
            + context_ids
            + [self.tokenizer.mask_token_id]
            + [self.tokenizer.sep_token_id]
        )

        mask_index = len(input_ids) - 2

        inputs = {
            "input_ids": torch.tensor(
                [input_ids],
                dtype=torch.long,
                device=self.device
            ),

            "attention_mask": torch.ones(
                (1, len(input_ids)),
                dtype=torch.long,
                device=self.device
            )
        }

        return inputs, mask_index

    def _next_token_logits(self, context):

        self.model.eval()

        inputs, mask_index = (
            self.prepare_masked_input(context)
        )

        with torch.no_grad():

            outputs = self.model(**inputs)

            mask_logits = outputs.logits[
                0,
                mask_index,
                :
            ]

        return mask_logits

    def next_word_probs(self, context):

        logits = self._next_token_logits(context)

        probabilities = F.softmax(
            logits,
            dim=-1
        ).cpu().tolist()

        tokens = self.tokenizer.convert_ids_to_tokens(
            list(range(len(probabilities)))
        )

        return {
            token: probability
            for token, probability in zip(
                tokens,
                probabilities
            )
        }

    def predict_top_k(self, context, k=5):

        logits = self._next_token_logits(context)

        probabilities = F.softmax(
            logits,
            dim=-1
        )

        top_probs, top_ids = torch.topk(
            probabilities,
            k=min(k, self.vocab_size)
        )

        predictions = []

        for probability, token_id in zip(
            top_probs,
            top_ids
        ):

            token = self.tokenizer.convert_ids_to_tokens(
                token_id.item()
            )

            predictions.append(
                (token, probability.item())
            )

        return predictions

    def log_prob(self, tokens):

        raise NotImplementedError(
            "BERT does not provide autoregressive "
            "sentence log-probabilities."
        )