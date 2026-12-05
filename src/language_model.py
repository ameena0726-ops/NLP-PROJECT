from abc import ABC, abstractmethod


class LanguageModel(ABC):

    @abstractmethod
    def log_prob(self, tokens: list[str]) -> float:
        """
        Return the natural log probability
        of a token sequence.
        """
        raise NotImplementedError

    @abstractmethod
    def next_word_probs(
        self,
        context: list[str]
    ) -> dict[str, float]:
        """
        Return a probability distribution
        over the next word.
        """
        raise NotImplementedError