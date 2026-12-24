"""Reference token and edit counting for one English utterance."""

import re
import unicodedata


def tokens(text):
    text = (
        unicodedata.normalize("NFKC", text).casefold().replace("’", "").replace("'", "")
    )
    return re.findall("[a-z0-9]+", text)


def word_counts(reference, prediction):
    """Return (reference word count, Levenshtein edits), without capping WER."""
    ref = tokens(reference)
    hyp = tokens(prediction)
    distance = list(range(len(hyp) + 1))
    for i, word in enumerate(ref, 1):
        current = [i]
        for j, guess in enumerate(hyp, 1):
            current.append(
                min(
                    distance[j] + 1,
                    current[j - 1] + 1,
                    distance[j - 1] + (word != guess),
                )
            )
        distance = current
    return len(ref), distance[-1]
