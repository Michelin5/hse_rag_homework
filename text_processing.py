import re

import snowballstemmer


STEMMER = snowballstemmer.stemmer("russian")


def stem_tokens(text: str) -> list[str]:
    words = re.findall(r"(?u)\b\w+\b", text.lower().replace("ё", "е"))
    return STEMMER.stemWords(words)
