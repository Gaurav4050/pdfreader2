"""
Hindi light stemmer (Ramanathan & Rao, 2003, "A Lightweight Stemmer for Hindi").

Strips the longest matching inflectional suffix from the paper's suffix list,
keeping at least MIN_STEM characters of the stem.
"""

SUFFIXES = {
    5: ["ाएंगी", "ाएंगे", "ाऊंगी", "ाऊंगा", "ाइयाँ", "ाइयों", "ाइयां"],
    4: ["ाएगी", "ाएगा", "ाओगी", "ाओगे", "एंगी", "ेंगी", "एंगे", "ेंगे", "ूंगी", "ूंगा",
        "ातीं", "नाओं", "नाएं", "ताओं", "ताएं", "ियाँ", "ियों", "ियां"],
    3: ["ाकर", "ाइए", "ाईं", "ाया", "ेगी", "ेगा", "ोगी", "ोगे", "ाने", "ाना", "ाते",
        "ाती", "ाता", "तीं", "ाओं", "ाएं", "ुओं", "ुएं", "ुआं"],
    2: ["कर", "ाओ", "िए", "ाई", "ाए", "ने", "नी", "ना", "ते", "ीं", "ती", "ता", "ाँ",
        "ां", "ों", "ें"],
    1: ["ो", "े", "ू", "ु", "ी", "ि", "ा"],
}

MIN_STEM = 1


def hindi_stem(word: str) -> str:
    for length in (5, 4, 3, 2, 1):
        if len(word) > length + MIN_STEM - 1:
            for suffix in SUFFIXES[length]:
                if word.endswith(suffix):
                    return word[:-length]
    return word
