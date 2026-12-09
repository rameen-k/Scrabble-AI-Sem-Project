# engine/lexicon.py

def load_dictionary(filepath="data/enable1.txt"):
    words = set()
    prefixes = set()

    file = open(filepath, "r", encoding="utf-8")
    for line in file:
        word = line.strip().upper()

        # Keep only valid Scrabble words (2 to 15 letters, A-Z only)
        if len(word) >= 2 and len(word) <= 15 and word.isalpha():
            words.add(word)

            # Save every starting piece of the word so we can stop bad paths early
            for i in range(1, len(word) + 1):
                part = word[0:i]
                prefixes.add(part)

    file.close()
    return words, prefixes


def is_valid_word(word, words):
    if word.upper() in words:
        return True
    else:
        return False


def is_valid_prefix(prefix, prefixes):
    if prefix.upper() in prefixes:
        return True
    else:
        return False