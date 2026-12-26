
from pathlib import Path

DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "processed"
    / "first_two_chapters.txt"
)


def build_vocabulary():
    text = DATA_PATH.read_text(encoding="utf-8")

    vocabulary = sorted(set(text))

    char_to_idx = {
        character: index
        for index, character in enumerate(vocabulary)
    }

    idx_to_char = {
        index: character
        for character, index in char_to_idx.items()
    }

    encoded_text = [
        char_to_idx[character]
        for character in text
    ]

    decoded_text = "".join(
        idx_to_char[index]
        for index in encoded_text
    )

    print(f"Total characters: {len(text):,}")
    print(f"Vocabulary size: {len(vocabulary)}")
    print(f"Encoded text length: {len(encoded_text):,}")

    print("\nMapping examples:")
    for character in ["H", "a", "r", "y", " "]:
        print(f"{repr(character)} -> {char_to_idx[character]}")

    print("\nRound-trip verification:")
    print(f"Original equals decoded: {text == decoded_text}")


if __name__ == "__main__":
    build_vocabulary()
