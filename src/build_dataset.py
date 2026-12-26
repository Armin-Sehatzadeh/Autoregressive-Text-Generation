
from pathlib import Path

import torch

from dataset import create_dataloader

DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "processed"
    / "first_two_chapters.txt"
)

SEQUENCE_LENGTHS = [32, 64]
TRAIN_RATIO = 0.8
BATCH_SIZE = 64


def decode(
    indices: list[int],
    idx_to_char: dict[int, str],
) -> str:
    return "".join(
        idx_to_char[int(index)]
        for index in indices
    )


def encode_text(
    text: str,
    char_to_idx: dict[str, int],
) -> torch.Tensor:
    return torch.tensor(
        [char_to_idx[character] for character in text],
        dtype=torch.long,
    )


def create_sliding_windows(
    encoded_text: torch.Tensor,
    sequence_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    windows = encoded_text.unfold(
        dimension=0,
        size=sequence_length + 1,
        step=1,
    )

    X = windows[:, :-1]
    y = windows[:, -1]

    return X, y


def build_dataset():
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

    split_index = int(len(text) * TRAIN_RATIO)

    train_text = text[:split_index]
    validation_text = text[split_index:]

    train_encoded = encode_text(train_text, char_to_idx)
    validation_encoded = encode_text(validation_text, char_to_idx)

    print(f"Total characters: {len(text):,}")
    print(f"Vocabulary size: {len(vocabulary)}")
    print(f"Train characters: {len(train_text):,}")
    print(f"Validation characters: {len(validation_text):,}")

    for sequence_length in SEQUENCE_LENGTHS:
        X_train, y_train = create_sliding_windows(
            train_encoded,
            sequence_length,
        )

        X_validation, y_validation = create_sliding_windows(
            validation_encoded,
            sequence_length,
        )

        train_loader = create_dataloader(
            X_train,
            y_train,
            batch_size=BATCH_SIZE,
            shuffle=True,
        )

        validation_loader = create_dataloader(
            X_validation,
            y_validation,
            batch_size=BATCH_SIZE,
            shuffle=False,
        )

        print(f"\n--- Sequence Length: {sequence_length} ---")

        print(f"X_train shape: {X_train.shape}")
        print(f"y_train shape: {y_train.shape}")

        print(f"X_validation shape: {X_validation.shape}")
        print(f"y_validation shape: {y_validation.shape}")

        print(f"Number of training batches: {len(train_loader)}")
        print(
            "Number of validation batches: "
            f"{len(validation_loader)}"
        )

        X_batch, y_batch = next(iter(train_loader))

        print(f"X batch shape: {X_batch.shape}")
        print(f"y batch shape: {y_batch.shape}")

        print("\nFirst training sample:")
        print(f"X: {decode(X_train[0].tolist(), idx_to_char)}")
        print(f"y: {repr(idx_to_char[y_train[0].item()])}")

        print("\nFirst validation sample:")
        print(
            f"X: {decode(X_validation[0].tolist(), idx_to_char)}"
        )
        print(
            f"y: {repr(idx_to_char[y_validation[0].item()])}"
        )


if __name__ == "__main__":
    build_dataset()
