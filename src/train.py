
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam

from build_dataset import (
    BATCH_SIZE,
    DATA_PATH,
    TRAIN_RATIO,
    create_sliding_windows,
    encode_text,
)
from dataset import create_dataloader
from models.gru import GRUModel
from models.lstm import LSTMModel
from models.rnn import VanillaRNN

# -----------------------------
# Configuration
# -----------------------------

SEQUENCE_LENGTHS = [32, 64]

EMBEDDING_DIM = 64
HIDDEN_SIZE = 128
NUM_LAYERS = 1
DROPOUT = 0.0

EPOCHS = 10
LEARNING_RATE = 0.001

SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent
    / "outputs"
    / "models"
)


# -----------------------------
# Model Factory
# -----------------------------

def create_model(
    model_name: str,
    vocab_size: int,
) -> nn.Module:
    model_classes = {
        "RNN": VanillaRNN,
        "GRU": GRUModel,
        "LSTM": LSTMModel,
    }

    model_class = model_classes[model_name]

    return model_class(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    )


# -----------------------------
# Data Preparation
# -----------------------------

def prepare_dataloaders(
    sequence_length: int,
):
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

    train_encoded = encode_text(
        train_text,
        char_to_idx,
    )

    validation_encoded = encode_text(
        validation_text,
        char_to_idx,
    )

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

    return (
        train_loader,
        validation_loader,
        vocabulary,
        char_to_idx,
        idx_to_char,
    )


# -----------------------------
# Training
# -----------------------------

def train_one_epoch(
    model: nn.Module,
    dataloader,
    criterion,
    optimizer,
):
    model.train()

    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    for inputs, targets in dataloader:
        inputs = inputs.to(DEVICE)
        targets = targets.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        logits = model(inputs)

        loss = criterion(logits, targets)

        loss.backward()

        optimizer.step()

        batch_size = targets.size(0)

        total_loss += loss.item() * batch_size

        predictions = logits.argmax(dim=1)

        correct_predictions += (
            predictions == targets
        ).sum().item()

        total_samples += batch_size

    average_loss = total_loss / total_samples

    accuracy = correct_predictions / total_samples

    return average_loss, accuracy


# -----------------------------
# Validation
# -----------------------------

def evaluate(
    model: nn.Module,
    dataloader,
    criterion,
):
    model.eval()

    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            logits = model(inputs)

            loss = criterion(logits, targets)

            batch_size = targets.size(0)

            total_loss += loss.item() * batch_size

            predictions = logits.argmax(dim=1)

            correct_predictions += (
                predictions == targets
            ).sum().item()

            total_samples += batch_size

    average_loss = total_loss / total_samples

    accuracy = correct_predictions / total_samples

    return average_loss, accuracy


# -----------------------------
# Save Best Model
# -----------------------------

def save_checkpoint(
    model: nn.Module,
    model_name: str,
    sequence_length: int,
    epoch: int,
    validation_loss: float,
    vocabulary: list[str],
    char_to_idx: dict[str, int],
    idx_to_char: dict[int, str],
):
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "model_name": model_name,
        "model_state_dict": model.state_dict(),
        "vocab_size": len(vocabulary),
        "embedding_dim": EMBEDDING_DIM,
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "sequence_length": sequence_length,
        "epoch": epoch,
        "validation_loss": validation_loss,
        "vocabulary": vocabulary,
        "char_to_idx": char_to_idx,
        "idx_to_char": idx_to_char,
    }

    checkpoint_path = (
        OUTPUT_DIR
        / f"{model_name.lower()}_seq{sequence_length}.pt"
    )

    torch.save(
        checkpoint,
        checkpoint_path,
    )

    print(f"Best model saved: {checkpoint_path}")


# -----------------------------
# Run One Experiment
# -----------------------------

def run_experiment(
    model_name: str,
    sequence_length: int,
):
    print("\n" + "=" * 60)
    print(
        f"Model: {model_name} | "
        f"Sequence Length: {sequence_length}"
    )
    print("=" * 60)

    torch.manual_seed(SEED)

    (
        train_loader,
        validation_loader,
        vocabulary,
        char_to_idx,
        idx_to_char,
    ) = prepare_dataloaders(sequence_length)

    model = create_model(
        model_name,
        vocab_size=len(vocabulary),
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_validation_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        validation_loss, validation_accuracy = evaluate(
            model,
            validation_loader,
            criterion,
        )

        print(
            f"Epoch [{epoch}/{EPOCHS}] "
            f"| Train Loss: {train_loss:.4f} "
            f"| Train Acc: {train_accuracy:.4f} "
            f"| Val Loss: {validation_loss:.4f} "
            f"| Val Acc: {validation_accuracy:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss

            save_checkpoint(
                model=model,
                model_name=model_name,
                sequence_length=sequence_length,
                epoch=epoch,
                validation_loss=validation_loss,
                vocabulary=vocabulary,
                char_to_idx=char_to_idx,
                idx_to_char=idx_to_char,
            )

    print(
        f"\nBest Validation Loss: "
        f"{best_validation_loss:.4f}"
    )


# -----------------------------
# Main
# -----------------------------

def main():
    print(f"Device: {DEVICE}")

    model_names = [
        "RNN",
        "GRU",
        "LSTM",
    ]

    for sequence_length in SEQUENCE_LENGTHS:
        for model_name in model_names:
            run_experiment(
                model_name=model_name,
                sequence_length=sequence_length,
            )


if __name__ == "__main__":
    main()
