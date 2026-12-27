import argparse
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

from models.gru import GRUModel
from models.lstm import LSTMModel
from models.rnn import VanillaRNN

# -----------------------------
# Configuration
# -----------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "outputs" / "models"
OUTPUT_DIR = BASE_DIR / "outputs" / "generated_texts"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# -----------------------------
# Model Factory
# -----------------------------

def create_model(checkpoint: dict) -> torch.nn.Module:
    model_classes = {
        "RNN": VanillaRNN,
        "GRU": GRUModel,
        "LSTM": LSTMModel,
    }

    model_name = checkpoint["model_name"]

    model_class = model_classes[model_name]

    return model_class(
        vocab_size=checkpoint["vocab_size"],
        embedding_dim=checkpoint["embedding_dim"],
        hidden_size=checkpoint["hidden_size"],
        num_layers=checkpoint["num_layers"],
        dropout=checkpoint["dropout"],
    )


# -----------------------------
# Load Model
# -----------------------------

def load_model(
    model_name: str,
    sequence_length: int,
):
    checkpoint_path = (
        MODEL_DIR
        / f"{model_name.lower()}_seq{sequence_length}.pt"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True,
    )

    model = create_model(checkpoint)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model, checkpoint


# -----------------------------
# Generate Text
# -----------------------------

def generate_text(
    model: torch.nn.Module,
    seed: str,
    num_chars: int,
    sequence_length: int,
    char_to_idx: dict[str, int],
    idx_to_char: dict[int, str],
    temperature: float = 1.0,
) -> str:

    if len(seed) != sequence_length:
        raise ValueError(
            f"Seed must contain exactly "
            f"{sequence_length} characters. "
            f"Received: {len(seed)}"
        )

    unknown_chars = [
        character
        for character in seed
        if character not in char_to_idx
    ]

    if unknown_chars:
        raise ValueError(
            f"Seed contains unknown characters: {unknown_chars}"
        )

    if num_chars < 0:
        raise ValueError(
            "Number of generated characters cannot be negative."
        )

    if temperature <= 0:
        raise ValueError(
            "Temperature must be greater than zero."
        )

    input_indices = [
        char_to_idx[character]
        for character in seed
    ]

    context = torch.tensor(
        [input_indices],
        dtype=torch.long,
        device=DEVICE,
    )

    generated_text = seed

    with torch.no_grad():

        for _ in range(num_chars):

            logits = model(context)

            logits = logits / temperature

            probabilities = F.softmax(
                logits,
                dim=-1,
            )

            next_character_idx = torch.multinomial(
                probabilities,
                num_samples=1,
            )

            next_character_idx = next_character_idx.item()

            next_character = idx_to_char[
                next_character_idx
            ]

            generated_text += next_character

            next_token = torch.tensor(
                [[next_character_idx]],
                dtype=torch.long,
                device=DEVICE,
            )

            context = torch.cat(
                [context[:, 1:], next_token],
                dim=1,
            )

    return generated_text


# -----------------------------
# Save Generated Text
# -----------------------------

def save_generated_text(
    generated_text: str,
    model_name: str,
    sequence_length: int,
) -> Path:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_path = (
        OUTPUT_DIR        / f"{model_name.lower()}_seq{sequence_length}_{timestamp}.txt"
    )

    output_path.write_text(
        generated_text,
        encoding="utf-8",
    )

    return output_path


# -----------------------------
# Main
# -----------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Generate text using trained recurrent models."
    )

    parser.add_argument(
        "--model",
        type=str,
        choices=["RNN", "GRU", "LSTM"],
        required=True,
    )

    parser.add_argument(
        "--sequence-length",
        type=int,
        choices=[32, 64],
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--num-chars",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
    )

    args = parser.parse_args()

    model, checkpoint = load_model(
        model_name=args.model,
        sequence_length=args.sequence_length,
    )

    generated_text = generate_text(
        model=model,
        seed=args.seed,
        num_chars=args.num_chars,
        sequence_length=checkpoint["sequence_length"],
        char_to_idx=checkpoint["char_to_idx"],
        idx_to_char=checkpoint["idx_to_char"],
        temperature=args.temperature,
    )

    output_path = save_generated_text(
        generated_text=generated_text,
        model_name=args.model,
        sequence_length=args.sequence_length,
    )

    print("\n" + "=" * 60)
    print("Generated Text")
    print("=" * 60)

    print(generated_text)

    print("\n" + "=" * 60)
    print(f"Seed length: {len(args.seed)}")
    print(f"Generated characters: {args.num_chars}")
    print(f"Total text length: {len(generated_text)}")
    print(f"Model: {args.model}")
    print(f"Temperature: {args.temperature}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()