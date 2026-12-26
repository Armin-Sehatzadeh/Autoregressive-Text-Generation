
import torch

from models.rnn import VanillaRNN

VOCAB_SIZE = 73
EMBEDDING_DIM = 64
HIDDEN_SIZE = 128
SEQUENCE_LENGTH = 32
BATCH_SIZE = 64


def test_rnn():
    model = VanillaRNN(
        vocab_size=VOCAB_SIZE,
        embedding_dim=EMBEDDING_DIM,
        hidden_size=HIDDEN_SIZE,
    )

    dummy_input = torch.randint(
        low=0,
        high=VOCAB_SIZE,
        size=(BATCH_SIZE, SEQUENCE_LENGTH),
    )

    output = model(dummy_input)

    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)

    assert output.shape == (BATCH_SIZE, VOCAB_SIZE)

    print("Vanilla RNN test passed!")


if __name__ == "__main__":
    test_rnn()
