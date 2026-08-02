"""
test_model.py

Runs a simple sanity test to verify that the Mini Decoder Language Model
works correctly.

Run:
    python test_model.py
"""

import torch

from model import MiniDecoderLM
from config import VOCAB_SIZE


def run_test():
    """
    Creates a dummy batch, runs it through the model,
    and verifies the output shape.
    """

    batch_size = 2
    seq_len = 10

    # Build model
    model = MiniDecoderLM()

    # Dummy input tokens
    dummy_input = torch.randint(
        low=0,
        high=VOCAB_SIZE,
        size=(batch_size, seq_len),
    )

    # Disable gradients during testing
    with torch.no_grad():
        output = model(dummy_input)

    print("=" * 50)
    print("Mini Transformer Decoder Test")
    print("=" * 50)

    print(f"Input Shape : {dummy_input.shape}")
    print(f"Output Shape: {output.shape}")

    expected_shape = (batch_size, seq_len, VOCAB_SIZE)

    assert output.shape == expected_shape, (
        f"Expected {expected_shape}, "
        f"but got {output.shape}"
    )

    print("\n✅ Test Passed Successfully!")
    print("The Transformer Decoder model is working correctly.")


if __name__ == "__main__":
    run_test()