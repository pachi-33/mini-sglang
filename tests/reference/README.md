# Reference implementations

`qwen3_5_reference.py` is the original bring-up harness preserved for
diagnostics. It shares substantial math with the production implementation, so
it is not an independent numerical oracle and is not collected by pytest.

Unit tests in `tests/models/qwen3_5` use small independent formulas where
possible. Future end-to-end numerical tests should compare hidden states or
logits against the official Transformers Qwen3.5 implementation or committed
golden tensors, not only against this harness.
