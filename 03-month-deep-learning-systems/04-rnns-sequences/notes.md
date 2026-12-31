# RNNs & LSTMs — Engineering Notes

## 1. Sequence tensor contract

This project uses batch-first sequences with shape `[batch, time_steps, features]`. For example, 64 customers with a 12-month history and 3 monthly signals form a tensor of shape `[64, 12, 3]`.

The order of time steps matters. A normal feed-forward MLP treats each row as a fixed vector; a recurrent network updates a hidden state as it moves through the sequence.

## 2. Vanilla RNN

A simple recurrent layer computes:

\[
h_t=\tanh(W_{ih}x_t+W_{hh}h_{t-1}+b).
\]

The same recurrent weights are reused at each time step. The hidden state carries information from the preceding steps. However, repeated multiplication through time can make gradients vanish or explode, making long-range dependencies difficult to learn.

## 3. LSTM intuition

An LSTM adds a cell state and gates that regulate information flow:

- Forget gate: what information should be removed from the old cell state?
- Input gate: what candidate information should be written?
- Output gate: what part of the cell state should become the hidden output?

The gates are learned functions of the current input and previous hidden state. This improves the ability to retain information over longer intervals compared with a vanilla RNN, although it does not remove every optimization or data problem.

## 4. Variable-length sequences

Sequences in a batch may have different lengths. Padding makes them rectangular, but a recurrent model should not treat padding as genuine observations. PyTorch's `pack_padded_sequence` lets the recurrent layer stop at each true length. The implementation supports an optional `lengths` tensor and uses the final hidden state of the last recurrent layer.

## 5. Training considerations

- Normalize sequence features using training sequences only.
- Keep temporal order intact; do not randomly permute time steps.
- Use gradient clipping to reduce exploding-gradient risk.
- A chronological train/validation/test split is often more appropriate for real forecasting than a random split. This educational generator uses a stratified random split because it has no real calendar period.
- If the label is calculated using future information, the sequence model has target leakage. Define a prediction cutoff and include only data observed before it.

## 6. Demo dataset caveat

The standalone sequence exercise generates labelled temporal patterns for learning. The churn mini-project creates a separate simulated history from Month 2 aggregate signals. Neither is a real event stream. Use timestamped event tables and a documented observation window before drawing conclusions about real customer behaviour.
