# Silver VST3 Analyzer

Windows x64 VST3 measurement host (JUCE 8, CMake, Visual Studio 2022). Use only plugins you are authorized to analyze. Review JUCE licensing before distributing binaries.

## Current prototype

The host loads mono/stereo VST3 effects, exposes their editor and captures offline signals, level sweeps, IMD, spectral sweeps, dynamic steps/probes, parameter inventories, individual/batch control maps and two-control endpoint interactions. The **Build Dataset** button creates six paired IEEE float32 WAV clips with a fixed parameter snapshot, reported-latency alignment and a JSON manifest.

## Train baseline models

1. Load the reference effect and choose its settings in the host.
2. Choose the sample rate and click **Build Dataset**. Select a parent directory and locate the new Silver-audio-dataset folder.
3. From the repository root, run:

```powershell
python -m pip install -r Python/requirements.txt
python Python/dataset.py "C:\path\Silver-audio-dataset" --output dataset-report.json
python Python/neural_engine.py "C:\path\Silver-audio-dataset" --output models.json
```

The engine trains a causal multichannel FIR (default 64 taps), a memoryless tanh MLP (32 hidden units, 800 Adam updates), and a temporal MLP with causal lagged samples and exponentially smoothed RMS envelopes (1, 10, 50, 200, 500 ms). Use `--no-temporal` to skip the temporal candidate. Training uses NumPy on CPU; no GPU or PyTorch installation is required. The JSON includes weights, scales, channel layout, sample rate, parameter snapshot and held-out RMSE/ESR. The first second of each clip is excluded from the scored/trained region; FIR history can still use that context. Validation ranks candidate models and is not an independent final test.

FIR weight rows are ordered by input channel, then causal lag (current sample first); columns correspond to output channels. For the MLP, use tanh(input / input_scale @ w1 + b1) @ w2 + b2, then multiply by output_scale.

Temporal feature order is lag-major then envelope-major, with input channels contiguous within each feature. Each envelope updates power as `p = alpha*p + (1-alpha)*x*x`, where `alpha=exp(-1000/(sample_rate*time_ms))`, and exposes `sqrt(p)`. Reset at stream start and preserve state across audio blocks. The nested MLP consumes these features.

Run synthetic tests with `python -m unittest discover -s Python -v`.

## Limits

The six short synthetic clips are only a smoke-test dataset, not enough for production modeling. The current models do not implement adjustable parameters, learned recurrent state, sample-rate conversion or exported VST3 inference. The temporal MLP uses fixed feature memory rather than a TCN or LSTM. Reported latency may not equal measured physical latency; aligned targets with lookahead may be noncausal. The GUI still runs measurements synchronously and plugin isolation/IPC is pending. No real plugin compatibility or fidelity guarantee is implied by compilation or synthetic tests.
