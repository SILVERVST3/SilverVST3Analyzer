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

## Conditioned control model

Select one continuous automatable parameter and click **Control Dataset**. The host renders five positions (0, 25, 50, 75, 100%) in fresh measurement instances, keeping other eligible controls at their snapshot values. Every position has six matched synthetic clips. Use the new dataset folder:

```powershell
python Python/conditioned.py "C:\path\Silver-conditioned-dataset" --output conditioned-model.json
```

Training uses clips 0–3 at positions 0, 50 and 100%; clips 4–5 at all five positions are scored, with 25 and 75% reserved for interpolation. The other four clips at interpolation positions are not used. The model appends a single centered normalized control value (2*position-1) to temporal features. Training subsamples up to 8192 scored-region frames per clip. Inference state must persist across blocks. Only fixed positions have been characterized; changes during playback are not validated. Hidden plugin state, real audio fidelity and sample rate generalization remain unverified.

## Dual conditioned model

Select two distinct continuous controls in the two parameter selectors and click **Dual Dataset**. The capture uses a 3x3 grid at 0, 50 and 100% for training and four interior combinations (25/75% on both axes) for interpolation scoring. Each of 13 snapshots contains six matched audio pairs. Other eligible controls must retain the original snapshot settings. Linked controls that fail readback checks are rejected.

```powershell
python Python/dual_conditioned.py "C:\path\Silver-dual-dataset" --output dual-model.json
```

36 clips contribute to training, 26 held-out clips contribute to validation (8 at unseen positions), and 16 clips are unused. The MLP receives the two centered normalized values in the order of the exported controls list. It uses up to 4096 sampled frames per training clip, 64 hidden units and 2000 Adam updates by default. This is a bounded fixed grid, not adaptive sampling or continuous automation training.

## Export independent C++ inference

```powershell
python Python/export_cpp.py models.json --output Model.h
python Python/export_cpp.py dual-model.json --output Model.h
```

For fixed-snapshot reports the default is the best validation candidate; use `--kind fir`, `--kind mlp` or `--kind temporal_mlp` to override. The header uses standard C++17 only and embeds weights as constants. Instantiate `silver_generated::Model` once per stream, call `reset()` at stream start and `process(input, controls)` per sample. Array dimensions and trained sample rate are available as static constants. Do not run at a different sample rate without a separately validated resampling path. Conditioned models take normalized control values in training order. The exported model has no Python dependency, no allocation per sample, and retains causal history between calls. It is not yet a JUCE plugin or an independently validated real-time product. C++ parity tests compile generated headers using g++/clang++ on the analysis runner.

## Generate a standalone VST3 project

From the repository root, after training:

```powershell
python Python/generate_vst3.py dual-model.json --output SilverGeneratedPlugin --name "Silver Model" --code Sm01
cmake -S SilverGeneratedPlugin -B SilverGeneratedPlugin/build -A x64
cmake --build SilverGeneratedPlugin/build --config Release --target SilverGenerated_VST3
```

Use a new destination directory and a distinct four-character plugin code for each product. The generated folder includes a GitHub Actions workflow; publish the folder contents (including its hidden .github directory) to a separate repository to build there. The VST3 uses native C++ inference, generic normalized controls (0–2), a basic editor and saved control state. The editor reports whether inference is active. At sample rates other than the trained rate, the plugin passes dry audio and clears unmatched output channels; it is not a resampler. The trained channel layout is required.

The **Generated VST3 smoke build** workflow compiles a synthetic dual-control fixture and uploads a VST3 bundle if successful. This fixture is not a recreation of a reference plugin. Actual DAW loading, audio parity, host automation, CPU performance, tail and latency characterization remain to be validated.

## Native generated VST3 validation

The Generated VST3 smoke build now generates independent NumPy waveform fixtures and compiles a console VST3 host (SilverVst3Check). The host loads the generated bundle through JUCE's VST3 format, checks bus layout, saves/restores normalized parameters and renders audio with multiple block sizes and a final partial block. Six cases cover 48 kHz inference, including different control positions, and dry bypass at 44.1/96 kHz. The comparison fails on nonfinite samples, changed latency, failed state restoration or max absolute error above 2e-5. The CI publishes validation-report.txt and publishes the synthetic VST3 bundle only after a successful check.

To generate a local fixture and checker project:

```powershell
python Python/generator_smoke.py --output generated-smoke --fixture fixture.txt
cmake -S generated-smoke -B generated-smoke/build -A x64
cmake --build generated-smoke/build --config Release --target SilverGenerated_VST3 SilverVst3Check
```

Run SilverVst3Check with the VST3 bundle path and fixture.txt. These tests establish parity with a synthetic Python model, not sonic accuracy against a real reference effect. DAW compatibility, dynamic automation, measured latency/tails, real-time performance and reference fidelity still require independent validation.

## Audio fidelity comparison

Compare aligned float32 WAV renders of the same input with matched settings:

```powershell
python Python/fidelity.py reference.wav candidate.wav --output fidelity.json
python Python/fidelity.py reference.wav candidate.wav --skip-seconds 1 --tone-hz 1000 --output tone-fidelity.json
python Python/fidelity_dataset.py "C:\path\Silver-audio-dataset" models.json --output model-fidelity.json
```

Only supply --tone-hz for a steady single-tone test. Reports include residual RMSE/ESR, peak and RMS differences, windowed spectral band energy, coherent-bin relative phase, 20 ms RMS envelope errors, stereo correlation and mid/side ratios, and optional H2-H15 harmonic measurements below Nyquist. Undefined metrics are null; level calculations use a -300 dBFS numerical floor. No gain normalization or automatic alignment is applied. Use captures of the same stimulus and account for measured latency before comparing. Spectral energy differences are not an estimated transfer function and RMS envelopes do not identify attack/release constants. The dataset command supports fixed, single-control and dual-control training reports and evaluates Python predictions on held-out validation clips. This is separate from compiled-plugin parity tests and not a blind test or a perceptual similarity percentage.

## Integrated modeling workflow

Extract the entire Windows Analyzer artifact, keeping the Python directory next to the executable. Install Python 3.11 x64 and NumPy into the interpreter you intend to use:

```powershell
python -m pip install -r Python/requirements.txt
```

In the Analyzer, capture a dataset using Build Dataset, Control Dataset or Dual Dataset. Enter the Python executable path (or python if it is on PATH), an original product name and a distinct four-character plugin code (e.g. Sm01). Click **Train + Export** and choose the completed dataset folder. The external Python process selects the correct trainer from the manifest, evaluates validation audio and generates a new Silver-model directory beside the dataset. It contains models.json, fidelity.json, status.json, pipeline.log and the Plugin source project. Open Output reveals the result in the file manager. Upload the contents of Plugin (including .github) to a separate repository to compile the VST3.

The timer polls progress without blocking the GUI during Python training. Cancel Training terminates that child process; partial files are retained and status.json may still show the last running stage after cancellation. Do not treat such a directory as a complete result. Capture itself remains synchronous, and reference VST3 processing is not yet isolated. The pipeline creates sources even if validation errors are large; inspect fidelity.json before using them. A complete pipeline is not an audio quality certification. Python and NumPy are still prerequisites; the generated VST3 needs neither.

## Beta 2 — adaptive causal FIR
Fixed-snapshot training retains the Beta 1 candidates and adds a bounded search over FIR (taps, latency in samples): (128,0), (256,0), (256,4), (256,8), (256,16). The training target is shifted by the candidate latency, so the exported runtime is causal and reports the selected delay to the VST3 host. The fidelity evaluator removes that declared delay after zero-flushing the input, matching the capture convention. Validation selects the lowest RMSE; candidate scores are recorded in adaptive_fir_trials. The original dataset format and models remain supported. Use --no-adaptive for the legacy fixed-snapshot training CLI. Conditioned models remain unchanged.

The Beta 2 portable Windows artifact contains the Analyzer, isolated dataset worker, Python scripts and setup guide. Existing Beta 1 captures can be retrained without recapture. The synthetic native smoke build now includes a delayed FIR case and checks reported latency, state, audio and unsupported-rate bypass. The experimental ALFA73 result motivated this design; actual performance on other captures is not guaranteed. No private user dataset or learned coefficients are committed.

## Beta 3 (first increment)

Adds optional bass-weighted fitting of the best adaptive FIR shape, selected only when 20–160 Hz residual/reference energy improves by at least 10% and full-band validation RMSE does not increase. No extra runtime filters or latency; the previous candidates remain available. Training-only causal lowpass weighting (120 Hz) uses bounded normal equations. `--no-bass-refine` retains Beta 2 selection. The pipeline resolves a unique dataset up to four directory levels below the chosen directory, rejects ambiguity, and creates `fidelity.html` alongside JSON reports. The GUI validates product name and code before launching and warns about reference peaks above 0 dBFS. Conditioned training remains unchanged. These are validation-split comparisons, not independent or perceptual tests.

### Beta 3.1 — stable parallel FIR/IIR

For fixed snapshots, the trainer additionally tests fixed first-order lowpass banks at 30/80/160 Hz and 20/40/80/160/320 Hz with the best FIR tap count and latency. Only mixing coefficients are fitted; all poles are strictly inside the unit circle. Hybrid selection requires at least 10% improvement in held low-band ESR and no increase in full-band RMSE. The C++ exporter uses sample-wise recurrence, retains declared latency and estimates linear decay tail. The CLI flag --no-hybrid disables this branch. Independent musical tests and nonlinear saturation are still pending. Existing trained models and conditioned training remain compatible.

### Beta 4 — nonlinear residual models (first increment)

Fixed-snapshot training retains all linear and neural baseline candidates and tries two bounded nonlinear corrections to the best linear model: ridge-fitted even/odd polynomial features, and a tanh residual MLP. Features use causal lagged input and linear output, with no additional lookahead. Candidate admission requires >=2% global RMSE improvement, no held-clip RMSE regression, and <=2% relative bass ESR regression where measurable. The correction is bounded to the observed training residual range with headroom (maximum 4). Models retain exact trained rate, layout and base latency. --no-nonlinear disables the new search. These tests reuse the selection split; no independent saturation, aliasing, oversampling, musical fidelity or multi-control validation is claimed. Existing reports remain exportable.
