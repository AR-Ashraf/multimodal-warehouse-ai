# Warehouse Incident Decision Support — Feature Prototype

This package demonstrates the orchestration and governance feature. Fixture mode uses controlled observations, not AI predictions. A separate **live smoke test was executed** using YOLOv8n, faster-whisper tiny.en and SmolLM2-135M-Instruct. The tiny language model misclassified both reports; the workflow returned review and accepted an inspect_zone proposal for human review only. No real warehouse accuracy or safety claim is made.

## Quick start: browser demonstration (no dependencies)

Requires Python 3.10+; no model downloads, API key, or internet needed for the fixture/replay demonstration.

    git clone https://github.com/AR-Ashraf/multimodal-warehouse-ai.git
    cd multimodal-warehouse-ai
    python3 app.py

Open **http://127.0.0.1:8765** and follow [DEMO.md](DEMO.md).

The dashboard has three distinct experiment types:

- **Controlled fixture:** real Python fusion and validation rules with known inputs, not model inference.
- **Replay recorded inference:** uses actual previously measured YOLO, Whisper and SmolLM2 outputs; reruns fusion and validation in the current process, not neural inference.
- **Fresh inference:** optional live execution of all three models. After the setup below, start the app with `python3 app.py --live-image /path/to/ultralytics/assets/bus.jpg --weights yolov8n.pt`. Use `--text-model /path/to/checkpoint` if the model is stored locally. The dashboard enables its live button. First run may be slow.

The demo binds to localhost; roles are simulated, records are ephemeral and no actuation is possible.

![Architecture](architecture.png)

## Reproduce fixture tests (Python 3.10+; standard library only)
```bash
python evaluate.py
python demo.py --list
python demo.py --case 0 --decide approve
python demo.py --case 4 --decide reject
python demo.py --case 16
```
The evaluation writes scenario_results.csv and summary.json. Exact latency varies by host. The role parameter is simulated, not authenticated identity. Record fingerprints detect changes relative to a trusted copy; they are not signatures. Records reset on exit. No machinery control is present.

## Reproduce the measured live smoke test
Install CPU Torch and torchvision using the official PyTorch installation instructions. Tested package versions: torch 2.6.0+cpu, torchvision 0.21.0+cpu, ultralytics 8.3.40, faster-whisper 1.2.1, transformers 4.48.3. Install the remaining requirements:
```bash
pip install -r requirements-live.txt
```
Retrieve the public checkpoints and cache them locally:
```bash
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
python -c "from faster_whisper import WhisperModel; WhisperModel('tiny.en', device='cpu', compute_type='int8')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('HuggingFaceTB/SmolLM2-135M-Instruct')"
```
The test uses the image bus.jpg bundled with Ultralytics (not a warehouse scene). Locate it using:
```bash
python -c "import ultralytics, pathlib; print(pathlib.Path(ultralytics.__file__).parent / 'assets' / 'bus.jpg')"
```
Run with that image path:
```bash
python live_smoke.py --image /path/to/ultralytics/assets/bus.jpg --weights yolov8n.pt --output live_reproduction.json
```
The bundled speech_fixture.wav is a synthetic 16 kHz mono PCM recording generated using FFmpeg Flite voice slt: "A person is standing inside the marked zone." The same statement is supplied as text. Model weights and the bundled Ultralytics image are not redistributed in this package. The model selects fixed label/action letters based on logits and the application wraps the action in a deterministic schema. Raw logits are not calibrated probabilities.

## Intended stronger model integration (not live-tested)
Install ultralytics, openai-whisper and ffmpeg, then install/start local Ollama and download Llama 3.2 3B (`ollama pull llama3.2:3b`). Download compatible YOLO and Whisper weights; check associated licences. Use your own consented/staged image and English audio:
```bash
python demo.py --live --image sample.jpg --audio sample.wav --text "Person in marked zone" --roi .2 .2 .8 .95 --weights yolov8n.pt
```
This separate adapter uses Llama JSON generation. The ROI is normalised image space, not a calibrated physical perimeter. The COCO model only supports the person-in-zone observation in this adapter; absence is unknown. Do not connect this prototype to machinery or use it as a safety system.

## Evidence
- warehouse.py — late fusion, validation, fingerprint, simulated one-shot approval.
- adapters.py — intended YOLO, Whisper, local Ollama Llama integration.
- evaluate.py — 24 scenario fixtures, 19 validation/state tests, 1,000-iteration in-memory timing (no inference).
- scenario_results.csv, summary.json, test_log.txt — recorded fixture outcomes.
- demo.py and demo_output.txt — console demonstration.
- live_smoke.py, speech_fixture.wav, live_results.json — actual three-model smoke test and resulting review disposition.

## Dashboard integration tests

Run `python3 -m unittest evaluate.SafetyTests test_app` to verify the original 19 validation tests and six HTTP integration tests (including all 24 fixture scenarios).
