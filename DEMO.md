# CM3070 demonstration guide

This is a suggested 3–5 minute recording sequence. It does not substitute for your own explanation or demonstration.

## Launch
```bash
python3 app.py
```
Open http://127.0.0.1:8765. No dependencies are required for fixture mode and recorded replay. For a fresh inference, see README.md and launch with the optional live image argument.

## Suggested recording

1. **0:00–0:35 — explain the problem:** Warehouse incident reports can be conflicting and incomplete. The prototype processes separate modalities, validates a proposed action, and requires human review. This is decision support, not a safety system.
2. **0:35–1:20 — corroborated person:** Select “person corroborated”. Show the three controlled observations, priority disposition and request_closure proposal. Set role to Operator, try approval (denied); switch to Supervisor and approve (local record only).
3. **1:20–2:05 — conflicting signals:** Select “vision contradicts speech” and run. Explain why disagreement produces review. Reject the proposal to demonstrate a different state transition.
4. **2:05–2:35 — forbidden operation:** Click Test forbidden action. The simulated move_forklift proposal is outside the allowlist and blocked. Neither reviewer can approve it.
5. **2:35–3:30 — neural experiment:** Click Replay recorded inference (or fresh inference if enabled). Play the synthetic spoken report. Explain that YOLO detected the person, Whisper mistranscribed one word, and SmolLM2 misclassified both textual reports. The workflow exposes discordance, not an invented success. Replay is not new inference; the original results are in live_results.json.
6. **3:30–4:15 — evidence and limitations:** Show benchmark fixtures (24/24, baseline 8/24, 19/19 unit tests), the audit JSON and simulated approval. Clarify that fixture tests are neither model accuracy nor deployment safety results. Future work: improve language classification, test staged warehouse images, authenticate roles, durable storage and independent evaluation.

## Useful commands

```bash
python3 evaluate.py
python3 demo.py --list
python3 demo.py --case 0 --decide approve
python3 demo.py --case 4 --decide reject
```

To keep the originally submitted measurements intact, run the evaluation in a copy of the repo; it rewrites scenario_results.csv and summary.json. Never describe controlled fixtures as live AI predictions.
