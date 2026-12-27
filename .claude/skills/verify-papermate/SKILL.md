---
name: verify-papermate
description: Verify PaperMate's Streamlit web UI and worker after changes to account access, paper processing, reading, retrieval, notes, card sharing, or team management.
---

# Verify PaperMate

## Launch

From the checkout root, use an active Python 3.12 virtual environment. On this Windows workstation the interpreter is `.\.venv312\Scripts\python.exe`. Install with `python -m pip install -r requirements-dev.txt`. The primary surface is Streamlit. SQLite and the worker CLI provide independent observations.

```powershell
python scripts/verify_ui.py --browser msedge --output .verify/final-ui
```

On Linux, run `python -m playwright install --with-deps chromium` once, then use `python scripts/verify_ui.py --browser chromium --output .verify/final-ui`. Both commands own the entire launch, doctor, journey and teardown. The harness starts a new loopback port, the real worker and an empty data directory, disables dotenv and external providers, runs startup migrations, registers generated local accounts through the UI and uploads deterministic two-page PDFs. It never attaches to port 8501. Concurrent runs require different output directories.

## Doctor

`Walkthrough.register` checks that the web child or its own launcher descendant owns the listener, `/_stcore/health` returns `ok`, all five task types have heartbeats, the login button is usable, and the newly registered user has a working upload control and a matching DB row. `LocalApp.check` checks both children at each milestone. The source digest covers the entry point, configuration, launcher, worker, health probe, runtime isolation, UI, styling and backend before and after the run. To check that proof against this checkout without launching anything, run this one read-only command after completion.

```powershell
python -B -c "import json,sys,pathlib;sys.path.insert(0,'scripts');from verify_ui import build_fingerprint;d=pathlib.Path('.verify/final-ui');r=json.loads((d/'report.json').read_text(encoding='utf-8'));assert r['status']=='passed' and r['cleanup'] and r['source_sha256']==build_fingerprint() and r['web_pid']!=r['worker_pid'] and r['url'].startswith('http://127.0.0.1:') and 'new account opens its own workspace' in r['checks'] and r['screenshots'] and all((d/p).stat().st_size>0 for p in r['screenshots']);print(len(r['checks']),len(r['screenshots']))"
```

## Drive

Use the Launch command for all [mapped journeys](features/README.md). `scripts/verify_ui.py` selects buttons by role, inputs by visible Chinese labels, Streamlit widgets by stable keys, and document elements by the repository's own CSS classes. The tests exercise user actions and wait for visible UI changes and SQLite commits. Do not set session state, manipulate Streamlit internals or seed records behind the UI. Add a new journey to `Walkthrough.run` when extending the surface.

## Evidence

Keep `.verify/final-ui/report.json`, `server.log` and the named PNG files. Inspect the report's check descriptions, source hash, child PIDs, screenshots, status and cleanup. On failure use the masked `failure.png`, `failure.txt` or the peer equivalents if available. Use a fresh output folder to distinguish a failed run from earlier evidence. The browser allows only loopback requests. The harness uses real PDF processing and checks persisted state with read-only SQLite connections and downloaded file contents. `python scripts/verify_backend.py --suite all` separately exercises the SDK adapters with local responses, real embedded Chroma, offline backup/restore and cleanup on disposable files. A pass covers neither live model endpoints nor a remote deployment. Record missing browser binaries, fonts or credentials as limitations.

## Cleanup

The browser and disposable database close on exit. `scripts/run_local.py` stops only the captured process trees, including Windows virtual-environment child processes. The harness confirms the listener is down and the worker has exited before reporting success. Preserve the proof folder. After interruption, check the report's PIDs and port against the original process start time and command before taking recovery action. Never kill by executable name or run cleanup against normal application data.

An optional companion run uses a loopback model fixture. Follow [model and feedback](features/model.md) for translation, card generation, citation warnings, moderation and private history search.

## Helpers

No executable is stored inside this skill. Use the repository scripts directly. `python scripts/verify_ui.py --browser msedge --preview --no-screenshots --output .verify/preview-ui` checks the disposable preview, bundled sample, source jump and duplicate reuse. `python scripts/verify_ui.py --help` describes browser options and `--no-screenshots` for a quick functional run. That option skips responsive image evidence, so omit it for visual or final verification. `python scripts/benchmark_retrieval.py --output .verify/retrieval.json` measures a fixed synthetic keyword corpus without accessing user papers.

The [review walkthrough](features/review.md) verifies multi-paper search, source numbering, printable evidence, and annotated PDF downloads with the isolated loopback fixture.
