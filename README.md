# Multi-cue deepfake detection engine

A research prototype that looks at a face video and returns a verdict, a score, a reliability note and the evidence behind
it. It was built as a B.E. final year project (Phase 1, 2026-27, Group 24) at JSS Science and Technology University, Mysuru.

**Status in one paragraph.** A fine-tuned ResNet-18 detects face-swap fakes very well on FaceForensics++ (test AUC 0.98 on
lightly compressed c23 video, 0.81 on heavily compressed c40), generalises partly to DeepFakeDetection (AUC 0.86) and only
weakly to Celeb-DF (AUC 0.70). The idea that gave the project its name, combining several cues and weighting each by video
quality, did **not** improve detection in our experiments. The pulse cue works only on clean video: in a controlled test,
re-encoding clean video with H.264 removes it by CRF 23. See "What worked and what did not".

## Results (all measured; intervals are 95% person-group bootstrap where given)

| Experiment | Result |
|---|---|
| Pulse extraction on clean video (UBFC-rPPG, 5 subjects) | POS and CHROM: 2.7 bpm mean error, correlation 0.92, median SNR about 4 dB |
| Pulse under controlled compression (3 UBFC subjects re-encoded with H.264, 10 s windows) | median POS SNR 3.5 dB uncompressed, 1.4 dB at CRF 8, below 0 at CRF 12, -3.1 dB at CRF 23 (the measurement noise floor is about -3 dB). Heart-rate error stays 6-7 bpm up to CRF 15, then 13 bpm at CRF 18 and 17 bpm at CRF 23. Full-resolution colour (4:4:4) does not rescue it, so the loss is lossy quantization |
| Pulse in compressed deepfake data (real videos only) | FaceForensics++ c23: median SNR -2.4 dB; DeepFakeDetection c23: -3.1 dB. Both at the noise floor |
| Pulse-only classifier, FaceForensics++ c23 (100 videos per type) | test AUC 0.66; the signal came from one out-of-band flicker feature (alone 0.64); without it 0.53 |
| Frequency cue (hand-built features), same subset | AUC 0.64 (cross-validation), 0.66 (validation), 0.70 (test) |
| Frozen ImageNet ResNet-18 + logistic regression, same subset | 0.57, 0.65, 0.57 |
| **Fine-tuned ResNet-18, trained and tested at c23** (979 training videos) | **validation 0.978, test 0.982** (46 real, 184 fake test videos) |
| Effect of training data (255, 497, 979 videos) | test AUC 0.914, 0.944, 0.966 (one run each) |
| Compression mismatch (478 val+test videos) | c23 model: 0.980 at c23, 0.780 at c40. c40 model: 0.840 at c40, 0.795 at c23. c40 test AUC 0.810 |
| Fusing the CNN with the frequency cue; routing by detected quality | no improvement (measured with the smaller 100-video-per-type models) |
| Packaged engine vs the offline experiment, same videos | c23: 0.980 vs 0.982; c40: 0.806 vs 0.810 |
| **DeepFakeDetection (c23), never seen** | **AUC 0.860 (0.817 to 0.901)** on 180 scored videos (20 of 200 got no verdict); at the default thresholds it catches 55% of fakes and flags 8% of real videos. Faces found by the main tracker: 0.942; faces found only by the fallback detector (small faces): 0.765 |
| **Celeb-DF v2, official test list (518 videos), never seen** | **AUC 0.700 (0.650 to 0.758)**; fakes caught: 22% at 5% false alarms, 33% at 10%, 46% at 20%. The engine flags 74% of these videos as unfamiliar |
| Three training seeds at full data (raw model score) | FaceForensics++ test 0.964 (0.960-0.969), DeepFakeDetection 0.838 (0.825-0.847), Celeb-DF 0.683 (0.646-0.710) |
| Training on degraded crops (blur, noise, resize, JPEG) | made it worse: 0.910, 0.773, 0.633 on the same three sets |

## What worked and what did not

Worked: the data pipeline with person-grouped splits and leak controls; pulse extraction on clean video; a fine-tuned CNN
that detects well on FaceForensics++ and improves with more data; a packaged engine that reproduces the experiments;
calibrated score bands, abstention and reliability warnings; an external-dataset evaluator with breakdowns.

Did not work, or not shown:
- The pulse as a detector on compressed video (no recoverable heartbeat; the compression effect itself was already known in the literature).
- Quality-aware fusion and quality-based routing beating a single cue or a single mixed model.
- Degraded-crop training as a route to better generalisation (tried once; it hurt).
- Behavior (blink, gaze, pose) and lip-sync cues: not built. FaceForensics++ has no audio.
- Generalisation beyond FaceForensics++: partial on DeepFakeDetection, weak on Celeb-DF. None of the confounds we checked (real source, detected quality level, how the face was found, the engine's familiarity flag) explains the Celeb-DF gap.
- DFDC and modern generators: untested. Skin-tone analysis: not done.
- Thresholds and score bands set on FaceForensics++ do not transfer: 18% of real Celeb-DF videos reach the high band (0% on FaceForensics++).

## Honest limits

Trained on the first 300 of about 1,000 videos per type of FaceForensics++ (Deepfakes, Face2Face, FaceSwap, NeuralTextures).
The test split has 46 real videos. DeepFakeDetection is represented by 100 real and 100 fake videos from 28 actors. Most
settings were trained once; run-to-run spread on Celeb-DF is about +-0.03 AUC. Real-world video is mostly real, so even a
modest false-alarm rate means most flagged videos would be real. This is not a forensic tool and its output is not evidence.

## Install (Windows, PowerShell)

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
pip install torch torchvision          # use the command from pytorch.org (CUDA build for a GPU)
winget install ffmpeg                  # only for scripts/compression_study.py; open a new PowerShell window afterwards
```
Newer MediaPipe versions need `models\face_landmarker.task` (download from the MediaPipe Face Landmarker page). The fallback face
detector needs `haarcascade_frontalface_default.xml` in `models\` (or the `FACE_CASCADE` environment variable); OpenCV 5.0.0 does not ship it.
Run `python -m pytest -q` (about 2 minutes; `pytest.ini` points it at `tests\`).

## Data layout

`data\FaceForensics` (official download script, `--server EU2`, first 300 videos per type at c23 and c40) with
`splits\train.json`, `val.json`, `test.json`. Optional: `data\ubfc_small` and `data\ubfc_clean` (UBFC-rPPG), `data\DFD`
(DeepFakeDetection), `data\Celeb-DF-v2` (needs an access request). **Do not replace the videos with empty files to save space:**
scripts that read videos now stop with a clear message when most files are empty, and the training scripts need the files to exist.

## Reproduce the experiments, in order

```
python scripts/extract_features.py --compression c23           # pulse features (slow; cached face traces)
python scripts/train_rppg_baseline.py
python scripts/extract_frame_features.py --compression c23     # face crops, frequency and quality features (also c40)
python scripts/train_cue_baseline.py
python scripts/learning_curve.py --fractions 0.25 0.5 1.0 --epochs 6        # does more data help?
python scripts/retrain_all.py                                  # c40 features, final c23 and c40 models, bundle, validation, external run
python scripts/routing_analysis.py ; python scripts/fusion_analysis.py
python scripts/eval_ubfc.py --root data/ubfc_small             # pulse accuracy against recorded ground truth
python scripts/compression_study.py --root data\ubfc_clean --max-subjects 3 --seconds 60 --crf 0 4 8 12 15 18 23
```

## Use the engine

```
python scripts/build_bundle.py                          # packages the trained models into models\bundle
python scripts/analyze_video.py clip.mp4                # verdict, reliability, evidence
python scripts/validate_engine.py --compression c23     # check it reproduces the offline experiment
python scripts/evaluate_external.py --name dfd --real <real folder> --fake <fake folder>
python scripts/evaluate_external.py --name celebdf --list data\Celeb-DF-v2\List_of_testing_videos.txt
python scripts/analyze_external.py --csv cache/external/celebdf.csv     # breakdown by source, level, face path, familiarity flag
python scripts/operating_points.py --ext dfd=cache/external/dfd.csv --ext celebdf=cache/external/celebdf.csv
python scripts/band_report.py --ext celebdf=cache/external/celebdf.csv
python scripts/diagnose_tracker.py --list data\Celeb-DF-v2\List_of_testing_videos.txt --per-class 25
python scripts/generalization_experiment.py --variants none degrade --fractions 1.0 --seeds 3 --tag augment   # needs cache_external_crops.py first
uvicorn api.app:app --port 8000                         # web demo at http://127.0.0.1:8000
```

The verdict comes from the CNN alone (the model matching the detected compression level). The frequency cue and the pulse are
shown as evidence and are not part of the verdict. The engine reports a score band (low below 0.20, high from 0.80, middle in
between, on the calibrated score), abstains when no face is found, and says when a video is unlike the training videos. That
check covers technical quality only, not content, pose, lighting or manipulation type.

## Layout

`engine/` library (preprocessing, cues, training, bundle, engine, external evaluation) | `scripts/` command-line tools | `api/` web demo |
`tests/` pytest suite | `cache/` and `data/` are generated or downloaded and not committed.
