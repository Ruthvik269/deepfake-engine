# PROJECT CONTEXT: Multi-Cue Deepfake Detection Engine

Hand-over of a project built over a long chat with Claude (chat app, no access to the user's machine; code was delivered as
`update-*.zip` files that the user extracted). **The user's local repo is the source of truth.** This file was written from the
conversation, not from the repo: if the repo and this file disagree, trust the repo and tell the user.
**Updated at the end of Phase 2 (9 November 2026).** Phase 1 content that still holds is kept; Phase 2 additions are marked "(Phase 2)".

How to start: read this file fully, then do the "FIRST ACTIONS" in section 12.

---------------------------------------------------------------------------------------------------------------------

## 1. The project in one paragraph

A research prototype that takes a face video and returns a verdict, a score band, a reliability note and the evidence from several
cues. Original plan: six cues (pulse/rPPG, behavior, lip-sync, frequency, spatial, learned pulse map) fused by a quality-aware
attention layer with calibration. Reality: one cue works well (a fine-tuned ResNet-18 on face crops); the pulse works only on clean,
uncompressed video (a controlled re-encoding study shows it is gone by H.264 CRF 23); fusing cues and routing by video quality did
NOT improve detection. **Phase 2** retrained on the full FaceForensics++ dataset (in-domain AUC 0.967 -> 0.985 on the same full test split;
c40 0.828 -> 0.897) and tried two generalisation ideas (frozen foundation features, self-blended-image training): none improved
cross-dataset results (DeepFakeDetection about 0.87, Celeb-DF about 0.66-0.70). The demo was upgraded for a live, offline laptop demo
(samples, reference panel, Grad-CAM heatmaps, launcher, readiness check, `DEMO.md`). The models in `models\bundle` are the Phase 2 models.

Title used in the college deck: "Multi-Cue Deepfake Detection: A Quality-Aware Video Analysis Engine". B.E. Final Year Project, 2026-27,
Group 24, JSS Science and Technology University, Mysuru. **Phase 1 evaluation is completed. Phase 2: live demo from the user's laptop by the
end of November 2026 (date not fixed yet).**
Team: Raksha B R (01JST23UCS115); Rachamadugu Sai Ruthvik (01JST23UCS112, the person chatting); Simran Srinath (01JST23UCS143);
Jai Shashidhar Prasad (01JST23UCS053). Guide: Prof. Raksha R (listed as first author on the paper).
GitHub: github.com/Ruthvik269/deepfake-engine (private).

## 2. Working agreements (follow these)

- **Honesty over impressiveness.** Never claim a result that was not measured; say "not tested" when something is not tested. Several
  earlier assistant statements were wrong and had to be corrected (see section 9). Run code before saying it works.
- **Never use random splits.** Use the official FaceForensics++ splits (pair grouped). Never tune on the test split or on external
  datasets. Report 95% person-group bootstrap intervals. Training runs are not fully deterministic on the GPU (the same seed gave
  Celeb-DF AUC 0.667 and 0.710 in two runs): treat differences of a few points as noise unless seeds are repeated.
- **Compare models on the same videos.** Phase 1 numbers (230-video test subset) and Phase 2 numbers (full test split) are not
  comparable; `retrain_all.py --full` scores the old and new bundles on the same full split for this reason.
- **Never overwrite the demo's models without a fair comparison.** New models go to `models\bundle_v2`-style folders first; keep
  `models\bundle_v1` (Phase 1) and `models\bundle_v2` (Phase 2) as fallbacks (models are not in git).
- **Demo stability first until the demo is over.** Feature freeze about three days before the demo date: bug fixes only after that.
- **Do not ask the user to record their own videos.** Use available data. Prefer copy-paste commands; never put placeholders like
  `<same as before>` in a command (PowerShell treats `<` as an operator); look up the real value instead.
- Ask before large downloads (disk and time) and before anything touching dataset terms of use. Never redistribute data or commit
  `data/`, `cache/`, `models/` weights or `samples/`.
- **Never replace dataset videos with empty files to save space.** That trick broke `validate_engine.py` and forced a re-download.
  Scripts that decode videos call `require_real_videos` and stop with a clear message if most files are tiny.
- Windows 11 + PowerShell. Use `\` paths in user-facing commands. Keep code cross-platform, and remember Windows-only failure modes
  (section 9): the assistant's Linux sandbox does not reproduce them.
- Every new module gets tests. Full suite about 2-3 minutes. Keep torch and mediapipe lazy-imported so most tests run without them.
- Keep outputs plain and short; explain results in plain English with numbers and what they do and do not show.
- The user asked that CLAUDE.md be updated only once, at the end (of a phase). This is the end-of-Phase-2 update; do not re-edit it after every step.
- **Paper and integrity: see section 10.** Do not rewrite text to lower an AI-detector score or to disguise AI drafting.
- **User decisions (Phase 2):** no lip-sync cue in Phase 3; the live webcam test stays hidden (risky: lighting, webcam quality);
  the backup-laptop setup is postponed until a teammate's laptop is available.

## 3. User environment (facts, verified from their outputs)

- Windows, PowerShell, project at `C:\Users\ruthv\deepfake-engine`, venv `.venv`. Python 3.14.3 (managed by `uv`). **16 GB RAM**; 81 GB free on C: before
  the full FaceForensics++ download (8 Nov).
- GPU RTX 3050 4 GB; PyTorch 2.14.1+cu126, torchvision 0.29.1; OpenCV 5.0.0; MediaPipe 1.1.0 (Tasks API; needs `models\face_landmarker.task`, env
  `FACE_LANDMARKER_MODEL` overrides); scikit-learn 1.9.1; FastAPI 0.162.0; uvicorn 0.54.0.
- OpenCV 5.0.0 does not ship `haarcascade_frontalface_default.xml`; it is in `models\` and found via `engine.preprocess.fallback.cascade_candidates`.
- ffmpeg (winget) on PATH: used by the compression study, the browser previews of sample clips and the (hidden) webcam conversion.
- `download-FaceForensics.py` in the project root; **only `--server EU2` works**; raw (c0) downloads were far too slow.
- Typical timings (Phase 1 scale): finetune of the c23 model on 979 videos about 31 min; `validate_engine.py` about 6 min (230 videos);
  `evaluate_external.py` about 18 min for DeepFakeDetection (200) and 13 min for Celeb-DF (518); `extract_frame_features.py` about 14 min per 500 videos.
  Phase 2: caching Celeb-DF crops 4 min, DeepFakeDetection crops 18 min; `prepare_real_faces.py` about 6 min; the full-data `retrain_all.py --full` ran
  overnight (writing the 5.7 GB c23 training-crop file is part of step 3). Demo: most clips 1-3 s, DeepFakeDetection clips 8-10 s, first clip about 10 s.
- Chrome on Windows plays H.264; the sandbox's open-source Chromium does not (it plays VP9 WebM).
- Explorer's "Extract All" once created stray `update-*` folders that broke `pytest`; `pytest.ini` sets `testpaths = tests`. Use `Expand-Archive -Force <zip> .`.
- The user's test count has always been one lower than the assistant's (e.g. 117 vs 118); harmless, cause not identified. A larger gap means a zip was not extracted.

## 4. Data on the user's machine

| Path | Content |
|---|---|
| `data\FaceForensics\...\{c23,c40}\videos` | **(Phase 2)** all videos of the 5 types (original, Deepfakes, Face2Face, FaceSwap, NeuralTextures) at c23 and c40 (about 1,000 per type) |
| `data\FaceForensics\splits\{train,val,test}.json` | official splits (ID pairs; 720 / 140 / 140); needed by `scan_videos` |
| `data\DFD\...` | DeepFakeDetection c23: 100 real actor + 100 fake videos |
| `data\Celeb-DF-v2\...` | Celeb-DF v2; official test list 518 videos (178 real, 340 fake); list label column is 1 = real (labels in code come from folder names) |
| `data\ubfc_small`, `data\ubfc_clean\subject{3,4,5}` | UBFC (5 subjects cached; 3 uncompressed for the compression study) |
| `data\clip.mp4`, `data\download.mp4` | the user's webcam clip (real); a tiny 124x152 px clip from the internet believed to be fake (not verified) |
| `data\DF-Platter\` | **(planned)** a balanced sample of DF-Platter c23 (see section 11) |

Phase 1 counts (300 per type): c23 train 979, val 250, test 230 (46 real / 184 fake). **Phase 2 counts (full data):** test split with a usable face track
135 real / 540 fake at c23 (675) and 134 / 534 at c40 (668); the engine validation scores 700 test videos per level (4 abstain). Training-set size of the
full run: see `logs\finetune_c23.log` (about 720 real + 2,880 fake videos expected). FF++ `video_id` repeats across methods: use `uid = method/video_id`.

Cache (slow to recompute: do not delete): `cache\ff\{traces,crops}`, `ff\frame_features_{c23,c40}.csv`, `ff\finetune_preds_*.csv` (now from the Phase 2
models), `ff\models\resnet18_{c23,c40}.pt` (Phase 2), `ff\foundation_probe_c23.csv`; **`cache\memmap\crops_<level>_train_..._<hash>.npy`** (Phase 2 training-crop files,
5.7 GB at c23; reused while the cached crops are unchanged); `cache\external\{dfd_v3,celebdf_v3}.csv` (Phase 1 models, fixed tracker) and **`{dfd_full,celebdf_full}.csv`**
(Phase 2 models); `cache\external_crops\{celebdf_img,dfd_img}` (image-mode tracker; `celebdf`, `dfd` are the OLD tracker); `cache\probe\` (frozen-backbone embeddings);
`cache\sbi\{real_train,real_val}.npz` (4,653 / 1,199 real crops with landmarks), `cache\sbi\models\resnet18_sbi.pt`, `cache\sbi\results_sbi.csv`;
`cache\compression_study\...`. Logs: `logs\<step>.log`.

Models (not in git): **`models\bundle`** = Phase 2 models (switched 9 Nov), `models\bundle_v2` (same), `models\bundle_v1` (Phase 1). Each has a `reference.json`
with the numbers shown in the demo's reference panel. `samples\` (gitignored): 10 demo clips, `manifest.json`, `previews\` (browser copies), `rehearsal.txt`.

## 5. Repo layout

Root: `README.md`, `CLAUDE.md`, **`DEMO.md`** (demo running order, Q&A, troubleshooting), `requirements.txt`, `requirements.lock.txt` (if the user saved `pip freeze`),
`pyproject.toml`, `pytest.ini`, `.gitignore` (ignores data, cache, logs, zips, bundle weights, samples).

`engine/`
- `base.py`; `preprocess/` (`windows.py`, `face.py`: `FaceROIExtractor(image_mode=...)`, `crops.py`: `extract_face_crops`, `fallback.py`).
- `branches/`: `rppg/`, `frequency/spectrum.py`, `quality.py`, `spatial.py`.
- `data/faceforensics.py` (`load_splits`, `scan_videos`), `features/rppg_windows.py`.
- `training/`: `finetune.py` (**the main model**; `fine_tune` now logs progress every 10% of an epoch with time estimates; `load_split_crops(..., memmap_dir=, log=)`
  writes a fingerprint-named on-disk crop file and returns a read-only memmap), `learning_curve.py`, `generalization.py` (+ `score_sets`), `augment.py`, `ext_crops.py`,
  **`foundation_probe.py`** (frozen ResNet-50 / ViT-B/16 / CLIP ViT-B/16 / DINOv2-S + logistic regression), **`sbi.py`** (self-blended images: `make_sbi`, `SBISource`,
  `ConcatSource`, `validation_set`), `routing.py`, `fusion.py`, `feature_analysis.py`, and the Phase 1 helpers.
- `bundle.py`, `bundle_builder.py`, `engine.py` (`Engine.analyze(path, with_pulse, explain)`; `_model(level)` shared by scoring and heatmaps), **`explain.py`** (Grad-CAM),
  **`demo_support.py`** (reference numbers, sample listing, safe sample paths, browser previews, webcam conversion), **`dfplatter.py`** (scanner, attributes, breakdown, citation),
  `validation.py`, `external.py`, `operating.py`, `bands.py`, `recalibrate.py`, `compression_study.py`, `tracker_diagnosis.py`.

`api/app.py` + `api/static/index.html`: FastAPI demo. Routes: `/` page, `/health`, `/analyze` (upload; `pulse`, `explain`, `webcam`), `/analyze_sample` (`name`, `pulse`, `explain`),
`/api/samples`, `/sample/{name}` (serves the browser preview if present), `/api/reference`. `DEMO_WARMUP=1` loads models at start-up. The page loads nothing from the
internet. The webcam card is hidden unless the page is opened as `/?webcam`.

`scripts/` (project root, venv active): Phase 1 tools (see the cheat-sheet) plus **(Phase 2)** `foundation_probe.py`, `prepare_real_faces.py`, `train_sbi.py`
(`--with-ff`), `check_demo.py` (`--smoke`), `run_demo.ps1` (`-Smoke`, `-Port`), `make_sample_set.py` (`--celebdf --dfd --verify`), `dfplatter_extract.py`
(`--plan-only`, `--password`), `evaluate_external.py --dfplatter`, `retrain_all.py --full` (11 steps; `--from-step N`; the resume hint keeps `--full`; child output streams live).

`tests/`: one file per module (Phase 2 added `test_foundation_probe`, `test_sbi`, `test_demo_support`, `test_explain`, `test_dfplatter`, more in `test_api`,
`test_finetune_helpers`, `test_retrain_all`). Assistant's sandbox (no torch): 153 passed, 2 skipped. On the user's machine nothing is skipped
(torch, ffmpeg and the cascade file are present); last full run before the latest additions: 139 passed.

## 6. How the engine works (current behavior)

`Engine(bundle_dir).analyze(path)`: sample 12 frames, find the face (MediaPipe landmarker in **image mode**, because the frames are about a second apart, plus the Haar
fallback for small faces), cut crops, measure video quality (sharpness, blockiness, crop width, bitrate, height, fps), detect the nearer of two levels (c23-like or c40-like;
logistic classifier), run the CNN of that level, average crop probabilities, calibrate (Platt, balanced prior, regularised C=1, clipped to [0.001, 0.999]), compare with a per-level
Youden threshold, and assign a **band**: low below 0.20, high from 0.80, middle in between (fixed edges on the calibrated score). The reading sentence quotes the share of
FaceForensics++ test videos in that band. Output JSON: `status`, `verdict`, `score`, `band {name, reading}`, `threshold` + `threshold_source`, `reliability {level, reasons}`,
`quality`, `cues {cnn, frequency, pulse}`, `per_frame_calibrated`, `familiarity` z-scores, `second_opinion`, `frames {sampled, face_found, via_fallback}`, `warnings`, `disclaimer`.

Decisions that follow from the experiments:
- The verdict comes from the CNN only; the frequency cue and the pulse are evidence only.
- Abstain when fewer than 4 of 12 frames have a face.
- Reliability: "typical" / "reduced" (c40-like, few frames, face narrower than the 10th percentile of training faces, or the directional level-disagreement rule: fires only when the
  classifier says LIGHTER compression than the measurements suggest; about 3% of c23 and 0% of c40 held-out videos) / "unfamiliar" (per-level z-score check, limits 4.0 for both levels;
  1.7% of c23 and 0.4% of c40 FF++ test videos flagged; 74% of Celeb-DF videos flagged) / "none". It checks technical quality only.
- When the two level readings put a video in different bands, the headline band becomes "Middle score" (`band.name = "uncertain"`) and `second_opinion` shows the other reading.
- Optional `models/bundle/overrides.json` (from `recalibrate_threshold.py apply`) replaces a threshold and is reported.
- Calibration assumes equal real/fake priors: the score is a ranking aid, not a probability. Disclaimer on every result: trained on FaceForensics++ only; not proof.
- Known limit: bands and the reading sentence are FF++ rates. With the Phase 2 models 22% of real Celeb-DF videos reach the high band (1% on FF++ test). The demo's
  reference panel shows the cross-dataset numbers next to every result (from `reference.json` in the bundle).
- **(Phase 2) Heatmaps:** with `explain=True` the engine returns Grad-CAM maps (last residual block) for the three highest-scoring crops, from the same model that
  gave the score. They are skipped for low-band results (a map is scaled to its own peak, so it always lights up somewhere and could be misread), and their colour
  strength follows each crop's calibrated score. They show where the model's evidence came from, not where a face was edited; in practice the model looks at the
  mouth and nose in real and fake videos alike.

## 7. Measured results (all real; intervals are 95% person-group bootstrap unless stated)

**Pulse (rPPG), clean video.** UBFC (5 subjects, 25 windows of 20 s): POS and CHROM mean absolute error 2.68 bpm, correlation 0.92 (green 15.2 bpm); median SNR POS 4.36 dB,
CHROM 4.28 dB. **Controlled compression study** (3 UBFC subjects, first 60 s re-encoded with libx264, 27 windows of 10 s, POS): uncompressed 3.48 dB (59% of windows above 3 dB, heart-rate error
6.5 bpm); lossless CRF 0 3.52 dB; CRF 4 2.56; 8 1.35; 12 -0.79; 15 -1.12; 18 -2.05 (HR error 13.2); 23 -3.05 (HR error 17.0). The SNR measure has a noise floor near -3 dB. Heart-rate error stays
6-7 bpm through CRF 15 (random peaks would give about 45 bpm). 4:4:4 colour: CRF 0 3.33, 18 -2.03, 23 -2.78, 28 -3.21 dB (HR error 40-46): chroma subsampling is not the cause; lossy
quantization is. This agrees with published work (McDuff 2017, Rapczynski 2019, Sporrer 2024). In compressed deepfake data the pulse is absent: FF++ c23 real videos median POS SNR -2.43 dB
(225 windows; 9.8% above 0, none above 3 dB); DeepFakeDetection real actors -3.11 dB (30 videos, 11 without a face track). Pulse-only classifier on FF++ c23 (100 per type): all 14 features test 0.657
(CV 0.602, val 0.620); without `wideband_ratio` (share of 0.7-14 Hz green energy above 3 Hz) 0.525; that feature alone 0.640 (feature AUC 0.611, CI 0.578-0.643); strongest in-band feature 0.55.

**Frequency cue and frozen CNN (100 videos per type).** Frequency (logistic): CV 0.637, val 0.664, test 0.701. Frozen ResNet-18: CV 0.57, val 0.65, test 0.57. Fine-tuned at that scale: val 0.911, test 0.907.

**Fine-tuned ResNet-18, 300 videos per type.** c23: val 0.978, test 0.982 (per method: Deepfakes 0.988, Face2Face 0.977, FaceSwap 0.991, NeuralTextures 0.972). c40: val 0.874, test 0.810
(0.901, 0.798, 0.816, 0.723). Same 478 val+test videos: c23 model 0.980 (0.970-0.989) at c23 and 0.780 (0.752-0.819) at c40; c40 model 0.840 (0.808-0.876) at c40 and 0.795 (0.769-0.829) at c23.
**Learning curve (c23, nested subsets, one run each):** 255 / 497 / 979 training videos: val 0.917 / 0.945 / 0.974, test 0.914 (0.880-0.950) / 0.944 / 0.966 (0.945-0.985); fakes caught at 5% false
alarms 56% / 67% / 81%. Generalisation runs (raw c23 score, external crops from the OLD tracker): FF++ test 0.914 / 0.966 / 0.970, Celeb-DF 0.644 / 0.655 / 0.667, DeepFakeDetection 0.777 / 0.800 / 0.857.
**Three seeds, full data:** plain training: FF++ test 0.964 (0.960-0.969), DeepFakeDetection 0.838 (0.825-0.847), Celeb-DF 0.683 (0.646-0.710). Degraded crops (downscale, blur, noise, JPEG; recipe in
`engine/training/augment.py`): 0.910 (0.872-0.932), 0.773 (0.741-0.817), 0.633 (0.626-0.640): worse in every seed (training loss stayed high, about 0.107 against 0.028: possibly underfitted).

**Routing and fusion (headline hypothesis NOT supported; measured with the 100-video-per-type models, 185 val+test videos per level, not repeated at the larger scale).** CNN alone (one model both levels)
c23 0.838 / c40 0.783; plus frequency cue shared weights 0.838 / 0.765, level-specific 0.831 / 0.764; per-level models (routed) 0.908 / 0.749; pooled 0.812 (mixed) vs 0.808 (routed); one pooled 0.834
with no per-level gain (likely recalibration, untested).

**Packaged engine.** Bundle: c23 val 0.978 / test 0.982, test TPR 0.83 at FPR 0.02; c40 val 0.874 / test 0.810, TPR 0.62 at FPR 0.20. `validate_engine.py` with the FIXED tracker: c23 engine AUC 0.980 vs
offline 0.982 (same 230 videos; level detected correctly 97%; flagged unfamiliar 1.7%; catches 85% of fakes, flags 2% of real; rank correlation 0.959); c40 engine 0.806 vs offline 0.810 (same 228
videos; level 100%; flagged 0.4%; catches 62%, flags 20%; rank correlation 0.991). Old tracker: 0.978 and 0.811.

**Operating points (fakes caught at 5 / 10 / 20 / 30% false alarms, calibrated score).** FF++ c23 test 93 / 95 / 97 / 98% (val+test 88 / 95 / 97 / 98); FF++ c40 test 23 / 32 / 62 / 80 (val+test 30 / 56 / 70 / 83);
DeepFakeDetection 48 / 58 / 78 / 84 (CIs 31-61, 43-75, 69-87, 77-92); Celeb-DF 22 / 33 / 46 / 58 (CIs 6-31, 23-42, 37-58, 49-68).

**External datasets, fixed tracker (`cache\external\*_v3.csv`; models never saw them).**
- DeepFakeDetection (c23): 200 videos, abstained 11 real / 9 fake, 89 real + 91 fake scored, all c23-like; **AUC 0.860 (0.817-0.901)**; default thresholds catch 55% and flag 8%; faces found directly 0.942 (0.899-0.975; 48 real / 43 fake),
  fallback-found 0.765 (0.667-0.850; 41 / 48): small faces in wide shots are the weak spot (confounded with scene and resolution). 90 of 180 videos relied mostly on the fallback (150 with the old tracker).
- Celeb-DF v2 official list: 518 videos, no abstentions, 448 c23-like and 70 c40-like; **AUC 0.700 (0.650-0.758)**; default thresholds catch 64% and flag 35% of real; flagged unfamiliar 74%. Slices: Celeb-real 0.687, YouTube-real 0.720
  (CIs overlap); c23-like 0.696 (165 / 283), c40-like 0.623 (13 / 57, too small); main tracker 0.691 (168 / 336), fallback only 14 videos; familiarity flag: not flagged 0.746 (63 / 74), flagged 0.677 (115 / 266), CIs overlap.
  Median calibrated score: Celeb-real 0.577, YouTube-real 0.596, fakes 0.786. Bands (c23-like): real 18% high / 65% middle / 18% low, fake 42 / 53 / 5. DeepFakeDetection bands: real 6 / 25 / 70, fake 48 / 35 / 16. FF++ test: real 0 / 28 / 72, fake 80 / 18 / 2.
- Old tracker (for the record): DeepFakeDetection 0.858 (0.808-0.904), Celeb-DF 0.710 (0.662-0.768); the tracker fix changed AUC by 0.002 and 0.01, i.e. nothing beyond noise. None of the checked confounds explains the Celeb-DF gap: it is dataset shift.

**Tracker diagnosis (`scripts/diagnose_tracker.py`, 50 videos each).** Celeb-DF: video-mode tracker found 88.8% of sampled frames, image mode 96.5%; all 12 frames in 24% vs 88% of videos (video mode usually missed the first
frame of each video). DeepFakeDetection: 31.8% vs 28.8% (small faces; neither mode helps).

**(Phase 2) External crops with the fixed tracker** (`cache_external_crops.py`): Celeb-DF 518 of 518 usable (11.9-12.0 crops per video); DeepFakeDetection 180 of 200 usable (14 no face).

**(Phase 2) Frozen foundation features + logistic regression** (fitted on FF++ c23 training crops, C chosen on validation; video AUC val / test / Celeb-DF / DeepFakeDetection):
ImageNet ResNet-50 0.666 / 0.684 / 0.601 / 0.626; ImageNet ViT-B/16 0.713 / 0.697 / 0.668 / 0.691; DINOv2 ViT-S/14 0.764 / 0.773 / 0.678 / 0.663; CLIP not run (`open_clip` not installed; install it only
in a separate venv). Conclusion: no better than the fine-tuned model on Celeb-DF, much worse in-domain and on DeepFakeDetection.

**(Phase 2) Self-blended images** (our simplified version of Shiohara and Yamasaki, CVPR 2022: 224 px crops, ResNet-18, 4,653 real crops from 202 FF++ training videos, 8 epochs, epoch chosen
on real-vs-blended validation crops, which reached AUC 0.990): FF++ val 0.731 (0.694-0.781), test 0.744 (0.699-0.790), Celeb-DF 0.685 (0.631-0.731), DeepFakeDetection 0.716 (0.653-0.793);
fakes caught at 5 / 10 / 20% false alarms: FF++ test 32 / 43 / 59%, Celeb-DF 11 / 26 / 40%, DeepFakeDetection 40 / 47 / 59%. Equal to the supervised model on Celeb-DF, worse elsewhere.
The `--with-ff` variant was not run.

**(Phase 2) Full FaceForensics++ training** (`retrain_all.py --full`, 6 epochs per level). c23 model: val 0.988 (best epoch 5), test 0.988 (135 real / 540 fake; Deepfakes 0.995, Face2Face 0.992,
FaceSwap 0.989, NeuralTextures 0.975); val+test at c23 0.988 (0.983-0.992), at c40 0.802 (0.778-0.826). c40 model: val 0.930 (best epoch 4), test 0.900 (134 / 534; 0.954, 0.914, 0.925, 0.809);
val+test at c40 0.915 (0.902-0.931), at c23 0.915 (0.901-0.930).
**Engine, same full test split (700 videos per level, 4 abstain), old vs new bundle:** c23 0.967 (catches 80%, flags 3%) vs **0.985** (catches 90%, flags 2%; rank correlation with offline 0.986);
c40 0.828 (68%, 22%) vs **0.897** (74%, 13%). Note: on the full split the Phase 1 models score 0.967, not the 0.980 measured on the 230-video subset.
**External, Phase 2 models:** DeepFakeDetection 0.867 (0.815-0.909) (Phase 1 models 0.860); catches 60%, flags 10% at the engine's thresholds; faces found directly 0.953 (48 / 42), fallback 0.757 (41 / 49).
Celeb-DF 0.658 (0.616-0.702) (Phase 1 models 0.700; inside the seed spread 0.646-0.710, so "no gain", not a proven loss); catches 60%, flags 34%; the rebuilt level classifier now sends only 11
Celeb-DF videos to the c40 model (70 before).
**Operating points, Phase 2 models** (5 / 10 / 20 / 30% false alarms): FF++ c23 test 96 / 97 / 99 / 99%; c40 test 62 / 69 / 84 / 91%; DeepFakeDetection 60 / 60 / 73 / 85%; Celeb-DF 17 / 23 / 39 / 56%.
**Bands, Phase 2 models (c23; high / middle / low):** FF++ test real 1 / 10 / 89%, fake 86 / 11 / 3%; DeepFakeDetection real 4 / 19 / 76, fake 57 / 25 / 18; Celeb-DF (c23-like, 178 / 329) real 22 / 53 / 24, fake 40 / 48 / 11.
Headline: tripling the data improved in-domain detection clearly and did not help cross-dataset, confirming the Phase 1 learning-curve finding.

**(Phase 2) Demo rehearsal outcomes with the Phase 2 models** (`samples\rehearsal.txt`): 01 Celeb-DF real low; 02 Celeb-DF fake high (unfamiliar); 03 Celeb-DF fake middle (reduced);
04 Celeb-DF real **high (a false alarm, shown on purpose)**; 05 DeepFakeDetection fake high; 06 DeepFakeDetection real abstains (no face); 07 FF++ real low; 08 FF++ fake high;
09 own webcam clip low; 10 tiny internet clip middle (readings disagree; reduced reliability).


## 8. Status against the original plan

Done: data pipeline with grouped splits and leak controls; pulse validated on clean video and characterised under compression; frequency, spatial (fine-tuned) and quality cues; calibrated, banded,
abstaining engine; web demo for a live offline presentation; external evaluator with breakdowns (DeepFakeDetection, Celeb-DF, DF-Platter tooling); learning curve, seeds, augmentation test; compression
study; tracker diagnosis and fix; **(Phase 2)** full FaceForensics++ training; frozen-feature and self-blended-image generalisation tests; Grad-CAM heatmaps; cross-dataset numbers in the demo; tests; README;
IEEE-format paper draft (Phase 1 content).
Tried, negative: quality-aware fusion and routing; degraded-crop training; pulse as a detector on compressed video; frozen foundation features; self-blended images (simplified); more data for cross-dataset.
Partly: quality estimator (no motion or lighting); cross-dataset (DeepFakeDetection, Celeb-DF; DF-Platter tooling ready, data pending; DFDC and FakeAVCeleb not done).
Not done: behavior cues (blink, gaze, pose jitter), learned pulse-map CNN, EER and calibration error, skin-tone analysis (DF-Platter has Fitzpatrick annotations), EfficientNet or other
published-baseline comparison, multi-face videos. **Lip-sync: dropped by the user's decision.**

## 9. Gotchas and lessons (so they are not rediscovered)

- `video_id` is NOT unique: use `uid`; read CSVs with `dtype={"video_id": str}`. In pandas `df.gt` is a method.
- **MediaPipe video-mode flaw (fixed).** The crop extractor samples 12 frames about a second apart; video mode assumes consecutive frames, carried tracking state across videos and was disturbed by the fallback's zoomed re-run
  (the fallback then supplied most faces on Celeb-DF). `FaceROIExtractor(image_mode=True)` detects every frame independently and is now used for crops (engine, `extract_face_crops`, `cache_external_crops`, `extract_frame_features`
  all default to image mode). Pulse extraction still uses video mode on consecutive frames. The FF++ training crops came from the old video-mode tracker; the engine validation with the new tracker showed no regression.
- **The external crops in `cache\external_crops\{celebdf,dfd}` and the generalisation results that used them (learning-curve externals, three seeds, degraded crops) come from the OLD tracker.** Re-cache under new names
  (`cache_external_crops.py --name celebdf_img ...`) and re-run if consistency matters.
- **Empty placeholder videos** (see section 2). `require_real_videos` guards `validate_engine`, `evaluate_external`, `cache_external_crops`; `extract_frame_features` skips videos whose crops are cached.
- `operating_points.py` originally ranked external videos by the RAW model score; with videos routed to both level models raw scores are not comparable. It now uses the calibrated score (Celeb-DF AUC 0.669 became 0.710 then).
- The first band design (edges from validation error rates) collapsed to two bands once the model improved; bands are now fixed calibrated-score edges 0.20 and 0.80.
- `evaluate_external` and `analyze_external` count ties in the "mostly fallback" split slightly differently (a one-video difference); quote the analyze table.
- GPU training is not deterministic; report seeds. Platt scaling must be regularised. Coherence must be measured around the pulse peak.
- Earlier assistant statements that turned out wrong: "the threshold does not transfer" (it mostly trades misses for false alarms), fallback script "stops early" (it only warns), "typical quality" wording (overclaimed), the
  paper-number mix of 230-video and 228-video engine AUCs (now like for like), "437" fallback videos (438), and telling the user a change was not built when it had been built in the assistant's sandbox but not yet delivered. Verify before asserting.
- The sandbox the assistant used had no torch and no MediaPipe model: torch and MediaPipe code paths were run only by the user.
- `scan_videos` requires `splits\` inside the data root and matches the compression token anywhere in the path. ffprobe may print `yuvj420p`; the test accepts it.
- Raw-score external AUCs (generalisation runner) and the engine's calibrated, routed AUCs differ slightly by design.
- **(Phase 2) Windows cannot reopen a memory-mapped file for writing** (OSError 22). The on-disk crop file is therefore named after a fingerprint of the cached crops and written via a `.partial`
  file and a rename; a test forbids writing to existing files. The Linux sandbox did not reproduce the original failure.
- **(Phase 2) Child processes started through a pipe buffer their output**: `retrain_all.py` looked frozen for an hour in step 3 while it was training. Steps now run with `python -u` and
  `PYTHONUNBUFFERED=1`; `finetune_spatial.py` line-buffers; a test checks that a step's first line arrives before it ends.
- **(Phase 2) The resume hint once dropped `--full`**: following it would have run the old pipeline, which overwrites `models\bundle`. It now repeats the original options. Never resume a full run without `--full`.
- **(Phase 2) Some Celeb-DF files use a codec browsers cannot play** (black preview at 0:00). `make_sample_set.py` makes VP9 WebM (fallback H.264) preview copies; the analysis always reads the originals.
- **(Phase 2) Heatmaps scaled to their own peak mislead on real videos** (red blobs on crops scoring 0.01). Fixed: no maps for low-band results; colour strength follows the crop score.
- **(Phase 2) Sample notes must follow the engine's real outcome**, not what a clip was picked for (sample 4 was described as a false alarm while it showed "Middle score"). `--verify` rewrites the notes.
  Labels carry their source ("from the Celeb-DF dataset", "recorded by us", "believed fake, not verified").
- **(Phase 2) Changing the models changes the demo**: after a bundle switch, rebuild the samples from the new external CSVs (`make_sample_set.py --celebdf ..._full.csv --dfd ..._full.csv --verify`),
  update `reference.json` and `DEMO.md`.
- **(Phase 2) Installing packages into the demo venv is a risk** (for example `open_clip_torch` could change torch/torchvision). Use a separate venv for experiments; keep a `pip freeze` backup.


## 10. Paper, integrity and deck

**Paper.** Title: "Pulse, Frequency and Spatial Cues for Face-Video Deepfake Detection Under Compression and Dataset Shift: A Controlled Evaluation". Authors in order: Prof. Raksha R (raksha@jssstuniv.in),
Raksha B R, Rachamadugu Sai Ruthvik, Simran Srinath, Jai Shashidhar Prasad. Two-column IEEE conference style, 6 pages, 4 figures, 10 tables (IX: data scaling on external sets; X: three seeds and
degraded crops), 24 references. **The authors' own Word file is now the master** (latest uploaded: `Deepfake_Detection_IEEE_Paper_12ca0c.docx`, 9 Nov); the old docx-js build script is obsolete.
The authors replaced all yellow notes with their own sentences; the assistant verified every number against the results (all match) and the file structure (valid, no tracked changes).
Open items: (1) the tracker clause in the Celeb-DF paragraph reverses cause and effect ("video-mode tracking ... which probably disturbed the fallback's zoomed re-run": it was the re-run that
disturbed the tracker) unless fixed since; (2) code URL placeholder; (3) reference [20] Platt year (1999 vs 2000); (4) the paper reports Phase 1 results only. References verified by search: [3], [4], [5],
[6] (FakeCatcher is IEEE TPAMI 2020), [8]-[13], [15], [21]; the others are standard and believed correct.

**Turnitin:** earlier draft similarity 3%, AI writing 20%; a later version showed "*%" (below Turnitin's 20% display threshold; exact value hidden). **Integrity:** the authors said disclosure of AI
use is not allowed; the assistant declined to rewrite text to lower an AI-detector score or to disguise AI drafting. It adds tables, figures, numbers and fact notes, verifies the authors' text,
and leaves new prose to the authors. Keep to this.

**Seminar deck.** `Multi_Cue_Deepfake_Detection_updated.pptx` is OUT OF DATE (no results slide; tech stack partly wrong). Refresh from sections 7-8 if a presentation is needed.

## 11. PENDING WORK (priority order)

P0 (before the demo)
1. **Paper, Phase 2 additions**: tables for full-data training (old vs new on the same split), the generalisation attempts (frozen features, self-blended images) and the Phase 2 operating
   points; fact notes for the authors to write the prose; fix the open items in section 10. Work on the authors' latest docx.
2. **Demo:** two full rehearsals with `DEMO.md` (team roles, a teammate as the panel), one airplane-mode run, a backup screen recording, feature freeze three days before the date,
   `python scripts/check_demo.py --smoke` on the morning.
3. **Backup laptop** (when a teammate's laptop is available): one-command setup script (venv, pinned packages, copy `models\`, `samples\`, check).
4. **DF-Platter (IIT Jodhpur, Indian subjects):** licence agreement signed by the registrar, emailed to databases@iab-rubric.org, subject "License agreement for DF Platter"; password pending.
   Then download only `c23.zip` (verify MD5 55e1b1147fb3c014164f83c6194ab1b6), `python scripts/dfplatter_extract.py --zip <path>\c23.zip --plan-only`, extract with `--password`,
   `python scripts/evaluate_external.py --name dfplatter --dfplatter data\DF-Platter\<top folder>`. Skin-tone breakdown needs the annotation file (format unknown). Licence: non-commercial
   research, same-institution colleagues only, no redistribution, cite the paper.

P1 (Phase 3, after the demo)
5. Multi-face videos (one score per face): unlocks DF-Platter Sets B and C (celebrity-target multi-face fakes) and real-world group videos.
6. EER and calibration error with a reliability diagram; an EfficientNet-B0 or Xception baseline under the same splits; DF-Platter as training data; DFDC.
7. Optional: the live webcam test (hidden; needs rehearsal on many faces and lighting conditions); `train_sbi.py --with-ff`; the CLIP probe in a separate venv.

P2
8. Behavior cues, temporal models, learned pulse map; packaging (Dockerfile, CI, ONNX export). **Not lip-sync** (user decision).

## 12. FIRST ACTIONS

1. Read this file, inspect the repo (`git status`, `git log -5`) and compare with section 5; report differences.
2. Check that the FF++ videos are real files (`(Get-ChildItem data\FaceForensics -Recurse -Filter *.mp4 | Where-Object { $_.Length -lt 1024 }).Count` should be 0), then run `python -m pytest -q`.
3. `python scripts/check_demo.py --smoke` (should say READY) and start the demo with `.\scripts\run_demo.ps1`.
4. Ask the user what is next. Before the demo: items 1-4 of section 11; nothing that destabilises the demo near the date.

## 13. Command cheat-sheet (PowerShell, project root, venv active)

```
.\.venv\Scripts\Activate.ps1
python -m pytest -q
.\scripts\run_demo.ps1 [-Smoke] [-Port 8001]                        # readiness check, model warm-up, opens the browser; offline
python scripts/check_demo.py [--smoke]
python scripts/make_sample_set.py --celebdf cache/external/celebdf_full.csv --dfd cache/external/dfd_full.csv --verify
python scripts/retrain_all.py --full [--from-step N] [--dry-run]      # full-data retrain into models\bundle_v2; scores old and new on the same split
python scripts/operating_points.py --ext dfd=cache/external/dfd_full.csv --ext celebdf=cache/external/celebdf_full.csv
python scripts/band_report.py --ext dfd=cache/external/dfd_full.csv --ext celebdf=cache/external/celebdf_full.csv
python scripts/evaluate_external.py --name dfd_full --real data\DFD\original_sequences --fake data\DFD\manipulated_sequences
python scripts/evaluate_external.py --name celebdf_full --list data\Celeb-DF-v2\List_of_testing_videos.txt
python scripts/evaluate_external.py --name dfplatter --dfplatter data\DF-Platter\c23 --limit 200
python scripts/dfplatter_extract.py --zip <path>\c23.zip --plan-only
python scripts/foundation_probe.py --external celebdf_img dfd_img [--backbones resnet50 vit_b16 dinov2_s]
python scripts/prepare_real_faces.py ; python scripts/train_sbi.py --external celebdf_img dfd_img [--with-ff --name sbi_ff]
python scripts/cache_external_crops.py --name celebdf_img --list data\Celeb-DF-v2\List_of_testing_videos.txt
python download-FaceForensics.py data\FaceForensics -d original -c c23 -t videos --server EU2     # also Deepfakes, Face2Face, FaceSwap, NeuralTextures; c40
python scripts/compression_study.py --root data\ubfc_clean --max-subjects 3 --seconds 60 --crf 0 4 8 12 15 18 23
uvicorn api.app:app --port 8000
```
To switch models: `Remove-Item -Recurse models\bundle; Copy-Item -Recurse models\bundle_v1 models\bundle` (or `_v2`), then rebuild the samples.
Order dependencies: `extract_frame_features.py` (per compression) before `finetune_spatial.py`; both levels before `build_bundle.py`; `cache_external_crops.py` before the probe,
`train_sbi.py` and `generalization_experiment.py`; `prepare_real_faces.py` before `train_sbi.py`.
