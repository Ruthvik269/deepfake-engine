# PROJECT CONTEXT: Multi-Cue Deepfake Detection Engine

This is the FINAL hand-over of a project built over a long chat with Claude (chat app, no access to the user's machine; code was
delivered as `update-*.zip` files that the user extracted). From now on the work continues with direct access to the repo.
**The user's local repo is the source of truth.** This file was written from the conversation, not from the repo: if the repo
and this file disagree, trust the repo and tell the user. Written at the end of the build-and-evaluate phase (November 2026).

How to start: read this file fully, then do the "FIRST ACTIONS" in section 12.

---------------------------------------------------------------------------------------------------------------------

## 1. The project in one paragraph

A research prototype that takes a face video and returns a verdict, a score band, a reliability note and the evidence from several
cues. Original plan: six cues (pulse/rPPG, behavior, lip-sync, frequency, spatial, learned pulse map) fused by a quality-aware
attention layer with calibration. Reality: one cue works well (a fine-tuned ResNet-18 on face crops); the pulse works only on clean,
uncompressed video (a controlled re-encoding study shows it is gone by H.264 CRF 23); fusing cues and routing by video quality did
NOT improve detection; generalisation is partial on DeepFakeDetection (AUC 0.86) and weak on Celeb-DF (AUC 0.70). The packaged
engine, a web demo (confirmed working on the user's machine), external-dataset tools, a test suite, an IEEE-format paper draft and a
seminar deck exist.

Title used in the college deck: "Multi-Cue Deepfake Detection: A Quality-Aware Video Analysis Engine". B.E. Final Year Project,
Phase 1, 2026-27, Group 24, JSS Science and Technology University, Mysuru. **Phase 1 evaluation is already completed.**
Team: Raksha B R (01JST23UCS115); Rachamadugu Sai Ruthvik (01JST23UCS112, the person chatting); Simran Srinath (01JST23UCS143);
Jai Shashidhar Prasad (01JST23UCS053). Guide: Prof. Raksha R (listed as first author on the paper).

## 2. Working agreements (follow these)

- **Honesty over impressiveness.** Never claim a result that was not measured; say "not tested" when something is not tested. Several
  earlier assistant statements were wrong and had to be corrected (see section 9). Run code before saying it works.
- **Never use random splits.** Use the official FaceForensics++ splits (pair grouped). Never tune on the test split or on external
  datasets. Report 95% person-group bootstrap intervals. Training runs are not fully deterministic on the GPU (the same seed gave
  Celeb-DF AUC 0.667 and 0.710 in two runs): treat differences of a few points as noise unless seeds are repeated.
- **Do not ask the user to record their own videos.** Use available data. Prefer copy-paste commands for them; now you can run most things.
- Ask before large downloads (disk and time) and before anything touching dataset terms of use. Never redistribute data or commit
  `data/` or `cache/`.
- **Never replace dataset videos with empty files to save space.** That trick (a 0-byte placeholder keeps `scan_videos` working for
  training from cached crops) broke `validate_engine.py` and forced a re-download of c23 and c40. Scripts that decode videos now call
  `require_real_videos` and stop with a clear message if most files are tiny.
- Windows 11 + PowerShell. Use `\` paths in user-facing commands. Keep code cross-platform where easy.
- Every new module gets tests. Full suite about 2 minutes. Keep torch and mediapipe lazy-imported so most tests run without them.
- Keep outputs plain and short; explain results in plain English with numbers and what they do and do not show.
- The user asked that CLAUDE.md be updated only once, at the end. This is that update; do not re-edit it after every step.
- **Paper and integrity: see section 10.** Do not rewrite text to lower an AI-detector score or to disguise AI drafting.

## 3. User environment (facts, verified from their outputs)

- Windows, PowerShell, project at `C:\Users\ruthv\deepfake-engine`, venv `.venv`. Python 3.14.3 (managed by `uv`).
- GPU RTX 3050 4 GB; PyTorch CUDA 12.6 build, `device: cuda` used for training.
- OpenCV 5.0.0 does not ship `haarcascade_frontalface_default.xml`; the fallback face detector finds it via `engine.preprocess.fallback.cascade_candidates`
  (explicit path, `FACE_CASCADE`, `models\`, OpenCV data folder). On the user's machine it works.
- MediaPipe 0.10.33: Tasks API only; needs `models\face_landmarker.task` (env `FACE_LANDMARKER_MODEL` overrides).
- ffmpeg installed with `winget` (used only by the compression study). ffprobe may print `yuvj420p` for MJPG-sourced test clips.
- `download-FaceForensics.py` in the project root; only `--server EU2` works; raw (c0) downloads were far too slow.
- Typical timings: finetune of the c23 model on 979 videos about 31 min (25% of the data about 9 min); `validate_engine.py` about 6 min at c23 and 4 min at c40
  (230 videos); `evaluate_external.py` about 18 min for DeepFakeDetection (200 videos) and 13 min for Celeb-DF (518); `extract_frame_features.py`
  about 14 min per 500 videos; pulse `extract_features.py` about 49 min per 500 videos.
- The user once unzipped with Explorer's "Extract All", which created stray `update-*` folders in the repo root; they broke `pytest` collection
  until removed. `pytest.ini` now sets `testpaths = tests`.

## 4. Data on the user's machine

| Path | Content |
|---|---|
| `data\FaceForensics\...\{c23,c40}\videos` | first 300 videos of each of the 5 types (original, Deepfakes, Face2Face, FaceSwap, NeuralTextures) at c23 and c40 (restored after the placeholder mistake; verify they are non-empty) |
| `data\FaceForensics\splits\{train,val,test}.json` | official splits (ID pairs); needed by `scan_videos` |
| `data\DFD\...` | DeepFakeDetection c23: 100 real actor + 100 fake videos (FF++ download script) |
| `data\Celeb-DF-v2\{Celeb-real,Celeb-synthesis,YouTube-real,List_of_testing_videos.txt}` | Celeb-DF v2 (access granted). The official test list has 518 videos (178 real, 340 fake); the list's label column is 1 = real, 0 = fake (labels in code come from folder names) |
| `data\ubfc_small` | 5 UBFC subjects (videos deleted after caching) |
| `data\ubfc_clean\subject{3,4,5}` | 3 uncompressed UBFC subjects (`vid.avi`, `ground_truth.txt`) for the compression study |
| `data\clip.mp4`, `data\download.mp4` | the user's webcam clip; a small 124x152 px clip believed to be fake (the engine scored it low; an example of a small-face failure) |

Counts used for FF++ (videos with a usable face track): c23 train 979 (196 real / 783 fake), val 250, test 230 (46 real / 184 fake);
c40 test 228 (46 / 182); 478 val+test videos exist at both levels; 12 crops (224x224) per video. FF++ video_id repeats across methods:
a video is identified by `uid = method/video_id`.

Cache (under `cache\`, slow to recompute: do not delete): `ff\traces`, `ff\crops`, `ff\frame_features_{c23,c40}.csv`, `ff\finetune_preds_*.csv`,
`ff\models\resnet18_{c23,c40,c23+c40}.pt`, `ff\learning_curve_c23.csv`, `ff\generalization_c23_{data,augment}.csv`, `external\{dfd,dfd_v2,dfd_v3,celebdf,celebdf_v3}.csv`
(the `_v3` files are the fixed-tracker runs and are the ones to use), `external_crops\{celebdf,dfd}` (cached with the OLD tracker; see section 9),
`compression_study\{results,summary}_{yuv420p,yuv444p}.csv`. Bundle: `models\bundle\{bundle.joblib,metadata.json,cnn_c23.pt,cnn_c40.pt}`. Logs: `logs\`.

## 5. Repo layout

Root: `README.md` (updated), `CLAUDE.md`, `requirements.txt`, `pyproject.toml`, `pytest.ini`, `.gitignore`.

`engine/`
- `base.py`; `preprocess/` (`windows.py`, `face.py`: `FaceROIExtractor(image_mode=...)`, `crops.py`: `extract_face_crops`, `fallback.py`: Haar region + zoomed landmark re-run).
- `branches/`: `rppg/` (green/CHROM/POS, `estimate_hr`, `pulse_snr`, `wideband_ratio`), `frequency/spectrum.py`, `quality.py`, `spatial.py`.
- `data/faceforensics.py` (`load_splits`, `scan_videos`), `features/rppg_windows.py`.
- `training/`: `finetune.py` (**the main model**; `fine_tune(..., augment=None)`, `training_batch`, `load_split_crops`, `video_table`), `learning_curve.py`,
  `generalization.py` (`run_generalization`, `summarize`), `augment.py` (`degrade_batch`), `ext_crops.py` (`cache_crops`, `load_external_crops`), `routing.py`,
  `fusion.py`, `feature_analysis.py` (`group_bootstrap_auc`), `rppg_baseline.py`, `stratified.py`, `compression.py`, `spatial_eval.py`.
- `bundle.py`, `bundle_builder.py` (models, Platt calibration, thresholds, fixed bands 0.20/0.80), `engine.py` (`Engine.analyze`; `_image_extractor` for crops,
  `_face_extractor` video-mode for pulse), `validation.py`, `external.py` (`scan_dirs`, `scan_list`, `group_of`, `evaluate`, `breakdown`, `require_real_videos`),
  `operating.py` (`tpr_at_fpr`, `operating_table`, `load_external_set` uses the CALIBRATED score), `bands.py`, `recalibrate.py`, `compression_study.py`, `tracker_diagnosis.py`.

`api/app.py` + `api/static/index.html`: FastAPI demo (confirmed working on the user's machine).

`scripts/` (project root, venv active): pulse and cue tools (`estimate_hr`, `visualize_rois`, `eval_ubfc`, `extract_features`, `train_rppg_baseline`, `analyze_rppg_features`,
`ablate_rppg_features`, `compare_compression`, `pulse_quality_folder`, `extract_frame_features` (`--tracker image|video`), `train_cue_baseline`, `analyze_frame_features`,
`quality_stratified_auc`, `compare_cues_across_compression`, `extract_spatial_features`, `train_spatial_baseline`); training (`finetune_spatial`, `learning_curve`,
`generalization_experiment` (`--variants none degrade --fractions --seeds --tag`), `retrain_all` (9 logged steps, `--from-step`), `routing_analysis`, `fusion_analysis`); engine
(`build_bundle`, `analyze_video`, `validate_engine`, `check_level_agreement`, `recalibrate_threshold`, `band_report`, `operating_points`); external (`evaluate_external`
(`--list` for Celeb-DF), `analyze_external`, `cache_external_crops` (`--tracker`), `diagnose_tracker`); `compression_study` (needs ffmpeg).

`tests/`: one file per module, including `test_bands`, `test_external`, `test_validation`, `test_learning_curve`, `test_generalization`, `test_augment`, `test_ext_crops`,
`test_compression_study`, `test_tracker_diagnosis`, `test_retrain_all`. The user ran the full suite locally: 103 passed (before the last few additions); the assistant's
sandbox (no torch) shows 107 passed, 1 skipped.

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
- Known limit: bands and the reading sentence are FF++ rates. On Celeb-DF 18% of real videos reach the high band (0% on FF++). A planned improvement: store DeepFakeDetection and
  Celeb-DF band rates in the bundle as reference and show them next to the FF++ ones.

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

## 8. Status against the original plan

Done: data pipeline with grouped splits and leak controls; pulse validated on clean video and characterised under compression; frequency, spatial (fine-tuned) and quality cues; calibrated, banded, abstaining engine; web demo;
external evaluator with breakdowns (DeepFakeDetection, Celeb-DF); learning curve, seeds, augmentation test; compression study; tracker diagnosis and fix; tests; README; IEEE-format paper draft.
Tried, negative: quality-aware fusion and routing; degraded-crop training; pulse as a detector on compressed video.
Partly: quality estimator (level, sharpness, face size, bitrate; no motion or lighting); raw-video testing (3 videos only); cross-dataset (two sets; DFDC and FakeAVCeleb not done).
Not done: behavior cues (blink, gaze, pose jitter), lip-sync (needs audio data), learned pulse-map CNN, EER and calibration error, fakes that copy the source pulse, skin-tone analysis, EfficientNet or other published-baseline comparison, the full FF++ dataset (only 300 of about 1,000 videos per type).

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

## 10. Paper, integrity and deck

**Paper.** `Deepfake_Detection_IEEE_Paper.docx` and `.pdf` (6 pages, two-column IEEE conference style, 4 figures, 8 tables, 24 references). Title: "Pulse, Frequency and Spatial Cues for Face-Video Deepfake Detection Under
Compression and Dataset Shift: A Controlled Evaluation". Authors in order: Prof. Raksha R (raksha@jssstuniv.in), Raksha B R, Rachamadugu Sai Ruthvik, Simran Srinath, Jai Shashidhar Prasad (emails in the file). It was generated with a
docx-js script that is NOT in the repo: edit the `.docx` directly. Two yellow "[AUTHORS: ...]" notes remain (the fallback sentence in the Celeb-DF paragraph; limitation 1); there is a placeholder for the code URL. References were checked by search for
McDuff, Rapczynski, Yu, Sporrer, Comas, D'Amelio, FakeTransformer; volume and page details for Verkruysse, Wang (POS), Bobbia, and the standard dataset and ML papers were written from memory and must be checked. Honest assessment: suitable
for a workshop or student venue after more work (one training run for most settings, two external sets, no published-baseline comparison, the compression result is known from the literature); not ready for a strong venue.

**Turnitin results on the earlier draft:** similarity 3% (matches were the author block and standard phrases; eight flagged sentences were reworded); AI writing 20% (13 blocks flagged: first Introduction paragraph, Fig. 1 caption, second half of Methods A,
Methods B, the notes under several tables, Fig. 4 caption, the paragraph after Table V, the Celeb-DF split paragraph, Table VIII rows and fusion sentences, first Discussion paragraph). The authors state that disclosing AI use is not allowed and asked the assistant to bring the
AI score into 10-15% and to rewrite. **The assistant declined to rewrite or paraphrase text to lower an AI-detector score or to disguise AI drafting.** It provided bullet fact sheets for the flagged blocks so the authors can write them, offered to check the authors' own text for
wrong numbers and overclaims, and advised talking to Prof. Raksha about the department's rules (she saw the Turnitin reports). Number-only updates to the existing paper and figures are fine. Continue to help with facts, numbers, figures, code and verification, not with evading detection.

**Seminar deck.** `Multi_Cue_Deepfake_Detection_updated.pptx` (16 slides, built by editing the user's deck; literature slides written from the assistant's knowledge and not verified; slide 5 FakeCatcher figures 94.65% / 91.50% are unconfirmed, a retrieved passage gave
91.07% in the wild) is OUT OF DATE: it has no results slide, shows only the pulse cue and preprocessing as built, and lists several tech-stack items as planned that were used (PyTorch, FastAPI, ffmpeg) or not used (React, timm, DVC, Redis, Docker, ONNX). The user also uploaded
`Final_presentation_phase1.pptx` (their Phase 1 deck with the plan and Gantt). To refresh: results slide from section 7, honest conclusion (fusion not supported), status of cues A-F, tech stack as built.

## 11. PENDING WORK (priority order)

P0
1. Paper: the authors write the flagged blocks themselves (fact sheets exist), resolve the two yellow notes, verify uncertain references, add the code URL, rerun Turnitin, and settle the AI-use rules with Prof. Raksha.
2. Repo hygiene: remove stray `update-*` folders (check nothing exists only there), move the old `update-*.zip` files to an archive folder, `git init` and commit (the updated `.gitignore` excludes data, cache, logs, zips and the bundle weights), keep a backup.
3. Refresh the seminar deck (section 10).

P1 (science)
4. Re-cache external crops with the image-mode tracker and re-run `generalization_experiment.py` so every external number uses the fixed pipeline.
5. A published-style baseline (EfficientNet-B0 or Xception) under the same splits; more FF++ data (the full 1,000 per type; the learning curve had not flattened on FF++ and DeepFakeDetection rose with data, Celeb-DF did not clearly); DFDC; EER and calibration error.
6. Show cross-dataset band rates (DeepFakeDetection, Celeb-DF) in the bundle and demo next to the FF++ rates, since bands do not transfer.
7. Failure analysis of the CNN (Grad-CAM, per-method and per-actor error), skin-tone evaluation, small-face coverage.

P2
8. The unbuilt cues (behavior, lip-sync with an audio-video dataset, temporal models, learned pulse map); retry augmentation with milder degradations or more epochs.
9. Packaging: Dockerfile, CI (pytest + ruff), pinned requirements, user guide, ONNX export.

## 12. FIRST ACTIONS

1. Read this file, inspect the repo (`git status`, `tree`, `requirements.txt`) and compare with section 5; report differences.
2. Check that the FF++ videos are real files (`(Get-ChildItem data\FaceForensics -Recurse -Filter *.mp4 | Where-Object { $_.Length -lt 1024 }).Count` should be 0), then run `python -m pytest -q`.
3. Smoke test: `python scripts/analyze_video.py data\clip.mp4 --no-pulse`; start the demo (`uvicorn api.app:app --port 8000`).
4. Ask the user which pending item to take first. Recommendation: item 1 (paper, with the authors) and item 4 (consistency of the external numbers); keep claims limited to what is measured.

## 13. Command cheat-sheet (PowerShell, project root, venv active)

```
.\.venv\Scripts\Activate.ps1
python -m pytest -q
python scripts/extract_frame_features.py --compression c23         # crops + frequency + quality (also c40); --tracker image is the default
python scripts/learning_curve.py --fractions 0.25 0.5 1.0 --epochs 6
python scripts/retrain_all.py [--from-step N] [--skip-c40-extract] [--dry-run]    # c40 features, final models, bundle, validation, DeepFakeDetection run
python scripts/build_bundle.py
python scripts/analyze_video.py clip.mp4 [--no-pulse] [--json]
python scripts/validate_engine.py --compression c23                # and c40
python scripts/evaluate_external.py --name dfd_v3 --real data\DFD\original_sequences --fake data\DFD\manipulated_sequences
python scripts/evaluate_external.py --name celebdf_v3 --list data\Celeb-DF-v2\List_of_testing_videos.txt
python scripts/analyze_external.py --csv cache/external/celebdf_v3.csv
python scripts/operating_points.py --ext dfd=cache/external/dfd_v3.csv --ext celebdf=cache/external/celebdf_v3.csv
python scripts/band_report.py --ext dfd_v3=cache/external/dfd_v3.csv --ext celebdf_v3=cache/external/celebdf_v3.csv
python scripts/diagnose_tracker.py --list data\Celeb-DF-v2\List_of_testing_videos.txt --per-class 25
python scripts/cache_external_crops.py --name celebdf_img --list data\Celeb-DF-v2\List_of_testing_videos.txt
python scripts/generalization_experiment.py --external celebdf_img dfd_img --variants none degrade --fractions 1.0 --seeds 3 --tag augment2
python scripts/compression_study.py --root data\ubfc_clean --max-subjects 3 --seconds 60 --crf 0 4 8 12 15 18 23   # add --pix-fmt yuv444p for the control
uvicorn api.app:app --port 8000
```
Order dependencies: `extract_frame_features.py` (per compression) before `finetune_spatial.py`; c40 crops before any c40 step; `finetune_spatial.py` at c23 and c40 before `build_bundle.py`; `cache_external_crops.py` before
`generalization_experiment.py`; `require_real_videos` stops any video-decoding script when the files are empty placeholders.
