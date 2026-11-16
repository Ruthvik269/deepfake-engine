# Demo guide (about 5 minutes, live, works with no internet)

## Before the day
- Plug in the laptop. Windows power mode: best performance. Turn off sleep and the screen timeout. Close other programs (the GPU has only 4 GB).
- Run `python scripts/make_sample_set.py --verify` once, then keep `samples\rehearsal.txt` (print it): it says what the system will do on each clip.
- Start with `.\scripts\run_demo.ps1 -Smoke`, open http://127.0.0.1:8000 and click every sample once before the audience arrives (warms the models).
- Test it in airplane mode at least once. Make a screen recording of a full run-through as a backup.
- The sample clips come from datasets whose terms forbid sharing: show them only on this laptop, never upload them anywhere.

## Running order (sample numbers from the rehearsal list; check them against your rehearsal.txt)
1. **Intro, 20 s.** "It takes a short video of a face and says how likely it is to be manipulated. It also says how much to trust that answer."
2. **09 own clip.** A real clip: low score. "Try anything: drop a video here."
3. **07 then 08, FaceForensics++.** A real video scores low, a fake scores high. This is the kind of video it was trained on.
4. **02 Celeb-DF fake, caught.** High score, but it warns the video "looks unlike the training videos". "It knows when it is on unfamiliar ground."
   Scroll to **Where the model looked**: "These heatmaps show which regions drove the score. They show where the model found its evidence, not where the face was edited." Hover over one to show the plain crop.
5. **03 Celeb-DF fake, uncertain.** Middle score, and reduced reliability. "A fake it cannot decide about. It says so instead of guessing."
6. **04 real Celeb-DF video, a false alarm.** High score on a real video, though it marks the reliability as reduced. Say it plainly: "This one is real, and the system gets it wrong. On Celeb-DF, about one real video in eight lands in the high band. That is why the output is an indicator, not proof." An honest miss shown on purpose is stronger than a demo that only shows successes.
7. **10 tiny clip.** Small and low-quality: it says Middle score with reduced reliability instead of a confident answer either way. Its label says "believed fake (not verified)": we found it online and cannot prove it is fake, so say so if asked. **06 no face:** it gives no verdict.
8. **Scroll to the reference panel.** Read the table: 0.99 on the data it knows (97% of fakes caught at 5% false alarms), 0.92 under heavy compression, 0.94 on DeepFakeDetection, 0.74 on Celeb-DF. Then the chart: the heartbeat signal is gone by compression level 23, which is why the pulse is shown but not used to decide.
9. **Close, 20 s.** "Strong on the data it learned from, weaker on videos made differently, and it tells you how far to trust it. In Phase 2 we tripled the training data and compared networks: switching from ResNet-18 to the smaller EfficientNet-B0 was the one change that improved unseen datasets, DeepFakeDetection from 0.87 to 0.94 and Celeb-DF from 0.66 to 0.74, confirmed over three training runs of each. Celeb-DF is still the hardest case."

Timing: most clips take one to two seconds. DeepFakeDetection clips take about 5 seconds (an extra search for small faces): say so while it runs.

## Likely questions, with answers that are measured
- **How accurate is it?** AUC 0.99 on FaceForensics++ test videos, 0.92 under heavy compression, 0.94 on DeepFakeDetection, 0.74 on Celeb-DF (the table on the page). Equal-error rates: 3.7%, 17%, 13.5% and 33%. AUC is the chance that a random fake scores above a random real video.
- **Your paper says 0.98 and 0.70; why different numbers here?** The paper is Phase 1: ResNet-18, 300 videos per type, a 230-video test subset. The demo uses the Phase 2 detector: EfficientNet-B0 trained on all of FaceForensics++ and tested on the full test split. On that same full split (engine, 700 videos) Phase 1 scores 0.967, Phase 2 ResNet-18 0.985 and EfficientNet-B0 0.989; on Celeb-DF 0.70, 0.66 and 0.74.
- **Why EfficientNet-B0 and not ResNet-18?** We compared them with the same data and training, three runs each. In-domain they are equal (about 0.99). On unseen data EfficientNet was better in every run: DeepFakeDetection 0.91 against 0.86 on average, Celeb-DF 0.73 against 0.66, and even its worst run beat ResNet-18's best. It also has a third of the parameters (4.0 against 11.2 million). In the full engine it improved every test set.
- **Why not use the heartbeat?** Video compression removes it. In our controlled test the signal falls to the noise floor by compression level 23, which is what the benchmark datasets use. The pulse is shown only as evidence.
- **Why so many Middle scores on Celeb-DF?** Real and fake videos overlap there: about half of both real (56%) and fake (51%) videos land in the middle band, and 13% of real videos reach the high band. The system does not pretend to separate them.
- **What did you try to improve it?** A different network, EfficientNet-B0 (the one change that improved unseen data), three times the training data (in-domain 0.967 to 0.985, Celeb-DF no gain), blurred training copies (worse), combining cues and picking models by quality (no gain), frozen general-purpose features (0.60 to 0.68 on Celeb-DF), training on self-made blended fakes (about 0.69).
- **What does "unfamiliar" mean?** The technical quality (compression, resolution, face size) differs from the training videos. It does not judge content, pose or lighting.
- **Does the heatmap show where the fake is?** No. It shows which regions pushed the model's score up (Grad-CAM). It shows where the model found its evidence, not where the face was edited. For low-score results the page shows no heatmap at all, since any map would still light up somewhere and could be misread.
- **Is it proof?** No. It is an indicator, trained on FaceForensics++ only and untested on newer generators.
- **Does it need internet or the cloud?** No. Everything runs on this laptop.

## If something goes wrong
| Problem | Do this |
|---|---|
| Page does not open | Open http://127.0.0.1:8000 by hand; check the PowerShell window says "Uvicorn running". |
| Error pop-up on a sample | In another window run `python scripts/check_demo.py` and read what is MISSING. |
| Port already in use | `.\scripts\run_demo.ps1 -Port 8001`, then open http://127.0.0.1:8001 |
| Very slow | Close other programs; check the GPU with `nvidia-smi`. The demo also works on the CPU, only slower. |
| Laptop goes to sleep | Power settings: never sleep while plugged in. |
| Nothing works | Play the screen recording; show `samples\rehearsal.txt` and the reference panel numbers from the README. |

The page also has a live webcam test, hidden because lighting and webcam quality make it unpredictable on stage. Open http://127.0.0.1:8000/?webcam to show it (for testing only).
