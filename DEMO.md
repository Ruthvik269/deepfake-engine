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
5. **03 Celeb-DF fake, uncertain.** Middle score. "A fake it cannot decide about. It says so instead of guessing."
6. **04 real video, readings disagree.** The raw score is high, but its two readings of the video quality disagree, so the headline is Middle score. "It refuses to call a real video fake on shaky ground."
7. **10 tiny clip.** Small, low-quality: reduced reliability. **06 no face:** it gives no verdict.
8. **Scroll to the reference panel.** Read the table: 0.98 on the data it knows, 0.86 on DeepFakeDetection, 0.70 on Celeb-DF. Then the chart: the heartbeat signal is gone by compression level 23, which is why the pulse is shown but not used to decide.
9. **Close, 20 s.** "Strong on the data it learned from, partial elsewhere, and it tells you how far to trust it. We tried five ways to improve generalisation; none closed the gap on Celeb-DF. Next: more varied training data."

Timing: most clips take about a second. DeepFakeDetection clips take 5 to 6 seconds (an extra search for small faces): say so while it runs.

## Likely questions, with answers that are measured
- **How accurate is it?** AUC 0.98 on FaceForensics++, 0.86 on DeepFakeDetection, 0.70 on Celeb-DF (the table on the page). AUC is the chance that a random fake scores above a random real video.
- **Why not use the heartbeat?** Video compression removes it. In our controlled test the signal falls to the noise floor by compression level 23, which is what the benchmark datasets use. The pulse is shown only as evidence.
- **Why so many Middle scores on Celeb-DF?** Real and fake videos overlap there: 65% of real and 53% of fake videos land in the middle band. The system does not pretend to separate them.
- **What did you try to improve it?** More training data (helped on two datasets, not Celeb-DF), blurred training copies (worse), combining cues and picking models by quality (no gain), frozen general-purpose features (0.60 to 0.68 on Celeb-DF), training on self-made blended fakes (about 0.69).
- **What does "unfamiliar" mean?** The technical quality (compression, resolution, face size) differs from the training videos. It does not judge content, pose or lighting.
- **Does the heatmap show where the fake is?** No. It shows which regions pushed the model's score up (Grad-CAM). In our tests the model looks mostly at the mouth and nose, in real and fake videos alike, because that is where face swapping changes the most. For low-score results the page shows no heatmap at all, since any map would still light up somewhere and could be misread.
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
