"""The packaged detection engine: video in, verdict + reliability + per-cue evidence out.

Design choices that follow from our experiments:
- The verdict comes from the fine-tuned CNN (the only cue that detects well), using the model matched to the
  detected compression level.
- The frequency cue and the pulse are reported as evidence but do NOT enter the verdict: fusing did not help, and the
  pulse is only usable on clean video.
- The engine abstains when no face is found, and flags low reliability on heavy compression or unfamiliar video."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from engine.branches.frequency import crops_features
from engine.branches.quality import video_quality
from engine.bundle import Bundle
from engine.preprocess.crops import extract_face_crops
from engine.preprocess.fallback import FallbackLandmarks, haar_detector

MIN_CROPS = 4
DISCLAIMER = ("Research prototype trained on FaceForensics++ only (Deepfakes, Face2Face, FaceSwap, NeuralTextures). "
              "It has not been tested on other generators or datasets. Treat the output as an indicator, not proof.")


def band_reading(name: str, ref: dict, level: str) -> str:
    """One sentence saying what this band meant for FaceForensics++ test videos at this quality level."""
    r, f = ref["rates_test"]["real"], ref["rates_test"]["fake"]
    pct = lambda x: f"{round(100 * x)}%"
    head = {"high": "High score", "uncertain": "Middle score", "low": "Low score"}[name]
    tail = {"high": "A high score is evidence of manipulation, but not proof.",
            "uncertain": "The engine cannot separate real from fake videos in this range.",
            "low": "A low score is weak evidence of authenticity, not proof."}[name]
    return (f"{head}. Among FaceForensics++ test videos of {level}-like quality ({r['n']} real, {f['n']} fake), "
            f"{pct(r[name])} of real and {pct(f[name])} of fake videos scored in this range. {tail}")


def to_jsonable(o):
    """numpy -> plain Python; NaN/inf -> None."""
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


class Engine:
    def __init__(self, bundle_dir, cnn_scorer=None, landmark_fn=None, pulse_fn=None, frames: int = 12, device: str | None = None,
                 fallback: bool = True, detector_fn=None, cascade_path=None, cam_fn=None, multi_landmark_fn=None):
        self.bundle = Bundle.load(bundle_dir)
        self.frames, self.device = frames, device
        self._cnn_scorer, self._landmark_fn, self._pulse_fn, self._cam_fn = cnn_scorer, landmark_fn, pulse_fn, cam_fn
        self._fallback, self._detector_fn, self._cascade_path = fallback, detector_fn, cascade_path
        self._extractor, self._image_ext, self._models, self._wrapped = None, None, {}, None
        self.fallback_error = None
        self._multi_landmark_fn, self._multi = multi_landmark_fn, {}

    # ---- lazy heavy components
    def _face_extractor(self):                      # consecutive frames (pulse): tracks the face from frame to frame
        if self._extractor is None:
            from engine.preprocess.face import FaceROIExtractor
            self._extractor = FaceROIExtractor()
        return self._extractor

    def _image_extractor(self):                     # the 12 sampled crop frames are about a second apart: detect each one independently
        if self._image_ext is None:
            from engine.preprocess.face import FaceROIExtractor
            self._image_ext = FaceROIExtractor(image_mode=True)
        return self._image_ext

    def _landmarks(self):
        if self._wrapped is None:
            base = self._landmark_fn or self._image_extractor().landmarks
            self._wrapped = base
            if self._fallback:
                try:
                    self._wrapped = FallbackLandmarks(base, self._detector_fn or haar_detector(cascade_path=self._cascade_path))
                except Exception as e:                       # e.g. OpenCV's cascade file missing: carry on without the fallback
                    self.fallback_error = f"{type(e).__name__}: {e}"
        return self._wrapped

    def _multi_landmarks(self, max_faces: int):
        """All faces per frame (for analyze_faces); one extractor per face limit, created on first use."""
        if self._multi_landmark_fn is not None:
            return self._multi_landmark_fn
        if max_faces not in self._multi:
            from engine.preprocess.face import FaceROIExtractor
            from engine.preprocess.fallback import haar_detector_all
            from engine.preprocess.multiface import MultiFaceLandmarks
            detect_all = None
            if self._fallback:
                try:
                    detect_all = haar_detector_all(cascade_path=self._cascade_path)
                except Exception as e:                   # cascade file missing: tiles still help
                    self.fallback_error = f"{type(e).__name__}: {e}"
            base = FaceROIExtractor(image_mode=True, max_faces=max_faces).all_landmarks
            self._multi[max_faces] = MultiFaceLandmarks(base, detect_all, max_faces=max_faces)
        return self._multi[max_faces]

    def _model(self, level: str):
        import torch
        from engine.training.finetune import build_classifier
        if level not in self._models:
            dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            m = build_classifier(self.bundle.arch, pretrained=False)          # the network the bundle's weights belong to; no download
            m.load_state_dict(torch.load(self.bundle.cnn_path(level), map_location=dev))
            self._models[level] = (m.to(dev).eval(), dev)
        return self._models[level]

    def _score_crops(self, level: str, crops: np.ndarray) -> np.ndarray:
        if self._cnn_scorer is not None:
            return np.asarray(self._cnn_scorer(level, crops), float)
        from engine.training.finetune import predict
        m, dev = self._model(level)
        return predict(m, crops, dev)

    def _cams(self, level: str, crops: np.ndarray) -> np.ndarray:
        if self._cam_fn is not None:
            return np.asarray(self._cam_fn(level, crops), float)
        from engine.explain import gradcam
        m, dev = self._model(level)
        return gradcam(m, crops, dev)

    def _pulse(self, path: str, max_seconds: float = 20.0) -> dict:
        if self._pulse_fn is not None:
            return self._pulse_fn(path)
        from engine.branches.rppg import signal as S
        traces, valid, fps = self._face_extractor().process_video(path, max_seconds)
        if len(traces) < fps * 5 or valid.mean() < 0.6:
            return {"usable": False, "note": "not enough video with a visible face for a pulse estimate"}
        sig = S.extract_pulse(np.nanmean(traces, axis=1), fps, "pos")
        hr, snr = S.estimate_hr(sig, fps)
        step = max(1, len(sig) // 300)
        wave = sig[::step]
        wave = (wave / (np.abs(wave).max() + 1e-9)).tolist()
        usable = snr > 3.0
        return {"usable": bool(usable), "snr_db": float(snr), "heart_rate_bpm": float(hr) if usable else None, "waveform": wave,
                "note": ("clear pulse found" if usable else "no clear pulse (typical for compressed video); "
                         "not used in the verdict")}

    # ---- main entry
    def analyze(self, path: str, with_pulse: bool = True, explain: bool = False) -> dict:
        lm = self._landmarks()
        if hasattr(lm, "used"):
            lm.used = 0
        crops, quals, info = extract_face_crops(str(path), self.frames, 224, landmark_fn=lm)
        frames = {"sampled": info["sampled"], "face_found": int(len(crops)), "via_fallback": int(getattr(lm, "used", 0))}
        return self._judge(path, crops, quals, info, frames, explain, (lambda: self._pulse(str(path))) if with_pulse else None)

    def _judge(self, path, crops, quals, info, frames, explain: bool = False, pulse=None) -> dict:
        """The verdict for one face's crops: quality and level, score, calibration, band, reliability, second opinion, heatmaps.
        pulse: None, or a function that returns the pulse cue (called only when there is a verdict)."""
        b, warnings = self.bundle, []
        base = {"frames": frames, "disclaimer": DISCLAIMER}
        if len(crops) < MIN_CROPS:
            return to_jsonable({**base, "status": "abstained", "verdict": None, "score": None,
                                "reliability": {"level": "none", "reasons": [f"face found in only {len(crops)} of {info['sampled']} sampled frames"]},
                                "warnings": ["No reliable face track, so the engine does not give a verdict."]})
        q = video_quality(quals, str(path), info["height"], info["fps"], info["n_frames"])
        level, level_conf = b.detect_level(q)
        out_of_range = b.out_of_range(q)
        probs = self._score_crops(level, crops)
        raw = float(np.mean(probs))
        score = b.calibrate(level, raw)
        thr = b.threshold(level)
        thr_src = b.threshold_source(level)
        if thr_src != "default":
            warnings.append(f"A domain-specific threshold is active ({thr_src}); the reference performance shown was measured with the default threshold and does not apply.")
        ref = b.meta["reference"][level]

        reasons = []
        small = b.small_face(level, q.get("q_crop_px"))
        if level == b.levels[-1]:
            reasons.append(f"heavily compressed video ({level}-like): reference AUC drops to {ref['auc_test']:.2f}")
        else:
            reasons.append(f"{level}-like video quality: reference AUC {ref['auc_test']:.2f}")
        if len(crops) < max(MIN_CROPS + 2, int(0.6 * info["sampled"])):
            reasons.append(f"face found in only {len(crops)} of {info['sampled']} sampled frames")
        if frames["via_fallback"]:
            reasons.append(f"face found only by the fallback detector in {frames['via_fallback']} of {len(crops)} frames (small or off-angle face)")
        if out_of_range:
            reasons += out_of_range
        fam = b.familiarity(q)
        # Only one direction is informative: on held-out FaceForensics++ videos the classifier said "lighter compression" while the
        # measurements said "heavier" for about 3% of c23 videos and 0% of c40 videos, but the reverse happened for 16% of c40 videos.
        disagree = (fam is not None and fam["nearest_level"] != level
                    and b.levels.index(level) < b.levels.index(fam["nearest_level"]))
        second = None
        if disagree:
            lv2 = fam["nearest_level"]
            s2 = b.calibrate(lv2, float(np.mean(self._score_crops(lv2, crops))))
            bd2 = b.band(lv2, s2)
            second = {"level": lv2, "score": s2, "band": bd2[0] if bd2 else None}
            reasons.append(f"the two quality checks disagree: the classifier says {level}-like, but the measurements are closer to "
                           f"{lv2}-like training videos")
        if small is not None:
            reasons.append(f"the face is only {q['q_crop_px']:.0f} px wide and was enlarged {224 / q['q_crop_px']:.1f}x for the model; "
                           f"90% of the training faces were wider than {small:.0f} px")
        rel = ("unfamiliar" if out_of_range else
               "reduced" if (level == b.levels[-1] or small is not None or disagree or len(crops) < int(0.6 * info["sampled"])) else "typical")
        reasons.append("this checks technical quality only (compression, resolution, face size); content, pose, lighting and the "
                       "type of manipulation are not checked")
        if rel != "typical":
            warnings.append("This video is less like the training videos than usual; treat the verdict with extra caution.")

        bd = b.band(level, score)
        reading = None if bd is None else band_reading(bd[0], bd[1], level)
        name = None if bd is None else bd[0]
        conflict = bool(bd and second and second["band"] and second["band"] != bd[0])
        if conflict:                                   # the two compression readings disagree: do not commit to high or low
            name = "uncertain"
            reading = (f"Middle score. The engine reads this video differently depending on the compression level it assumes "
                       f"({level}-like: {bd[0]} band, score {score:.2f}; {second['level']}-like: {second['band']} band, score {second['score']:.2f}), "
                       f"so it does not commit to a high or low reading. In this range it cannot separate real from fake videos.")
        if reading and rel != "typical":
            reading += " This video is unlike the training videos in the ways listed under reliability, so these rates may not apply to it."
        if reading and second and not conflict:
            reading += f" Treated as {second['level']}-like instead, the score would be {second['score']:.2f} ({second['band']} band)."
        band = None if bd is None else {"name": name, "primary": bd[0], "reading": reading,
                                        "edges": {"low": bd[1]["t_low"], "high": bd[1]["t_high"]}}
        cues = {"cnn": {"raw_score": raw, "per_frame": probs, "per_frame_calibrated": [b.calibrate(level, p) for p in probs], "used_in_verdict": True,
                        "reference_auc_test": ref["auc_test"]}}
        feats = crops_features(crops).reshape(1, -1)
        cues["frequency"] = {"score": float(b.d["freq_models"][level].predict_proba(feats)[0, 1]), "used_in_verdict": False,
                             "note": "weak cue (reference AUC about 0.65 to 0.70); mostly reflects face smoothness"}
        cues["pulse"] = pulse() if pulse is not None else None
        if cues["pulse"] is not None:
            cues["pulse"]["used_in_verdict"] = False
        explanation = None
        if explain:                                    # heatmaps of the highest-scoring crops, from the same model that gave the score
            from engine.explain import build_explanation, skipped_explanation, top_frames
            if band is not None and band["name"] == "low":   # little evidence to map; a map would still show a red spot and mislead
                explanation = skipped_explanation()
            else:
                idx = top_frames(probs, 3)
                explanation = build_explanation(crops, cues["cnn"]["per_frame_calibrated"], idx, self._cams(level, crops[idx]))
        return to_jsonable({**base, "status": "ok", "explanation": explanation,
                            "verdict": "likely manipulated" if score >= thr else "no manipulation detected",
                            "score": score, "threshold": thr, "threshold_source": thr_src, "band": band, "second_opinion": second,
                            "reliability": {"level": rel, "reasons": reasons},
                            "quality": {"detected_level": level, "level_confidence": level_conf, "features": q, "out_of_range": out_of_range,
                                    "familiarity": fam},
                            "cues": cues, "reference_performance": ref, "warnings": warnings})

    def analyze_faces(self, path: str, explain: bool = False, max_faces: int = 5) -> dict:
        """Several people in one video: one result per person (face track), and the video's verdict from its most suspicious face.
        Not done here: the pulse (it needs one face followed through consecutive frames), and the fallback detector for small faces
        (it handles one face only). Faces seen in fewer than MIN_CROPS sampled frames are counted but not judged."""
        import cv2
        from engine.explain import data_uri
        from engine.preprocess.multiface import extract_face_tracks
        tracks, info = extract_face_tracks(str(path), self.frames, 224, multi_landmark_fn=self._multi_landmarks(max_faces), max_faces=max_faces)
        people, brief = [], 0
        for t in tracks:
            if len(t["crops"]) < MIN_CROPS:
                brief += 1
                continue
            frames = {"sampled": info["sampled"], "face_found": int(len(t["crops"])), "via_fallback": 0}
            r = self._judge(path, t["crops"], t["quals"], info, frames, explain)
            mid = len(t["crops"]) // 2
            r["face"] = {"person": len(people) + 1, "frames": t["frames"], "box": [int(v) for v in t["boxes"][mid]], "share_of_frame": t["area"],
                         "thumbnail": data_uri(cv2.resize(t["crops"][mid], (96, 96), interpolation=cv2.INTER_AREA))}
            people.append(r)
        base = {"mode": "multi_face", "disclaimer": DISCLAIMER, "faces_seen_briefly": brief,
                "frames": {"sampled": info["sampled"], "faces_per_frame": info["faces_per_frame"]}}
        if not people:
            return to_jsonable({**base, "status": "abstained", "verdict": None, "score": None, "faces": [],
                                "reliability": {"level": "none", "reasons": [f"no face was found in at least {MIN_CROPS} of {info['sampled']} sampled frames"]},
                                "warnings": ["No reliable face track, so the engine does not give a verdict."]})
        top = max(range(len(people)), key=lambda i: people[i]["score"])
        warnings = []
        if len(people) > 1:
            warnings.append(f"{len(people)} people were analysed separately. With several real faces in a video, the chance that at least one "
                            "of them scores high by mistake is larger than for a single face.")
        if brief:
            warnings.append(f"{brief} face(s) appeared in fewer than {MIN_CROPS} of the {info['sampled']} sampled frames and were not judged.")
        m = people[top]
        return to_jsonable({**base, "status": "ok", "faces": people, "most_suspicious": m["face"]["person"], "verdict": m["verdict"],
                            "score": m["score"], "band": m["band"], "reliability": m["reliability"], "warnings": warnings})


def format_report(r: dict) -> str:
    """Plain-text summary of an analysis result (used by scripts/analyze_video.py)."""
    L = [f"status: {r['status']}   frames with a face: {r['frames']['face_found']}/{r['frames']['sampled']}"]
    if r["status"] == "abstained":
        L.append("reason: " + "; ".join(r["reliability"]["reasons"]))
    else:
        if r.get("band"):
            L.append(f"band: {r['band']['reading']}")
        L.append(f"default decision: {r['verdict']}   (score {r['score']:.2f}, threshold {r['threshold']:.2f})")
        L.append(f"video quality vs training data: {r['reliability']['level']}  - " + "; ".join(r["reliability"]["reasons"]))
        q = r["quality"]
        L.append(f"detected quality: {q['detected_level']}-like (confidence {q['level_confidence']:.2f}; this only picks the nearer of two levels)")
        f = q["features"]
        names = ("sharpness", "blockiness", "crop_px", "bitrate_kbps", "height", "fps")
        L.append("measurements: " + ", ".join(f"{n} {f['q_' + n]:.1f}" for n in names if f.get("q_" + n) is not None))
        L.append("unfamiliar: " + "; ".join(q["out_of_range"]) if q["out_of_range"] else "unfamiliar: no, all six measurements are in the usual range")
        fam = q.get("familiarity")
        if fam:
            L.append(f"familiarity check: nearest {fam['nearest_level']}-like; largest z-score {fam['z'][fam['largest']]:.1f} ({fam['largest']}), limit {fam['limit']:.1f}; "
                     + ", ".join(f"{k} {v:.1f}" for k, v in fam["z"].items()))
        c = r["cues"]
        L.append(f"CNN raw score {c['cnn']['raw_score']:.2f}; frequency cue {c['frequency']['score']:.2f} (not used in verdict)")
        if c["pulse"]:
            p = c["pulse"]
            L.append("pulse: " + p["note"] + (f" (SNR {p['snr_db']:.1f} dB)" if p.get("snr_db") is not None else ""))
        L += ["warning: " + w for w in r["warnings"]]
    L += ["", r["disclaimer"]]
    return "\n".join(L)
