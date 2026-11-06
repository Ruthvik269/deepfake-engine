from __future__ import annotations


def make_windows(n_frames: int, fs: float, win_s: float = 20.0, hop_s: float = 10.0):
    """Return a list of (start_frame, end_frame) overlapping windows.

    Short clips (< win_s) yield one window covering the whole clip.
    """
    win = int(round(win_s * fs))
    hop = int(round(hop_s * fs))
    if n_frames <= win:
        return [(0, n_frames)]
    return [(s, s + win) for s in range(0, n_frames - win + 1, hop)]
