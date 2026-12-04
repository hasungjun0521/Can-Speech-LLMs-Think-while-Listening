"""Token ids and the 3-stream training-sequence layout (Fig. 1, Sec. 2.2)."""
import re
from dataclasses import dataclass

import numpy as np

FRAME_RATE = 12.5
FRAME = 1920  # samples per Mimi frame at 24 kHz

# Moshi text stream: PAD=3, EPAD=0. The paper's special tokens reuse SentencePiece byte pieces
# <0x01>.. (ids 5..9, never seen in cleaned English text) so the model architecture is unchanged.
# Ids 7/8 are reserved for <switch_cot>/<switch_asr> (early-CoT interleaving, not used for Table 2).
PAD, EPAD = 3, 0
START_COT, END_COT, FINISH_ANS = 5, 6, 9

# row 17 of the stored array; the w/o-ASR ablation masks R_ASR
R_PAD, R_ASR, R_COT, R_ANS, R_SPECIAL = 0, 1, 2, 3, 4

_CTRL = re.compile(r"[\x00-\x1f\x7f]")


def clean_text(s):
    return _CTRL.sub(" ", s)


@dataclass
class Word:
    text: str
    start: float  # seconds from the start of its own utterance


@dataclass
class Layout:
    T: int
    q_start: int
    a_start: int
    text: np.ndarray
    role: np.ndarray
    cot_start: int
    q_end: int


def place_words(text, role, role_value, words, offset_frames, sp, min_frame=0):
    """Moshi-style alignment: a word's tokens start at its frame (never overlapping the previous
    word) and the PAD right before a word becomes EPAD. Returns the frame after the last token."""
    cur = min_frame
    for w in words:
        toks = sp.encode(clean_text(w.text))
        if not toks:
            continue
        f = max(int(round(w.start * FRAME_RATE)) + offset_frames, cur)
        if f > 0 and text[f - 1] == PAD:
            text[f - 1] = EPAD
        text[f : f + len(toks)] = toks
        role[f : f + len(toks)] = role_value
        cur = f + len(toks)
    return cur


def build_layout(sp, q_words, q_frames, cot_text, a_words, a_frames, k=6, lead=2, tail=4, max_T=1000):
    """[lead silence] question (+ streaming ASR at word_start + k) -> <start_cot> CoT <end_cot> -> answer.
    Returns None if the sequence is longer than max_T frames."""
    cot_toks = sp.encode(clean_text(cot_text))
    text = np.full(4 * max_T, PAD, dtype=np.int64)  # roomy buffer, trimmed to T at the end
    role = np.full(4 * max_T, R_PAD, dtype=np.int64)

    q_start, q_end = lead, lead + q_frames
    asr_end = place_words(text, role, R_ASR, q_words, q_start + k, sp)

    cot_start = max(asr_end, q_end)  # question over and the streaming transcript caught up
    text[cot_start], role[cot_start] = START_COT, R_SPECIAL
    p = cot_start + 1
    text[p : p + len(cot_toks)] = cot_toks
    role[p : p + len(cot_toks)] = R_COT
    p += len(cot_toks)
    text[p], role[p] = END_COT, R_SPECIAL

    a_start = p + 2  # one frame for the EPAD that triggers speech
    ans_end = place_words(text, role, R_ANS, a_words, a_start, sp, min_frame=a_start)
    text[ans_end], role[ans_end] = FINISH_ANS, R_SPECIAL
    T = max(a_start + a_frames, ans_end + 1) + tail
    if T > max_T:
        return None
    return Layout(T, q_start, a_start, text[:T], role[:T], cot_start, q_end)
