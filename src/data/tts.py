"""Kokoro-82M (24 kHz) with word start times; stand-in for the paper's internal TTS."""
import numpy as np

from data.layout import Word

SYSTEM_VOICE = "am_michael"  # Moshiko is male
USER_VOICES = [
    "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore", "af_nicole", "af_nova",
    "af_river", "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam",
    "am_onyx", "am_puck", "bf_alice", "bf_emma", "bf_isabella", "bf_lily", "bm_daniel", "bm_fable",
    "bm_george", "bm_lewis",
]


class KokoroTTS:
    def __init__(self, device="cuda"):
        from kokoro import KModel, KPipeline

        model = KModel(repo_id="hexgrad/Kokoro-82M").to(device).eval()
        self.pipes = {lc: KPipeline(lang_code=lc, repo_id="hexgrad/Kokoro-82M", model=model) for lc in "ab"}
        self.user_voices = USER_VOICES
        self.system_voice = SYSTEM_VOICE

    def synth(self, text, voice):
        """-> (float32 audio at 24 kHz, list[Word]) or None if nothing was spoken.
        Punctuation tokens are merged into the preceding word."""
        audios, words, offset = [], [], 0.0
        for res in self.pipes[voice[0]](text, voice=voice, split_pattern=None):
            if res.audio is None:
                continue
            cur, last_t = None, offset
            for tk in res.tokens:
                if cur is None:
                    cur = Word(tk.text, offset + tk.start_ts if tk.start_ts is not None else last_t)
                else:
                    cur.text += tk.text
                if tk.end_ts is not None:
                    last_t = offset + tk.end_ts
                if tk.whitespace:
                    words.append(cur)
                    cur = None
            if cur is not None:
                words.append(cur)
            audio = res.audio.detach().cpu().numpy().astype(np.float32)
            audios.append(audio)
            offset += len(audio) / 24000
        return (np.concatenate(audios), words) if words else None
