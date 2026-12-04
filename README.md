# Reproducing Table 2 of "Can Speech LLMs Think while Listening?"

[Shih et al., arXiv 2510.07497](https://arxiv.org/abs/2510.07497) 논문의 **Table 2**를 데이터셋 구축부터 학습·평가까지 처음부터 재현한 코드입니다.
Moshi(speech LLM)에 text chain-of-thought(CoT)와 스트리밍 사용자 ASR을 붙여 fine-tuning하고, 음성 추론 벤치마크(SRQA)에서 텍스트·음성 LLM 베이스라인과 비교합니다.

## 결과 (재현값 / 논문값)

| Model | ARC-E | ARC-C | SIQA | PIQA | GSM8K | LLaMA-QS |
|---|---|---|---|---|---|---|
| LLaMA2-7b-Chat | 69.5 / 63.7 | 59.8 / 47.1 | 43.0 / 13.4 | 23.0 / 25.8 | 29.7 / 29.4 | 75.7 / 70.6 |
| Gemma-7B-Instruct | 80.3 / 82.5 | 65.0 / 66.2 | 45.5 / 18.3 | 36.3 / 45.0 | 44.2 / 43.1 | 72.7 / 69.7 |
| Qwen2-Audio-7B-Instruct | 63.8 / 59.1 | 52.3 / 42.4 | 33.2 / 21.9 | 27.3 / 24.5 | 18.8 / 18.1 | 67.0 / 64.7 |
| Kimi-Audio-7B-Instruct | 90.2 / 83.0 | 81.6 / 71.5 | 54.8 / 32.9 | 34.6 / 34.4 | 82.2 / 15.7 | 78.7 / 61.7 |
| Moshi (baseline) | 31.6 / 30.2 | 21.8 / 21.5 | 27.4 / 22.8 | 26.4 / 23.8 | 5.7 / 8.7 | 48.7 / 42.8 |
| **Moshi + CoT** | **73.4** / 77.7 | **56.8** / 59.8 | **53.0** / 56.1 | **49.5** / 56.9 | **19.6** / 16.1 | 59.3 / 57.8 |
| w/o Streaming User ASR | 55.5 / 55.8 | 39.9 / 44.0 | 47.4 / 50.1 | 43.7 / 46.3 | 17.0 / 12.2 | 53.7 / 59.9 |

- CoT fine-tuning으로 원본 Moshi 대비 정확도가 과제별 평균 **2.44배** 올랐습니다(논문 2.4배).
- 스트리밍 ASR을 빼면 추론 5개 과제 모두에서 정확도가 떨어집니다(논문과 같은 경향).
- Moshi 계열 18칸 중 15칸이 논문 값과 ±5점 안입니다.

## 파이프라인

| 단계 | 코드 | 내용 |
|---|---|---|
| 데이터 1 | `src/data/s1_filter.py` | CoT-Collection에서 질문 60단어 이하 샘플 선택 (691K) |
| 데이터 2 | `src/data/s2_rewrite.py` | LLM(Llama-3.1-8B)으로 질문·답·근거를 구어체로 변환 (논문 A.6 프롬프트) |
| 데이터 3 | `src/data/s3_tts_mimi.py`, `layout.py`, `tts.py` | TTS(Kokoro, 24 kHz) → 3-stream 시퀀스 구성 → Mimi 토큰화 (677K) |
| 학습 | `src/train/` | Moshi full fine-tuning (FSDP2, GPU 2장), w/o-ASR ablation |
| 평가셋 | `src/eval/build_srqa.py`, `srqa_tts.py` | ARC-E/C, SIQA, PIQA, GSM8K, LLaMA-Questions를 음성 질문으로 변환 |
| 추론 | `src/eval/infer_moshi.py` | Moshi 스트리밍 추론 (논문의 강제 디코딩 적용) |
| 채점 | `src/eval/transcribe.py`, `judge.py` | Mimi 디코딩 → VAD → Whisper → LLM judge |
| 베이스라인 | `src/eval/text_llm.py`, `qwen2_audio.py`, `kimi_audio.py` | 텍스트·음성 LLM 4종 |
| 표 | `src/eval/make_table.py` | `results/table2.md` 생성 |

`scripts/`에는 각 단계를 SLURM으로 제출하는 sbatch 스크립트가 있습니다.

## 문서

구현 상세(시퀀스 레이아웃, 특수 토큰, 학습 설정, 강제 디코딩), 논문 대비 차이 전체, 다시 돌리는 방법은 **[HANDOFF.md](HANDOFF.md)**에 정리했습니다.

## 실행 환경과 주의

- 학습 데이터(약 6 GB), 평가셋 음성, 체크포인트(모델당 15 GB), 추론 출력은 용량 때문에 저장소에 포함하지 않았습니다.
- `env.sh`와 `scripts/*.sbatch`의 경로는 실험한 서버 기준입니다. 다른 환경에서는 경로를 바꿔서 쓰면 됩니다.
- Kimi-Audio 베이스라인에는 [MoonshotAI/Kimi-Audio](https://github.com/MoonshotAI/Kimi-Audio)를 `ext/Kimi-Audio`에 submodule까지 포함해 받아야 합니다. `ext/flash_attn_shim`은 Blackwell GPU에서 flash-attn을 PyTorch SDPA로 대신하는 코드입니다.
