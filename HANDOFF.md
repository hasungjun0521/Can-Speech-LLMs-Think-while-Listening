# HANDOFF — "Can Speech LLMs Think while Listening?" Table 2 재현

이 문서 하나로 이 실험 전체를 이어받을 수 있도록 정리했습니다. 무엇을 했는지, 어떻게 구현했는지, 데이터와 학습, 평가, 결과, 다시 돌리는 방법까지 담았습니다. 사람이 읽어도 되고, 자기 Claude에게 이 파일을 먼저 읽히고 시작해도 됩니다.

- 논문: Shih et al., *Can Speech LLMs Think while Listening?*, arXiv 2510.07497. PDF는 이 폴더의 `can speech llms think while listening.pdf`입니다.
- 목표: **논문 Table 2를 처음부터 재현.** 데이터셋 구축, Moshi 파인튜닝, 7개 모델 평가까지 전부 직접 했습니다.
- 상태: **완료 (2026-11-30).** 최종 표는 `results/table2.md`에 있습니다. 코드는 방어 코드 없이 최소한으로 정리했습니다(5절의 주의사항 참고).

---

## 0. 맡기 전에 꼭 지킬 규칙 (사용자 지시)

1. **연산은 전부 SLURM `sbatch`로 제출합니다.** 로그인 셸에서 직접 GPU를 쓰면 안 됩니다. 짧은 CPU 확인 작업은 `srun -p gpu -n1 --cpus-per-task=1 --mem=4G ...`로 돌립니다.
2. **이 프로젝트가 동시에 쓰는 GPU는 최대 2장입니다.** 공유 서버라서, `rtx6000` gres를 합쳐 2장을 넘기지 않도록 dependency를 짜야 합니다. MIG 슬라이스(`mig48gb`)는 쓰지 않습니다.
3. **CPU와 RAM은 최소로 씁니다.** 작업당 2–4 CPU, 16–32G가 기준입니다. 이 때문에 체크포인트 저장·로드와 데이터 로딩을 전부 RAM을 적게 쓰는 방식으로 짰습니다(4절 참고).
4. 공유 서버라서 다른 사용자의 작업이 GPU를 먼저 잡으면 대기가 생길 수 있습니다.

---

## 1. 결과 요약

| 모델 | ARC-E | ARC-C | SIQA | PIQA | GSM8K | LLaMA-QS |
|---|---|---|---|---|---|---|
| Helium (논문 값, 재현 불가) | – (79.6) | – (55.9) | – (51.0) | – (79.4) | – | – |
| LLaMA2-7b-Chat | 69.5 (63.7) | 59.8 (47.1) | 43.0 (13.4) | 23.0 (25.8) | 29.7 (29.4) | 75.7 (70.6) |
| Gemma-7B-Instruct | 80.3 (82.5) | 65.0 (66.2) | 45.5 (18.3) | 36.3 (45.0) | 44.2 (43.1) | 72.7 (69.7) |
| Qwen2-Audio-7B-Instruct | 63.8 (59.1) | 52.3 (42.4) | 33.2 (21.9) | 27.3 (24.5) | 18.8 (18.1) | 67.0 (64.7) |
| Kimi-Audio-7B-Instruct | 90.2 (83.0) | 81.6 (71.5) | 54.8 (32.9) | 34.6 (34.4) | 82.2 (15.7) | 78.7 (61.7) |
| Moshi (baseline) | 31.6 (30.2) | 21.8 (21.5) | 27.4 (22.8) | 26.4 (23.8) | 5.7 (8.7) | 48.7 (42.8) |
| **Moshi + CoT (ours)** | **73.4** (77.7) | **56.8** (59.8) | **53.0** (56.1) | **49.5** (56.9) | **19.6** (16.1) | 59.3 (57.8) |
| w/o Streaming User ASR | 55.5 (55.8) | 39.9 (44.0) | 47.4 (50.1) | 43.7 (46.3) | 17.0 (12.2) | 53.7 (59.9) |

각 칸은 `재현값 (논문값)`입니다. 정확도는 judge가 `<correct>`로 판정한 수를 평가셋 문항 수로 나눈 값입니다.

**논문 주장 재현 여부**
- ✅ **CoT로 2.4배 향상**: 추론 5종에서 과제별 향상 배율의 평균이 **2.44배**입니다. 논문도 같은 방식으로 계산하면 2.41배입니다.
- ✅ **스트리밍 ASR을 빼면 추론 5종 전부에서 정확도가 떨어집니다.**
- ✅ **Moshi+CoT는 음성 LLM 중 모든 추론 과제에서 2등 안에 듭니다.** PIQA는 1등, 나머지는 Kimi 다음 2등입니다.
- ✅ **Moshi 계열 18칸 중 15칸이 논문 값 ±5점 안이고, 18칸 모두 ±7.5점 안입니다.**
- ⚠️ **LLaMA-QS**: 논문은 ASR을 빼도 점수가 비슷하다고 했지만(59.9 vs 57.8), 우리는 5.6점 떨어졌습니다. 300문항이라 변동폭이 큽니다.

**논문과 크게 다른 칸과 그 이유**
- **베이스라인의 SIQA가 논문보다 높습니다** (텍스트 LLM 43–45 vs 논문 13–18). 우리는 원본 선택지 문장을 정답 기준으로 채점했고, 논문은 정답 형태가 달랐을 가능성이 큽니다. Moshi 계열 SIQA는 논문과 비슷합니다.
- **Kimi-Audio GSM8K는 82.2로, 논문 15.7과 크게 다릅니다.** 응답을 직접 확인해 보니 정상적인 단계별 풀이였습니다. 논문 쪽 평가 설정(음성 출력 사용 등)이 달랐던 것으로 보입니다.
- **ARC-C는 베이스라인 대부분이 +10점 정도 높습니다.** judge(70B vs 405B)나 rewrite 차이로 보입니다. Moshi 계열은 이 칸에서도 논문과 비슷합니다.
- 평가셋 문항 수가 일부 다릅니다: ARC-C는 1171 (논문 1172), PIQA는 1832 (논문 1838). rewrite가 끝내 실패한 1문항과 6문항이 빠졌습니다. SIQA는 1954로 논문과 같습니다.

---

## 2. 환경

| 항목 | 값 |
|---|---|
| 서버 | 단일 노드 `gpusystem`, SLURM 파티션 `gpu`, GPU는 RTX PRO 6000 Blackwell 96GB(`gpu:rtx6000`) |
| 공통 환경 변수 | `source /home/DLApplication/jun/twl/env.sh`. `PY`, `PYV`, `PYTHONPATH=src`, HF 캐시 경로, 스레드 제한을 설정합니다 |
| conda env (위치: `/home/sungjunha/qwen/Social_data/Social_model/.sungjunha_envs/`) | `twl`: torch 2.9.1 cu128 + moshi 0.2.13 + kokoro (학습, TTS, 추론, 받아쓰기) |
| | `twlvllm`: vLLM 0.34 (LLM rewrite, judge, 텍스트 LLM 베이스라인) |
| | `twlkimi`: torch 2.7.1 cu128 + transformers 4.51.3 (Kimi-Audio 전용) |
| HF 캐시 | `/data/sungjunha/Social_data/Social_model/.sungjunha_cache/huggingface/hub`. Llama-3.1-8B-Instruct만 `~/.cache/huggingface/hub`에 있습니다 |
| HF 토큰 | **없음.** 그래서 gated 모델은 ungated 미러를 씁니다(NousResearch Llama-2, unsloth Gemma). pyannote는 쓸 수 없어 Silero VAD로 대체했습니다 |
| conda 채널 | anaconda 기본 채널은 ToS를 수락하지 않았습니다. 패키지는 `-c conda-forge --override-channels`로 설치합니다 |
| 외부 코드 | `ext/Kimi-Audio`(공식 repo와 GLM-4-Voice submodule), `ext/flash_attn_shim`(아래 참고) |

**`ext/flash_attn_shim`**: Blackwell(sm_120)용 flash-attn 빌드가 없어서, flash-attn API를 PyTorch SDPA로 구현해 Kimi-Audio에 끼웠습니다.
- flash-attn은 q_len ≠ k_len일 때 causal mask를 **오른쪽 아래 기준**으로 정렬합니다(KV-cache로 디코딩할 때). SDPA의 `is_causal`은 왼쪽 위 기준이라, 이 경우엔 mask를 직접 만들어 넘깁니다.
- transformers는 pip로 설치된 flash-attn만 "사용 가능"으로 인식하므로, `kimi_audio.py`에서 `is_flash_attn_2_available`을 True로 패치합니다.

---

## 3. 디렉토리 구조

```
twl/
├── HANDOFF.md                  ← 이 문서
├── env.sh                      ← 모든 작업이 source하는 공통 환경 변수
├── src/
│   ├── data/
│   │   ├── s1_filter.py        1단계: CoT-Collection에서 질문 60단어 이하만 남김
│   │   ├── s2_rewrite.py       2단계: LLM으로 spoken 스타일 rewrite (A.6 프롬프트)
│   │   ├── s3_tts_mimi.py      3단계: TTS → 시퀀스 레이아웃 → Mimi 인코딩
│   │   ├── layout.py           토큰 id, 3-stream 시퀀스 레이아웃 (Fig. 1)
│   │   ├── tts.py              Kokoro TTS 래퍼 (단어 시작 시각 포함)
│   │   └── prompts.py          논문 A.6의 프롬프트 원문
│   ├── llm/vllm_runner.py      이어하기 가능한 vLLM 배치 실행기 (rewrite, judge, 텍스트 LLM 공용)
│   ├── train/
│   │   ├── sft.py              FSDP2 full fine-tuning
│   │   ├── dataset.py          mmap 기반 데이터셋, 길이별 버킷 배치, ASR 제거 마스킹
│   │   └── ckpt.py             RAM을 적게 쓰는 체크포인트 저장·로드, bf16 export
│   └── eval/
│       ├── build_srqa.py       SRQA 평가셋 생성 (원본 로드 + rewrite)
│       ├── srqa_tts.py         평가셋 질문 TTS
│       ├── infer_moshi.py      Moshi 스트리밍 추론 (강제 디코딩 포함)
│       ├── transcribe.py       Mimi 디코딩 → Silero VAD → Whisper
│       ├── text_llm.py / qwen2_audio.py / kimi_audio.py   베이스라인
│       ├── judge.py            LLM judge (A.6 프롬프트)
│       └── make_table.py       results → Table 2 (논문 값 병기)
├── scripts/
│   ├── download_models / setup_kimi_env.sbatch   모델 다운로드, Kimi env 구성 (CPU)
│   ├── stage2_rewrite / p_s3.sbatch              학습 데이터 2·3단계
│   ├── p_train.sbatch / smoke.sbatch             학습 / 스모크 테스트
│   ├── p_evaldata / p_baselines / p_eval_moshi / p_judge.sbatch   평가
│   └── watch.sh, monitor_events.sh               진행 상황 모니터링
├── data/
│   ├── cot_filtered.jsonl              691,141개
│   ├── cot_rewritten.jsonl.shard{0,1}  677,112개
│   ├── train/                          s{shard}_c{chunk}.npy/.json, 332개 chunk, 677,039 샘플 (5.5GB)
│   ├── srqa/{task}.jsonl, srqa/wav/{task}/*.wav   평가셋 (6.0GB)
│   └── train_smoke/, srqa_smoke/        스모크 테스트용 고정 데이터 (256 샘플 / 질문 4개, 다시 만드는 코드는 없음)
├── ckpt/
│   ├── moshi_cot/final                 추론용 bf16 (15GB). 이어하기용 resume은 학습 완료 후 삭제
│   └── moshi_cot_noasr/final
├── results/
│   ├── <model>/<task>.hyp.jsonl, <task>.judge.jsonl   모델 응답(텍스트) / judge 판정
│   ├── moshi_*/<task>.jsonl, moshi_*/<task>/<id>.npz  Moshi 추론 출력 (text 토큰 + 시스템 오디오 코드)
│   └── table2.md                                      최종 표
└── logs/                       각 SLURM 작업의 로그 (6절의 작업 기록 참고)
```

---

## 4. 구현 상세

### 4.1 데이터 파이프라인 (논문 Sec 4.1)

1. **s1 필터링**: CoT-Collection(`kaist-ai/CoT-Collection`, 1,837,928개)에서 원본 질문이 60단어를 넘는 샘플을 버리면 **691,141개**가 남습니다. 논문은 약 690K입니다.
2. **s2 rewrite**: Llama-3.1-8B-Instruct(vLLM, greedy)로 질문·답·rationale을 A.6 프롬프트에 따라 바꿉니다.
   - 프롬프트에 한 줄을 추가했습니다: "If it is NOT a multiple choice question, do not invent any choices." 8B 모델이 객관식이 아닌 질문에도 가짜 선택지를 만들었기 때문입니다.
   - 실패한 출력은 sampling으로 한 번 더 생성하고, 그래도 실패하면 버립니다. 실패 기준: JSON 파싱 실패, 질문 80단어 초과, 답 60단어 초과, rationale 200단어 초과, 원본에 없는 "A, B, C" 선택지 생성.
   - 결과: **677,112개 (약 2% 버림).** GPU 2장, 약 2시간 14분.
3. **s3 TTS+Mimi**:
   - Kokoro-82M(24kHz mono)로 질문은 26개 영어 음성 중 무작위로, 답은 고정 남성 음성(`am_michael`)으로 합성합니다. 단어 시작 시각도 함께 받습니다.
   - 4.2절의 레이아웃으로 시퀀스를 만들고, 사용자 채널과 시스템 채널 파형을 각각 통째로 Mimi(12.5Hz, 8 codebook)로 인코딩합니다.
   - wav는 저장하지 않습니다. 저장했다면 약 500GB였을 것입니다.
   - 80초(1000 frame)를 넘거나 TTS 결과가 비면 버립니다. **최종 677,039 샘플(73개 버림), 평균 길이 18.8초.**
   - GPU 2장, shard당 약 12.5시간.

### 4.2 3-stream 시퀀스 레이아웃 (Fig. 1, Sec 2.2) — `src/data/layout.py`

```
frame:   0  lead  ...  q_end                     cot_start ... end_cot  a_start ...
user:    [무음][질문 음성...........][무음 ..........................................]
text:    PAD.. | 스트리밍 ASR(k=6 지연) | <start_cot> CoT 토큰 <end_cot> EPAD 답 텍스트 <finish_ans> PAD..
system:  [무음 ...................................................][답 음성.........]
```

- **스트리밍 ASR**: 사용자 질문의 각 단어 토큰을 `단어 시작 frame + lead + k(6)`에 둡니다. k=6이면 480ms 지연입니다.
- **Moshi 정렬 규칙**: 한 단어의 토큰은 연속된 frame에 놓이고, 앞 단어와 겹치면 오른쪽으로 밉니다. 단어 바로 앞의 PAD는 EPAD로 바꿉니다.
- `<start_cot>`의 위치는 `max(ASR이 끝난 frame, 질문이 끝난 frame)`입니다. CoT 토큰은 frame마다 하나씩, 오디오 없이 이어집니다.
- `<end_cot>` 다음에 EPAD 한 frame을 두고 답 오디오가 시작됩니다. EPAD는 Moshi가 말을 시작하게 하는 신호입니다.
- **특수 토큰**: Moshi의 SentencePiece 어휘에서 영어 텍스트에 나오지 않는 byte 조각 `<0x01>..`(id 5–9)를 재사용합니다.
  - `<start_cot>`=5, `<end_cot>`=6, `<finish_ans>`=9이고, 7·8은 `<switch_cot>`/`<switch_asr>`용으로 남겨 두었습니다(Table 2에는 쓰이지 않음).
  - 이렇게 하면 임베딩을 늘릴 필요가 없어 모델 구조가 그대로입니다.
- **저장 형식**: `int16 [18, T]`. row 0 = text, 1–8 = 시스템 오디오, 9–16 = 사용자 오디오, 17 = role(0 PAD, 1 ASR, 2 CoT, 3 ANS, 4 special).
- **w/o Streaming User ASR**: 같은 시퀀스에서 role이 ASR인 토큰과 그 앞의 EPAD를 PAD로 바꿉니다(`dataset.py`의 `get(no_asr=True)`). 논문의 "otherwise retaining the same training sequences"와 같습니다.

### 4.3 학습 (Sec 2.2, A.2) — `src/train/sft.py`

- **초기화**: `kyutai/moshiko-pytorch-bf16`에서 시작해 **full fine-tuning**합니다. fp32 master weight와 bf16 연산을 씁니다. lr 4e-6에서는 bf16로 업데이트하면 반올림에 묻혀 사라지기 때문입니다.
- **하이퍼파라미터** (논문 A.2와 같음):
  - lr 4e-6, warmup 400, 이후 cosine으로 0까지 감소
  - global batch 128 = GPU 2장 × micro-batch 8 × accumulation 8
  - 8,000 step (약 1.5 epoch)
  - AdamW (0.9, 0.95, wd 0.1), grad clip 1.0
- **loss**: 논문은 "same NLL loss"라고만 합니다. Moshi 공식 fine-tuning 레시피를 따랐습니다.
  - text CE: PAD/EPAD 가중치 0.5
  - 시스템 오디오 CE: semantic codebook(cb0) 가중치 ×100
  - 사용자 오디오는 입력으로만 쓰고 loss에 넣지 않습니다.
- **FSDP2**: Moshi의 `StreamingModule`이 `abc.ABC`와 `typing.Generic`을 섞어 쓰는 탓에 FSDP2가 클래스를 바꿔 끼우지 못합니다. 그래서 각 transformer/depformer 레이어와 모델 전체를 평범한 `nn.Module`인 `Shell`로 감싸서 shard합니다. 저장된 이름의 `inner.`는 export할 때 지웁니다.
- **activation checkpointing**: `lm_kwargs_overrides={"gradient_checkpointing": True}`. GPU 메모리는 71.8G/96G입니다.
- **체크포인트** (`ckpt.py`): 작업당 32G RAM 제한 때문에 둘 다 직접 구현했습니다.
  - **resume**: 각 rank가 자기 shard(파라미터 + AdamW 상태)를 1GB씩 safetensors로 씁니다. 임시 폴더에 다 쓴 뒤 rename하므로, 저장 중에 죽어도 이전 체크포인트가 남습니다.
  - **final**: bf16 weight를 텐서 하나씩 모아 2GB 파일들로 export합니다.
  - PyTorch DCP는 rank당 약 46GB를 RAM에 올리므로 쓰지 않았습니다.
- **이어하기**: `ckpt/<run>/resume`이 있으면 자동으로 이어갑니다. 데이터 순서가 결정적이라 이미 학습한 batch는 건너뜁니다. shard가 rank별로 저장되므로 **저장할 때와 같은 GPU 수로만** 이어갈 수 있습니다(검사 코드는 없습니다).
- **속도**: 10.74 s/step, **1회 학습에 23h54m**입니다. 최종 loss: CoT 모델 text 0.26 / audio 0.076.

### 4.4 평가 (Sec 4.2)

- **SRQA 평가셋** (`build_srqa.py`, `srqa_tts.py`):
  - ARC-E/ARC-C(test), PIQA/SIQA(validation)는 A.6의 과제별 프롬프트로 Llama-3.1-8B가 rewrite합니다.
  - GSM8K(test)와 LLaMA-Questions는 rewrite 프롬프트가 주어지지 않아 원문을 그대로 씁니다. Table 7의 예시도 원문입니다.
  - 질문은 Kokoro로 합성합니다(학습과 같은 26개 음성).
  - HF의 PIQA/SIQA는 loading script라서 `refs/convert/parquet` 브랜치의 parquet을 직접 읽습니다.
  - **SIQA**: 8B rewrite가 선택지와 맥락을 자주 빠뜨리므로, 선택지 3개를 모두 포함해야 통과시키고 최대 4번 다시 생성합니다. 그래도 실패하면 템플릿 "{context} {question} Would it be A, B, or C?"를 씁니다(679/1954개). 정답은 원본 선택지 문장입니다.
- **Moshi 추론** (`infer_moshi.py`):
  - 질문 앞에 무음 2 frame을 두고, 최대 700 frame까지 생성하며, batch 32입니다.
  - 학습에서는 frame t의 모델이 사용자 frame t-1까지만 봅니다. 그래서 사용자 스트림을 **한 frame 늦게** 넣습니다.
  - **강제 디코딩** (논문 Sec 2.2): 처음 lead+k frame은 PAD로 강제합니다. q_end+k+2까지 `<start_cot>`가 나오지 않으면 그 시점에 강제합니다. 원본 Moshi는 대신 그 시점에 아직 조용하면 EPAD를 강제합니다(Sec 2.1).
  - 강제는 `on_text_logits_hook`에서 해당 토큰을 뺀 나머지 logit을 -inf로 만드는 방식입니다.
  - 디코딩 설정은 Moshi 기본값입니다: temp 0.8/0.7, top-k 250/25.
  - `<finish_ans>` 후 25 frame이 지나면 멈춥니다. 원본 Moshi는 끝 표시 토큰이 없어 항상 700 frame까지 생성합니다.
- **받아쓰기** (`transcribe.py`): Mimi로 디코딩한 뒤 Silero VAD로 첫 발화 시작부터 마지막 발화 끝까지 잘라 Whisper large-v3에 넣습니다. **시스템 채널 전체**를 대상으로 합니다. 원본 Moshi는 질문이 끝나기 전에 답을 시작하는 경우가 있기 때문입니다.
- **judge** (`judge.py`):
  - 모델: Llama-3.1-70B-Instruct AWQ-INT4. 논문의 405B는 GPU 2장에 올라가지 않습니다.
  - 프롬프트: A.6 원문.
  - 12,000자를 넘는 응답(반복 출력)은 앞 4,000자와 뒤 8,000자만 남깁니다.
  - 정확도 = `<correct>` 수 / 평가셋 문항 수.
- **베이스라인**:
  - 텍스트 LLM(LLaMA2-chat, Gemma-it)은 rewrite된 텍스트 질문을 받습니다. NousResearch 미러에는 chat template이 없어 Llama-2 공식 형식을 직접 넣었습니다.
  - Qwen2-Audio는 오디오만 받는 voice-chat 모드로 돌립니다.
  - Kimi-Audio는 오디오를 받아 텍스트를 greedy로 생성합니다(`twlkimi` env + shim).

---

## 5. 다시 돌리는 방법

```bash
source /home/DLApplication/jun/twl/env.sh && cd $TWL
# 0) 모델 다운로드 / Kimi env 구성 (CPU 작업)
sbatch scripts/download_models.sbatch; sbatch scripts/setup_kimi_env.sbatch
# 1) 필터링 (CPU, 짧음)
srun -p gpu -n1 --cpus-per-task=1 --mem=16G $PY src/data/s1_filter.py --src $HF_HUB_CACHE/datasets--kaist-ai--CoT-Collection/snapshots/*/data/CoT_collection_en.json
# 2) rewrite (GPU 2장, 약 2h)
sbatch scripts/stage2_rewrite.sbatch 0; sbatch scripts/stage2_rewrite.sbatch 1
# 3) TTS+Mimi (GPU 2장, 약 12.5h)
sbatch scripts/p_s3.sbatch 0; sbatch scripts/p_s3.sbatch 1
# 4) 스모크 테스트 (GPU 2장, 약 10분, data/*_smoke 고정 데이터 사용):
#    학습 4 step → 저장 → 이어하기 → export → 추론 → 받아쓰기 → Qwen/Kimi
sbatch scripts/smoke.sbatch
# 5) 학습 (각각 GPU 2장, 약 24h)
sbatch scripts/p_train.sbatch ckpt/moshi_cot
sbatch scripts/p_train.sbatch ckpt/moshi_cot_noasr --no_asr
# 6) 평가셋 (GPU 1장, 약 1h) → 베이스라인 (GPU 1장, 약 15h; 텍스트 LLM, Qwen2, Kimi, 원본 Moshi)
sbatch scripts/p_evaldata.sbatch; sbatch scripts/p_baselines.sbatch
# 7) 파인튜닝 모델 평가 (모델당 GPU 1장, 약 2.5h)
sbatch scripts/p_eval_moshi.sbatch ckpt/moshi_cot/final:moshi_cot
sbatch scripts/p_eval_moshi.sbatch ckpt/moshi_cot_noasr/final:moshi_cot_noasr
# 8) judge + 표 (GPU 1장, 모든 모델 처음부터 하면 약 3h)
sbatch scripts/p_judge.sbatch
```

- 단계 사이는 `--dependency=afterok:<jobid>`로 연결합니다. **동시에 잡히는 GPU가 2장을 넘지 않게** 짜야 합니다.
- **코드에는 입력 파일 존재 확인 같은 방어 코드가 없습니다.** 각 스크립트는 앞 단계 출력이 모두 있다고 가정하므로, 앞 단계가 끝난 뒤에 돌려야 합니다. 예를 들어 judge는 `--names`와 `--tasks`로 지정한 모든 `hyp.jsonl`이 있어야 합니다.
- 건너뛰는 경우는 두 가지만 처리합니다. TTS 결과가 비었거나 시퀀스가 80초를 넘으면 `None`을 돌려받아 해당 샘플을 버립니다.
- **모든 단계는 이어하기가 됩니다.** rewrite, judge, 베이스라인은 출력 jsonl에 이미 있는 id를 건너뜁니다. s3는 chunk의 `.json`이 있으면 건너뜁니다. 학습은 `resume`부터 이어갑니다. 그래서 실패하면 원인만 고치고 같은 명령을 다시 제출하면 됩니다.
- 하나의 과제만 다시 하려면 `--tasks siqa`처럼 지정하고, 해당 `results/*/siqa.*`를 지운 뒤 돌립니다.
- 알아둘 비결정성:
  - vLLM judge는 같은 코드로 두 번 돌려도 300문항 중 1개 정도 판정이 바뀔 수 있습니다. 표의 수치에 ±0.3점 정도 흔들림이 있다고 보면 됩니다.
  - 학습을 resume하면 끊지 않고 돌린 경우와 loss가 약 0.02% 다르게 나옵니다(GPU 부동소수점 비결정성). 최종 두 학습은 resume 없이 한 번에 끝났습니다.
- 모니터링: `tmux attach -t twl`은 `scripts/watch.sh`를 띄워 둔 창입니다. `scripts/monitor_events.sh`는 작업 상태 변화와 로그 에러를 한 줄씩 출력합니다.

---

## 6. 작업 기록 (최종 결과를 만든 SLURM 작업, `logs/slurm_*_<id>.out`)

| 단계 | job | 소요 |
|---|---|---|
| rewrite shard 0/1 | 10353 / 10354 | 2h14m |
| TTS+Mimi shard 1/0 | 10421 / 10493 | 12h55m / 12h10m |
| 스모크 테스트 | 10419 | 10m |
| 베이스라인 + 원본 Moshi (SIQA 제외) | 10494 | 15h04m |
| 학습 Moshi+CoT / ASR 제거 | 10496 / 10497 | 23h54m / 23h54m |
| 파인튜닝 모델 평가 (SIQA 제외) | 10576 / 10577 | 2h33m / 2h31m |
| judge (SIQA 제외) | 10578 | 2h39m |
| SIQA 평가 (7개 모델) / judge | 10633, 10634 / 10635 | 2h41m, 1h08m / 47m |

---

## 7. 논문 대비 차이 (전체 목록)

| 논문 | 여기 | 이유 |
|---|---|---|
| rewrite용 LLM 미명시 | Llama-3.1-8B-Instruct (vLLM, greedy) | 로컬에 있음 |
| A.6 rewrite 프롬프트 원문 | + "do not invent choices" 한 줄, 가짜 선택지 필터 | 8B 모델의 hallucination |
| 후처리 필터 언급 없음 | 길이·JSON·선택지 필터 (약 2% 버림), 특수문자 제거 | 데이터 품질 |
| 내부 TTS (24kHz) | Kokoro-82M (24kHz mono) | 내부 엔진은 비공개 |
| 음성 선택 미명시 | 사용자: 26개 음성 무작위, 시스템: `am_michael` | Moshiko는 남성 음성 |
| 최대 길이 미명시 | 80초(1000 frame) 초과 샘플 버림 | 메모리 |
| 새 특수 토큰 | SPM byte 조각 id 5–9 재사용 | 모델 구조 유지 |
| "same NLL loss" | text CE(PAD 0.5) + audio CE(cb0 ×100) | Moshi 공식 fine-tuning 레시피 |
| 8×A100 | 2×RTX PRO 6000, accumulation으로 batch 128 맞춤 | 하드웨어 |
| SIQA rewrite | 선택지 검사 + 4회 재생성 + 템플릿(679개), 정답은 원본 선택지 | 8B rewrite가 SIQA 선택지를 자주 빠뜨림 |
| 디코딩 설정 미명시 | Moshi 기본값 (temp 0.8/0.7, top-k 250/25) | |
| 받아쓰기 구간 미명시 | 시스템 채널 전체 | 원본 Moshi가 일찍 말을 시작함 |
| LLaMA-3.1-405B judge | Llama-3.1-70B-Instruct AWQ-INT4 | 405B(AWQ도 219GB)는 GPU 2장에 안 들어감 |
| pyannote VAD | Silero VAD | gated |
| Helium 행 | 논문 값 그대로 | 모델 비공개 (논문도 같음) |
| 반복 실행 | 시드 1회 | 시간 |

---

## 8. 남은 일 / 다음 단계 제안

- **하지 않은 것**: Fig. 4(ASR 지연 2–6 sweep), Fig. 5·Table 4(Question Completeness 기반 early CoT, Correct/Length-DPO).
  - 레이아웃에는 `<switch_cot>`/`<switch_asr>` id(7, 8)를 남겨 두었습니다. QC 계산에 필요한 X_p 추정용 Llama-3.1-8B도 있습니다.
  - early CoT를 하려면 `build_layout`이 CoT를 ASR의 PAD 자리에 끼워 넣도록 바꿔야 합니다(논문 Sec 3.3).
- **신뢰도 보강**: 시드를 바꿔 반복 실행(특히 LLaMA-QS 300문항), 405B judge와 교차 검증.
- **SIQA 베이스라인 차이 분석**: 정답 형태(원본 선택지 vs spoken 문장)에 따라 judge 결과가 얼마나 달라지는지.
- **체크포인트**: 이어하기용 `ckpt/*/resume`(fp32 + AdamW 상태, 각 86GB)은 삭제했습니다. 남은 `final`은 bf16 weight뿐이라, 학습을 이어 가려면 `final`에서 새로 시작해야 합니다(옵티마이저 상태는 없음).
