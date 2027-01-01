# podscripter on an AMD GPU (experimental)

podscripter can run transcription (Whisper) and speaker diarization on an AMD GPU through ROCm. The CPU remains the default for everything. It has been tested on one card, a Radeon AI PRO R9700 (gfx1201), on Bazzite with Podman.

## Setup

Run everything on the host, from the repo folder. The host only needs its normal `amdgpu` kernel driver.

```bash
podman build -f Dockerfile.rocm -t podscripter-rocm .
```

Every GPU run needs these flags:

```bash
GPU_FLAGS="--device /dev/kfd --device /dev/dri -e ROCR_VISIBLE_DEVICES=0 --group-add keep-groups --security-opt label=disable"
```

`ROCR_VISIBLE_DEVICES=0` picks the first GPU, which is the R9700 here, and hides the processor's built-in one. Pass all of `/dev/dri`, not just the R9700's device: a rootless container still sees both GPUs listed by the kernel, and when ROCm can't open one of them it reports "No HIP GPUs are available".

`label=disable` turns off SELinux separation for that one container, so the `:z` mount suffix isn't needed.

## Transcribe on the GPU

```bash
mkdir -p models/miopen/cache models/miopen/config

podman run --rm $GPU_FLAGS \
  -v "$PWD":/app \
  -v "$PWD/models/huggingface":/root/.cache/huggingface \
  -v "$PWD/models/miopen/cache":/root/.cache/miopen \
  -v "$PWD/models/miopen/config":/root/.config/miopen \
  podscripter-rocm python3 /app/podscripter.py \
  /app/audio-files/example.mp3 --output_dir /app/audio-files \
  --enable-diarization --device cuda
```

The two `miopen` mounts keep the GPU code that AMD's software compiles on first use. Without them, every run compiles it again, which takes about 10 s.

The `GPU:` line at the start shows what runs on the GPU and which card was found, for example `enabled for transcription and speaker diarization (AMD Radeon AI PRO R9700, 32 GB)`. If the GPU is missing or fails, a warning says so and that step runs on the CPU.

`--diarization-device` sets the device for speaker diarization alone, so you can run just one of the two steps on the GPU.

## How it works

- Whisper runs on CTranslate2, which publishes an AMD build for ROCm 7.2. It uses the ROCm libraries that come with PyTorch, so the image doesn't need a separate ROCm install.
- On a GPU, `--compute-type auto` means `float16`. Against `int8_float16` it was about 10% faster, and it gave the same text when a file was repeated.
- An AMD memory bug can give wrong text or crash Whisper ([CTranslate2 #2090](https://github.com/OpenNMT/CTranslate2/issues/2090), [#2021](https://github.com/OpenNMT/CTranslate2/issues/2021)). The image sets `CT2_CUDA_ALLOCATOR=cub_caching`, which avoids it.
- Nearly all of diarization's CPU time is in the speaker embedding model (31.1 of 31.7 s on a 2-minute clip, before v0.24.1), so that is the part that moves to the GPU.
- The segmentation model stays on the CPU on AMD. Its LSTM has a [reported failure on AMD GPUs](https://github.com/pyannote/pyannote-audio/issues/1995), and it took only 0.6 s of those 31.7 s.

## Results: a full episode

Episode 319 (32 minutes, Spanish) from start to finish, with Whisper `medium` and speaker diarization, measured on 2026-12-31. CPU: Ryzen 5 9600X.

| Runs on the GPU | Time |
|---|---|
| Nothing | 7 min 29 s |
| Speaker diarization | 5 min 4 s |
| Transcription and speaker diarization | 2 min 11 s |

The very first run took 2 min 23 s, while AMD's software compiled its GPU code. Both GPU runs gave byte-for-byte the same files.

## Results: Whisper `medium`

Transcription step only, same computer.

| Audio | CPU | GPU | Speedup |
|---|---|---|---|
| ep311, 5-minute clip | 40.2 s | 10.6 s | 3.8x |
| ep314, 5-minute clip | 49.0 s | 12.7 s | 3.9x |
| ep318, 5-minute clip | 41.8 s | 11.5 s | 3.6x |
| Episode 319, full (32 minutes) | 260.3 s | 64.6 s | 4.0x |

- **Accuracy:** no loss. On 131 recordings with known transcripts (English, Spanish and French, 17,113 words), 5.5% of words were wrong on the GPU and 5.8% on the CPU. The difference is too small to call the GPU better.
- **The text is not identical to the CPU's:** about 4% of the words differ on episode 319. Most of that comes from the CPU, which uses a compressed (`int8`) model; the GPU differs from the uncompressed model in only 0.3%.
- **GPU memory:** about 3.6 GB.

## Results: speaker diarization

Measured on 2026-12-31 with the v0.24.1 CPU fix on both sides. CPU: Ryzen 5 9600X. Diarization was timed with `tests/benchmarks/bench_diarization_device.py`.

| Audio | What was timed | CPU | GPU | Speedup |
|---|---|---|---|---|
| ep311, 5-minute clip | diarization | 36.0 s | 8.0 s | 4.5x |
| ep314, 5-minute clip | diarization | 34.2 s | 8.1 s | 4.2x |
| ep318, 5-minute clip | diarization | 35.2 s | 8.1 s | 4.3x |
| Episode 319, full | diarization | 199.6 s | 50.4 s | 4.0x |
| Episode 321, full | diarization | 189.1 s | 46.3 s | 4.1x |
| Episode 319, full | whole transcription, Whisper `medium` on the CPU | 7 min 29 s | 5 min 4 s | 1.5x |

- **Labels:** identical speaker segments on the three clips and on 11 full episodes (310-319 and 321). The 11 episodes were checked again with the current image (PyTorch 2.11, ROCm 7.2), with the same result and about the same times. For episode 319, the transcript, raw and diarization files were byte-for-byte the same.
- **Whole transcription:** the GPU saves about 2 min 24 s on episode 319. Whisper, still on the CPU, is now most of the remaining time.
- **First run:** with nothing compiled yet, the first clip took 23.1 s. In a new container with the saved `miopen` folders it took 12.8 s, and repeats in the same process took 8.0 s.
- **Batch size:** 33 and 96 were each 0.1 to 0.4 s faster per clip than the default 32. Keep the default.
- **GPU memory:** 1.6 GB at the default batch size.

### Before v0.24.1

pyannote 4.0.4 runs the embedding model three times on each 10-second window, once per possible speaker. Since v0.24.1, podscripter runs the shared part once (`_share_repeated_audio()`). Before that, the same clips took 83-85 s on the CPU and about 18 s on the GPU, so the fix made both about 2.3x faster.
