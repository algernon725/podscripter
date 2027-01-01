# Experiment: speaker diarization on an AMD GPU

Status: **in progress, not merged.**

This branch can run speaker diarization on an AMD GPU through ROCm. Whisper stays on the CPU, and the CPU remains the default for everything. The target card is a Radeon AI PRO R9700 (gfx1201) on Bazzite with Podman.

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

## Transcribe with diarization on the GPU

```bash
mkdir -p models/miopen/cache models/miopen/config

podman run --rm $GPU_FLAGS \
  -v "$PWD":/app \
  -v "$PWD/models/huggingface":/root/.cache/huggingface \
  -v "$PWD/models/miopen/cache":/root/.cache/miopen \
  -v "$PWD/models/miopen/config":/root/.config/miopen \
  podscripter-rocm python3 /app/podscripter.py \
  /app/audio-files/example.mp3 --output_dir /app/audio-files \
  --enable-diarization --diarization-device cuda
```

The two `miopen` mounts keep the GPU code that AMD's software compiles on first use. Without them, every run compiles it again, which takes about 10 s.

The log says `device: GPU` when the GPU is used. If the GPU fails, a warning says so and diarization is redone on the CPU.

## How it works

- Nearly all of diarization's CPU time is in the speaker embedding model (31.1 of 31.7 s on a 2-minute clip, before v0.24.1), so that is the part that moves to the GPU.
- The segmentation model stays on the CPU on AMD. Its LSTM has a [reported failure on AMD GPUs](https://github.com/pyannote/pyannote-audio/issues/1995), and it took only 0.6 s of those 31.7 s.

## Results

Measured on 2026-12-31 (CPU diarization) and 2027-01-01 (the rest), with the v0.24.1 CPU fix on both sides. CPU: Ryzen 5 9600X. Diarization was timed with `tests/benchmarks/bench_diarization_device.py`.

| Audio | What was timed | CPU | GPU | Speedup |
|---|---|---|---|---|
| ep311, 5-minute clip | diarization | 36.0 s | 8.0 s | 4.5x |
| ep314, 5-minute clip | diarization | 34.2 s | 8.1 s | 4.2x |
| ep318, 5-minute clip | diarization | 35.2 s | 8.1 s | 4.3x |
| Episode 319, full | diarization | 199.6 s | 50.4 s | 4.0x |
| Episode 321, full | diarization | 189.1 s | 46.3 s | 4.1x |
| Episode 319, full | whole transcription, Whisper `medium` on the CPU | 7 min 29 s | 5 min 4 s | 1.5x |

- **Labels:** identical speaker segments on the three clips and on 11 full episodes (310-319 and 321). For episode 319, the transcript, raw and diarization files were byte-for-byte the same.
- **Whole transcription:** the GPU saves about 2 min 24 s on episode 319. Whisper, still on the CPU, is now most of the remaining time.
- **First run:** with nothing compiled yet, the first clip took 23.1 s. In a new container with the saved `miopen` folders it took 12.8 s, and repeats in the same process took 8.0 s.
- **Batch size:** 33 and 96 were each 0.1 to 0.4 s faster per clip than the default 32. Keep the default.
- **GPU memory:** 1.6 GB at the default batch size.

### Before v0.24.1

pyannote 4.0.4 runs the embedding model three times on each 10-second window, once per possible speaker. Since v0.24.1, podscripter runs the shared part once (`_share_repeated_audio()`). Before that, the same clips took 83-85 s on the CPU and about 18 s on the GPU, so the fix made both about 2.3x faster.
