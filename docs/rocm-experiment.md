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
podman run --rm $GPU_FLAGS \
  -v "$PWD":/app \
  -v "$PWD/models/huggingface":/root/.cache/huggingface \
  podscripter-rocm python3 /app/podscripter.py \
  /app/audio-files/example.mp3 --output_dir /app/audio-files \
  --enable-diarization --diarization-device cuda
```

The log says `device: GPU` when the GPU is used. If the GPU fails, a warning says so and diarization is redone on the CPU.

## How it works

- Nearly all of diarization's CPU time is in the speaker embedding model (31.1 of 31.7 s on a 2-minute clip), so that is the part that moves to the GPU.
- The segmentation model stays on the CPU on AMD. Its LSTM has a [reported failure on AMD GPUs](https://github.com/pyannote/pyannote-audio/issues/1995), and it took only 0.6 s of those 31.7 s.

## Results so far

Three 5-minute clips (episodes 311, 314 and 318), measured with `tests/benchmarks/bench_diarization_device.py`. CPU: Ryzen 5 9600X.

| Clip | CPU | GPU | Speedup |
|---|---|---|---|
| ep311 | 85.2 s | 18.2 s | 4.7x |
| ep314 | 84.4 s | 18.3 s | 4.6x |
| ep318 | 82.9 s | 18.3 s | 4.5x |

- **Labels:** no difference from the CPU: same speaker counts, 0.00% label difference, and every speaker change matched.
- **First run:** about 19 s slower, while AMD's software compiles GPU code. The compiled code is lost with the container, so with `podman run --rm` every run pays this until that cache is mounted.
- **Batch size:** an embedding batch of 128 was no faster than the default 32, used 8.4 GB instead of 2.2 GB, and made the first run about 77 s slower. Keep the default.

Not measured yet: a full episode from start to finish.

These numbers are from before v0.24.1, on both sides.

### After the v0.24.1 CPU fix

pyannote 4.0.4 runs the embedding model three times on each 10-second window, once per possible speaker. Since v0.24.1, podscripter runs the shared part once (`_share_repeated_audio()`), and this branch now includes that. On the same three clips the CPU takes 36.0, 34.2 and 35.2 s, with identical segments. Against those times, the GPU results above are only about a 1.9x speedup.

The GPU has not been timed with the fix yet.
