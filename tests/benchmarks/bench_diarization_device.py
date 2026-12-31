#!/usr/bin/env python3
"""Compare speaker diarization speed and labels between the CPU and a GPU.

    python3 tests/benchmarks/bench_diarization_device.py run --device cpu \
        --output .bench-cache/rocm/cpu.json clip1.mp3 clip2.mp3
    python3 tests/benchmarks/bench_diarization_device.py run --device cuda --repeats 2 \
        --output .bench-cache/rocm/gpu.json clip1.mp3 clip2.mp3
    python3 tests/benchmarks/bench_diarization_device.py compare \
        .bench-cache/rocm/cpu.json .bench-cache/rocm/gpu.json

`run` exits with status 1 if a GPU run fell back to the CPU. The first GPU run is timed
separately because AMD compiles GPU code on first use. Clips are matched by file name.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

BOUNDARY_TOLERANCE_SEC = 0.5


def run(args) -> int:
    import torch
    import speaker_diarization as sd

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.embedding_batch_size:
        load = sd._load_pipeline

        def load_with_batch_size(token):
            pipeline = load(token)
            pipeline.embedding_batch_size = args.embedding_batch_size
            return pipeline

        sd._load_pipeline = load_with_batch_size

    report = {
        "requested_device": args.device,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" and torch.cuda.is_available() else None,
        "embedding_batch_size": args.embedding_batch_size or "default",
        "clips": {},
    }
    ok = True
    for media in args.media:
        seconds = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            result = sd.diarize_audio(media, device=args.device)
            seconds.append(round(time.perf_counter() - start, 2))
            ok = ok and result["device"] == args.device
        report["clips"][Path(media).name] = {
            "seconds": seconds,
            "used_device": result["device"],
            "num_speakers": result["num_speakers"],
            "segments": result["segments"],
            "speaker_boundaries": result["speaker_boundaries"],
        }
        print(f"{Path(media).name}: {seconds} s on {result['device']}, {result['num_speakers']} speakers", flush=True)
    if report["gpu"]:
        report["peak_gpu_memory_mb"] = round(torch.cuda.max_memory_reserved() / 2**20)
        print(f"Peak GPU memory: {report['peak_gpu_memory_mb']} MB")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"Wrote {output}")
    if not ok:
        print(f"FAILED: at least one run did not use the requested device ({args.device})")
    return 0 if ok else 1


def _match_boundaries(reference: list[float], other: list[float]) -> tuple[int, int, int]:
    """Return (matched, only in reference, only in other), pairing each boundary at most once."""
    remaining = sorted(other)
    matched = 0
    for t in sorted(reference):
        near = min(remaining, key=lambda x: abs(x - t), default=None)
        if near is not None and abs(near - t) <= BOUNDARY_TOLERANCE_SEC:
            remaining.remove(near)
            matched += 1
    return matched, len(reference) - matched, len(remaining)


def compare(args) -> int:
    from pyannote.core import Annotation, Segment, Timeline
    from pyannote.metrics.diarization import DiarizationErrorRate

    def annotation(segments):
        a = Annotation()
        for i, s in enumerate(segments):
            a[Segment(s["start"], s["end"]), i] = s["speaker"]
        return a

    ref, other = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (args.reference, args.other))
    common = [name for name in ref["clips"] if name in other["clips"]]
    if not common:
        print("No clips in common")
        return 1
    print(f"Reference: {ref['requested_device']} (torch {ref['torch']})")
    print(f"Other:     {other['requested_device']} {other['gpu'] or ''} (torch {other['torch']}), "
          f"embedding batch {other['embedding_batch_size']}, peak GPU memory {other.get('peak_gpu_memory_mb')} MB\n")
    for name in common:
        r, o = ref["clips"][name], other["clips"][name]
        a, b = annotation(r["segments"]), annotation(o["segments"])
        extent = (a.get_timeline() | b.get_timeline()).extent()
        der = DiarizationErrorRate()(a, b, uem=Timeline([extent]))
        matched, lost, new = _match_boundaries(r["speaker_boundaries"], o["speaker_boundaries"])
        print(name)
        print(f"  seconds:    {r['seconds']} -> {o['seconds']} (used: {o['used_device']}); "
              f"speedup {r['seconds'][-1] / o['seconds'][-1]:.1f}x, first run {r['seconds'][-1] / o['seconds'][0]:.1f}x")
        print(f"  speakers:   {r['num_speakers']} -> {o['num_speakers']}")
        print(f"  label diff: {der:.2%} of speech time")
        print(f"  boundaries: {matched} within {BOUNDARY_TOLERANCE_SEC} s, {lost} only in reference, {new} only in other")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="time diarization and save the result")
    p.add_argument("media", nargs="+")
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--embedding-batch-size", type=int, default=None, help="default: the model's own setting (32)")
    p.add_argument("--output", required=True)
    p.set_defaults(func=run)
    p = sub.add_parser("compare", help="compare two saved results")
    p.add_argument("reference")
    p.add_argument("other")
    p.set_defaults(func=compare)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
