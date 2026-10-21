import argparse
import time
from pathlib import Path

import soundfile as sf
import torch
from omnivoice import OmniVoice

ROOT = Path(__file__).parent


def main():
    p = argparse.ArgumentParser(description="OmniVoice TTS on Apple Silicon (MPS)")
    p.add_argument("--text-file", default=str(ROOT / "test_text.txt"))
    p.add_argument("--output", default=str(ROOT / "output.wav"))
    p.add_argument("--language", default="Persian")
    p.add_argument("--ref-audio", default=None, help="optional reference audio for voice cloning")
    p.add_argument("--ref-text", default=None)
    p.add_argument("--instruct", default=None, help='voice design, e.g. "female, low pitch"')
    p.add_argument("--num-step", type=int, default=32)
    p.add_argument("--speed", type=float, default=1.0)
    args = p.parse_args()

    if not torch.backends.mps.is_available():
        raise SystemExit("MPS is not available on this machine.")

    text = Path(args.text_file).read_text(encoding="utf-8").strip()

    model = OmniVoice.from_pretrained(
        "k2-fsa/OmniVoice",
        device_map="mps",
        dtype=torch.float16,
    )

    kwargs = dict(text=text, language=args.language, num_step=args.num_step, speed=args.speed)
    if args.ref_audio:
        kwargs.update(ref_audio=args.ref_audio, ref_text=args.ref_text)
    elif args.instruct:
        kwargs.update(instruct=args.instruct)

    start = time.time()
    audio = model.generate(**kwargs)
    torch.mps.synchronize()
    wav = audio[0]
    sf.write(args.output, wav, 24000)
    print(f"Saved {args.output} ({len(wav) / 24000:.1f}s audio, generated in {time.time() - start:.1f}s)")


if __name__ == "__main__":
    main()
