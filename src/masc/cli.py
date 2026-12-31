"""UTF-8 file interface. Keep the document on stdout and diagnostics on stderr."""

import argparse
import json
import os
import sys
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from . import polar
from .api import ChatAPI
from .document import MASC
from .sentences import split_sentences
from .verification import id_bits


def _parser():
    parser = argparse.ArgumentParser(prog="masc", description="MASC document watermarking")
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("split", help="preview sentences as a JSON array")
    encode = commands.add_parser("encode", help="write a watermarked document")
    decode = commands.add_parser("decode", help="print recovered bits")
    verify = commands.add_parser("verify", help="score a claimed watermark ID")
    for command in (split, encode, decode, verify):
        command.add_argument("input", type=Path, help="UTF-8 document")
    for command in (encode, decode, verify):
        command.add_argument("--k", type=int, default=8, help="zero-based bit index (default 8)")
        command.add_argument("--device", help="torch device, e.g. cpu or cuda:0")
    target = encode.add_mutually_exclusive_group(required=True)
    target.add_argument("--bits", help="one bit per sentence or a Polar payload")
    target.add_argument("--id", help="derive wire bits from this watermark ID")
    verify.add_argument("--id", required=True, help="claimed watermark ID")
    verify.add_argument("--threshold", type=float, help="accept scores strictly above this value")
    for command in (encode, verify):
        command.add_argument("--sentence-ids", type=Path, help="one stable ID per line, in order")
    encode.add_argument("--polar", action="store_true", help="use a 128-sentence Polar block")
    encode.add_argument("--budget", type=int, default=512, help="raw rewrites per sentence (1–512)")
    encode.add_argument("--workers", type=int, default=16, help="maximum parallel chat calls")
    encode.add_argument("--max-tokens", type=int, default=64, help="rewrite token limit")
    encode.add_argument("--generic", action="store_true", help="omit Qwen-specific request fields")
    encode.add_argument(
        "--trace", type=Path, help="save a private JSONL record after each sentence"
    )
    encode.add_argument("-o", "--output", type=Path, help="new UTF-8 file (default stdout)")
    decode.add_argument("--payload-size", type=int, help="enable Polar decoding for K bits")
    decode.add_argument("--expected-count", type=int, help="reject a changed sentence count")
    return parser


def _run(args):
    text = args.input.read_bytes().decode("utf-8")
    if args.command == "split":
        print(json.dumps(split_sentences(text), ensure_ascii=False, indent=2))
        return 0
    key = os.getenv("MASC_SECRET_KEY", "")
    if not key.isascii() or not key.isdecimal() or len(key) > 256:
        raise ValueError("set MASC_SECRET_KEY to an unsigned decimal projection seed")
    model = MASC(int(key), k=args.k, device=args.device)
    if args.command == "decode":
        print(
            model.decode(text, payload_size=args.payload_size, expected_count=args.expected_count)
        )
        return 0

    ids = args.sentence_ids.read_text(encoding="utf-8").splitlines() if args.sentence_ids else None
    if args.command == "verify":
        result = model.verify(text, args.id, sentence_ids=ids, threshold=args.threshold)
        print(json.dumps(asdict(result)))
        return 0

    if args.id is not None:
        if args.polar:
            raise ValueError("--polar requires --bits")
        args.bits = id_bits(args.id, len(split_sentences(text)), ids)
    elif ids is not None:
        raise ValueError("--sentence-ids requires --id")

    if args.output and args.output.exists():
        raise ValueError("output file already exists")
    if args.output and args.trace and args.output.resolve() == args.trace.resolve():
        raise ValueError("use different paths for trace and output")
    with ExitStack() as stack:
        model.api = stack.enter_context(
            ChatAPI.from_env(
                qwen=False if args.generic else None,
                max_tokens=args.max_tokens,
            )
        )
        trace = None
        if args.trace:
            fd = os.open(args.trace, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            trace = stack.enter_context(os.fdopen(fd, "w", encoding="utf-8"))

        def save(carrier):
            if trace is not None:
                print(json.dumps(asdict(carrier), ensure_ascii=False), file=trace, flush=True)

        result = model.encode(
            text,
            args.bits,
            budget=args.budget,
            workers=args.workers,
            use_polar=args.polar,
            on_carrier=save,
        )

    if args.output:
        with args.output.open("xb") as output:
            output.write(result.text.encode("utf-8"))
    else:
        sys.stdout.buffer.write(result.text.encode("utf-8"))

    errors = sum(c.reading.bit != c.target for c in result.carriers)
    print(
        f"{len(result.carriers)} sentences, {len(result.failures)} source fallbacks, "
        f"{errors} wire errors",
        file=sys.stderr,
    )
    if args.polar:
        try:
            recovered = polar.decode(result.observed_bits, len(args.bits))
        except ValueError:
            recovered = None
    else:
        recovered = result.observed_bits
    if recovered != args.bits:
        print("Payload recovery failed. Inspect the trace or try a larger budget.", file=sys.stderr)
        return 3
    return 0


def main(argv=None):
    parser = _parser()
    try:
        return _run(parser.parse_args(argv))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
