from __future__ import annotations

"""Dual-API novel TTS: split chunks across two servers, write one ordered output dir."""

import argparse
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from .batch_tts import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_BATCH_THRESHOLD,
    DEFAULT_CHARS_PER_SEC,
    DEFAULT_FRAGMENT_INTERVAL,
    DEFAULT_MAX_RETRIES,
    DEFAULT_MAX_TEXT_LENGTH,
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_SPLIT_METHOD,
    DEFAULT_TOP_K,
    build_payload,
    estimate_chars_per_sec,
    format_duration,
    release_server_cache,
    request_audio,
    set_model,
    split_text,
)
from .common import ROLE_PROFILES, get_role_profile

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split novel chunks across two GPT-SoVITS API servers (dual GPU)."
    )
    parser.add_argument("--file-path", type=Path, required=True)
    parser.add_argument("--role", choices=sorted(ROLE_PROFILES), default="真人男")
    parser.add_argument("--server-url-a", default="http://127.0.0.1:9880")
    parser.add_argument("--server-url-b", default="http://127.0.0.1:9881")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-text-length", type=int, default=DEFAULT_MAX_TEXT_LENGTH)
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument(
        "--split-method",
        choices=["auto", "cut0", "cut1", "cut2", "cut3", "cut4", "cut5", "cut20"],
        default=DEFAULT_SPLIT_METHOD,
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--batch-threshold", type=float, default=DEFAULT_BATCH_THRESHOLD)
    parser.add_argument("--split-bucket", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--parallel-infer", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--text-lang", default="zh")
    parser.add_argument("--speed-factor", type=float, default=None)
    parser.add_argument("--fragment-interval", type=float, default=DEFAULT_FRAGMENT_INTERVAL)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--repetition-penalty", type=float, default=DEFAULT_REPETITION_PENALTY)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--media-type", choices=["wav", "ogg", "aac"], default="wav")
    parser.add_argument("--set-model", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--chars-per-sec", type=float, default=DEFAULT_CHARS_PER_SEC)
    parser.add_argument(
        "--partition",
        choices=["half", "interleave"],
        default="half",
        help="half=first/second half by chunk count; interleave=even/odd indices",
    )
    parser.add_argument(
        "--min-bytes",
        type=int,
        default=100_000,
        help="Reject (and retry once) outputs smaller than this (guards 1s silence stubs)",
    )
    return parser.parse_args()


def partition_indices(n: int, mode: str) -> tuple[list[int], list[int]]:
    indices = list(range(n))
    if mode == "interleave":
        return indices[0::2], indices[1::2]
    mid = (n + 1) // 2
    return indices[:mid], indices[mid:]


def synthesize_one(
    index: int,
    chunk: str,
    server_url: str,
    profile,
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[int, float, int]:
    extension = args.media_type
    output_path = output_dir / f"{index}.{extension}"
    if output_path.exists() and output_path.stat().st_size >= args.min_bytes:
        return index, 0.0, 0

    payload = build_payload(profile, chunk, args)
    if not payload["text"]:
        LOGGER.warning("chunk=%d empty after filter; skip", index)
        return index, 0.0, 0

    started = time.perf_counter()
    audio = request_audio(server_url.rstrip("/"), payload, args.max_retries)
    if len(audio) < args.min_bytes:
        LOGGER.warning(
            "chunk=%d too small (%d B) from %s; retry once",
            index,
            len(audio),
            server_url,
        )
        audio = request_audio(server_url.rstrip("/"), payload, args.max_retries)
    if len(audio) < args.min_bytes:
        raise RuntimeError(
            f"chunk={index} still too small ({len(audio)} B) — likely silent API failure"
        )
    output_path.write_bytes(audio)
    elapsed = time.perf_counter() - started
    return index, elapsed, len(payload["text"])


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    args = parse_args()
    profile = get_role_profile(args.role)
    input_path = args.file_path
    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    output_dir = args.output_dir or (
        Path("local_tts/output") / f"{input_path.stem}_{args.role}_dual"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.set_model:
        set_model(args.server_url_a.rstrip("/"), profile)
        set_model(args.server_url_b.rstrip("/"), profile)

    text = input_path.read_text(encoding="utf-8", errors="ignore").replace("\n", "").replace(" ", "")
    chunks = split_text(text, args.max_text_length)
    part_a, part_b = partition_indices(len(chunks), args.partition)
    LOGGER.info(
        "chunks=%d partition=%s A=%d B=%d servers=%s | %s",
        len(chunks),
        args.partition,
        len(part_a),
        len(part_b),
        args.server_url_a,
        args.server_url_b,
    )

    # warm each server with a short prefix from its first pending chunk
    for server, part in ((args.server_url_a, part_a), (args.server_url_b, part_b)):
        pending = [
            i
            for i in part
            if not (output_dir / f"{i}.{args.media_type}").exists()
            or (output_dir / f"{i}.{args.media_type}").stat().st_size < args.min_bytes
        ]
        if not pending:
            continue
        warm = build_payload(profile, chunks[pending[0]][:240], args)
        if warm["text"]:
            LOGGER.info("warm %s (%d chars)", server, len(warm["text"]))
            request_audio(server.rstrip("/"), warm, args.max_retries)

    jobs: list[tuple[int, str]] = []
    for index in part_a:
        jobs.append((index, args.server_url_a))
    for index in part_b:
        jobs.append((index, args.server_url_b))

    chunk_seconds: list[float] = []
    chunk_chars: list[int] = []
    wall0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {
            pool.submit(
                synthesize_one,
                index,
                chunks[index],
                server,
                profile,
                args,
                output_dir,
            ): index
            for index, server in jobs
        }
        with tqdm(total=len(jobs), desc=str(output_dir)) as bar:
            for fut in as_completed(futures):
                index, elapsed, chars = fut.result()
                if elapsed > 0 and chars > 0:
                    chunk_seconds.append(elapsed)
                    chunk_chars.append(chars)
                    rate = estimate_chars_per_sec(chunk_chars, chunk_seconds, args.chars_per_sec)
                    LOGGER.info(
                        "chunk=%d done wall=%.2fs chars=%d live≈%.0f 字/秒",
                        index,
                        elapsed,
                        chars,
                        rate,
                    )
                bar.update(1)

    wall = time.perf_counter() - wall0
    rate = estimate_chars_per_sec(chunk_chars, chunk_seconds, args.chars_per_sec)
    LOGGER.info(
        "dual done: chunks=%d wall=%s ≈%.0f 字/秒 -> %s",
        len(chunks),
        format_duration(wall),
        rate,
        output_dir,
    )
    for server in (args.server_url_a, args.server_url_b):
        release_server_cache(server)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
