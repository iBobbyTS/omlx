# SPDX-License-Identifier: Apache-2.0
"""A private benchmark fixture for retrieval and JSON formatting."""

import hashlib
import json


def retrieval_prompt(tokenizer, filler, seed):
    digest = hashlib.sha256(f"{seed}:{len(filler)}:retrieval".encode()).hexdigest()
    expected = {"batch": digest[:8].upper(), "packs": 100 + int(digest[8:12], 16) % 900}
    marker = "LOCAL_BENCHMARK_ARCHIVE_CONTENT"
    user_message = (
        "Read the archive below. It contains a single authoritative shipment record for Depot Juniper.\n"
        f"BEGIN ARCHIVE\n{marker}\nEND ARCHIVE\n"
        "What is the batch code and the number of packs for Depot Juniper? "
        'Return one JSON object with exactly the keys "batch" (a string) and "packs" (an integer). '
        "No prose or markdown."
    )
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    before, separator, after = rendered.partition(marker)
    if not separator or marker in after:
        raise ValueError("Chat template did not preserve the single archive placeholder")
    prefix = tokenizer.encode(before, add_special_tokens=False)
    suffix = tokenizer.encode(after, add_special_tokens=False)
    record = tokenizer.encode(
        f"\nSHIPMENT RECORD — Depot Juniper: batch {expected['batch']}, {expected['packs']} packs.\n",
        add_special_tokens=False,
    )
    filler_length = len(filler) - len(prefix) - len(record) - len(suffix)
    if filler_length < 0:
        raise ValueError("Local retrieval benchmark requires a longer prompt")
    middle = filler_length // 2
    return prefix + filler[:middle] + record + filler[middle:filler_length] + suffix, expected


def score_retrieval(text, expected):
    text = text.strip()
    try:
        start = text.index("{")
        parsed, end = json.JSONDecoder().raw_decode(text, idx=start)
    except ValueError:
        return {"batch": False, "packs": False, "json_only": False}
    return {
        "batch": parsed.get("batch") == expected["batch"],
        "packs": type(parsed.get("packs")) is int and parsed["packs"] == expected["packs"],
        "json_only": start == 0 and not text[end:].strip() and parsed.keys() == expected.keys(),
    }
