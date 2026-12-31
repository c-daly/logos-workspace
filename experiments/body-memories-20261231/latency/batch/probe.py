"""Offline decoder comparison on SHA-checked rows from the original capture."""

from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter_ns

from cliste.codecs.text import utf8_vectors
import torch
from sophia.cognition.experience import (
    Experience,
    WIDTH,
    _byte_codebook,
    _read_retained_text,
)
from sophia.cognition.tensors import content_digest


@lru_cache(maxsize=1)
def tables() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    codec = _byte_codebook()
    positions = codec.positions(torch.arange(WIDTH // 64)).conj_physical()
    codes = codec.prototypes
    return positions, codes.conj_physical().T, torch.view_as_real(codes).flatten(1).T


@torch.no_grad()
def candidate(material: torch.Tensor, mode: str, size: int) -> str:
    codec = _byte_codebook()
    pos, complex_codes, real_codes = tables()
    chunks = []
    for block in material.split(size):
        assert torch.isfinite(block).all()
        probes = block[:, None, :] * pos
        if mode == "real":
            scores = torch.view_as_real(probes).flatten(2) @ real_codes
        else:
            scores = (probes @ complex_codes).real
        for ids in scores.argmax(-1).tolist():
            word = "".join(codec.alphabet[i] for i in ids[: ids.index(codec.end_id)])
            chunks.append(word.encode("latin1").decode("utf-8"))
    return "".join(chunks)


def main() -> None:
    source = Path(__file__).resolve().parents[2] / "run-02" / "live.jsonl"
    with source.open() as stream:
        (record,) = (
            r
            for r in map(json.loads, stream)
            if r["stage"] == "admitted"
            and r["event"]["content"]["body_id"] == "mira-sim-stationary"
        )
    expected = Experience.from_wire_text(json.dumps(record["event"])).split_material()[
        0
    ]
    rows = utf8_vectors(expected, dim=WIDTH)
    assert content_digest(rows) == record["receipt"]["material_members_digest"]
    print(
        json.dumps(
            dict(
                torch=torch.__version__,
                threads=torch.get_num_threads(),
                device=str(rows.device),
                dtype=str(rows.dtype),
                shape=list(rows.shape),
            )
        )
    )
    modes = [("original", 1), ("complex", 1), ("complex", 8), ("real", 8), ("real", 16)]
    for order in (modes, modes[::-1]):
        for mode, size in order:
            start = perf_counter_ns()
            recovered = (
                _read_retained_text(rows)
                if mode == "original"
                else candidate(rows, mode, size)
            )
            ms = (perf_counter_ns() - start) / 1e6
            assert recovered == expected
            print(
                json.dumps(dict(mode=mode, block=size, ms=ms, exact=True)), flush=True
            )


if __name__ == "__main__":
    main()
