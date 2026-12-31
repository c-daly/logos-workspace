"""Count row operations in an offline three-turn Sophia conversation fixture."""

from collections import Counter
import json
import sys
from time import perf_counter_ns
from typing import Any
from unittest.mock import patch

from cliste.codecs.text import SequenceCodebook
import torch
from sophia.cognition import experience
from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.ingestion.conversation_delivery import ConversationDeliveryCoordinator
from test_continuing_memory import JournalDouble, coordinator
from test_conversation_recollection import speech


def main() -> None:
    counts: Counter[str] = Counter()
    encode, decode = SequenceCodebook.encode, SequenceCodebook.decode
    strict = experience.read_utf8
    reading = False

    def read(rows: torch.Tensor) -> str:
        nonlocal reading
        counts["strict_reads"] += 1
        reading = True
        try:
            return strict(rows)
        finally:
            reading = False

    def encode_row(self: SequenceCodebook, text: str) -> torch.Tensor:
        counts["verification_rows" if reading else "write_rows"] += 1
        return encode(self, text)

    def decode_row(self: SequenceCodebook, row: torch.Tensor) -> dict[str, Any]:
        counts["decoded_rows"] += 1
        return decode(self, row)

    original = "Bronze ledger rests in Tokay"
    messages = [speech(1, original), speech(2, "Bronze ledger"), speech(3, "Thatch")]
    memory = ContinuingMemory(JournalDouble(), "test-life")
    intake = ConversationDeliveryCoordinator(coordinator(memory), None)
    try:
        with (
            patch.object(SequenceCodebook, "encode", encode_row),
            patch.object(SequenceCodebook, "decode", decode_row),
            patch.object(experience, "read_utf8", read),
        ):
            for index, message in enumerate(messages, 1):
                counts.clear()
                start = perf_counter_ns()
                result = intake.process_message(message)
                wall = (perf_counter_ns() - start) / 1e6
                assert result.recollection is not None
                quotes = [item["text"] for item in result.recollection["evidence"]]
                assert quotes == ([original] if index == 2 else [])
                print(
                    json.dumps(
                        dict(
                            revision=sys.argv[1],
                            turn=index,
                            wall=wall,
                            counts=counts,
                            quotes=quotes,
                            material=result.receipt.material_members_digest,
                            cues=result.receipt.cue_members_digest,
                        )
                    )
                )
    finally:
        memory.close()


if __name__ == "__main__":
    main()
