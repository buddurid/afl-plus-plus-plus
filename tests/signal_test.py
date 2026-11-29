"""Pin the no-signal invariant: a target that returns nothing must raise.

This test exists because of a real campaign. FUZZ_TARGET_CMD was assembled
without the "@@" placeholder, so every input was piped to a stdin that a
libFuzzer-style harness never reads. afl-showmap timed out at 5s apiece and
returned empty maps; afl-cmin kept 0 of 3,197 inputs and said so in a log
line that read like a result. Nothing raised. The agent spent three cycles
of thirteen minutes each measuring nothing, never reached its first LLM
call, and the campaign reported zeroes for an hour.

The fix that matters is not the placeholder -- it is that no-signal is now
an error. These assertions are what keep it one.

Run: python -m agent.tests.signal_test
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agent.core.edges import SIGNAL_SAMPLE, NoSignalError, assert_signal


def _expect_raise(maps: list[frozenset[int]], why: str) -> None:
    try:
        assert_signal(maps)
    except NoSignalError:
        return
    raise AssertionError(f"assert_signal accepted {why}")


def main() -> int:
    n = SIGNAL_SAMPLE

    # Under the sample size nothing is judged: a handful of genuinely broken
    # inputs at the start of a corpus is normal and must not abort a run.
    assert_signal([frozenset()] * (n - 1))
    print(f"  below the {n}-input sample: no judgement OK")

    # Every map empty -- the input never reached the target.
    _expect_raise([frozenset()] * n, "an all-empty batch")
    print("  all-empty batch rejected OK")

    # Every map identical and non-empty -- the target ran but never saw the
    # input, so it reports its startup path for everything. This is the one
    # that hides best: the numbers look like real coverage.
    _expect_raise([frozenset({1, 2, 3})] * n, "an all-identical batch")
    print("  all-identical batch rejected OK")

    # One input that differs is enough to prove the target reads its input.
    varied = [frozenset({1, 2, 3})] * (n - 1) + [frozenset({1, 2, 3, 4})]
    assert_signal(varied)
    print("  one differing map is enough to pass OK")

    # A batch where most inputs fail but some carry coverage is ordinary.
    mixed = [frozenset()] * (n - 2) + [frozenset({7}), frozenset({8, 9})]
    assert_signal(mixed)
    print("  mostly-empty batch with real finds accepted OK")

    # The message has to name the cause, not just the symptom: the whole
    # point is that the next person does not have to bisect a campaign.
    try:
        assert_signal([frozenset()] * n)
    except NoSignalError as exc:
        text = str(exc)
        assert "FUZZ_TARGET_CMD" in text, "message must name the setting"
        assert "@@" in text, "message must name the placeholder"
        print("  failure message names FUZZ_TARGET_CMD and '@@' OK")

    print("\nSIGNAL TEST PASSED — a target that returns nothing raises")
    return 0


if __name__ == "__main__":
    sys.exit(main())
