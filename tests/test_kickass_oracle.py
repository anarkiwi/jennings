"""jennings.kickass differentially against the real KickAss.jar (skipped unless ``KICKASS_JAR``
names it)."""

import os
import sys
from pathlib import Path

import pytest

from kickass_cases import SOURCES

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import kickass_oracle  # noqa: E402  pylint: disable=wrong-import-position

pytestmark = pytest.mark.skipif("KICKASS_JAR" not in os.environ, reason="KICKASS_JAR is not set")


def test_recorded_cases_are_current(tmp_path):
    results = kickass_oracle.references(list(SOURCES.values()), work=tmp_path)
    assert dict(zip(SOURCES, results)) == kickass_oracle.recorded()


@pytest.mark.parametrize("seed", range(4))
def test_fuzz(seed, tmp_path):
    sources = list(kickass_oracle.programs(seed, 200))
    assert not kickass_oracle.compare(sources, work=tmp_path)


@pytest.mark.parametrize(
    "want, got, expected",
    [
        (["00", {}, []], ["01", {}, []], "prg: 00, jennings 01"),
        (["00", {"a": 1}, []], ["00", {}, []], "labels: {'a': 1}, jennings {}"),
        (["00", {}, ["1"]], ["00", {}, ["2"]], "printed: ['1'], jennings ['2']"),
        ("no", ["00", {}, []], "kickass: no, jennings: assembles"),
        (["00", {}, []], "no", "kickass: assembles, jennings: no"),
        ("one", "other", None),
        (["00", {"c": 1}, []], ["00", {}, []], None),
    ],
)
def test_difference(want, got, expected):
    assert kickass_oracle.difference(".const c = late", want, got) == expected
