"""Test helpers that read 6502 coverage data through coverage.py and the jennings plugin."""

import coverage


def load_coverage(directory, data_file):
    """A loaded ``coverage.Coverage`` of ``data_file``, configured by an rc file written in
    ``directory`` that enables the jennings plugin and branch coverage."""
    rc = directory / "rc"
    rc.write_text("[run]\nplugins = jennings.coverage.plugin\nbranch = True\n")
    c = coverage.Coverage(data_file=str(data_file), config_file=str(rc))
    c.load()
    return c
