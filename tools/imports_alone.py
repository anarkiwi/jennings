"""imports_alone.py PACKAGE FORBIDDEN...: import every module of an installed PACKAGE but its
``__main__`` and fail if any FORBIDDEN package is installed or was imported."""

import importlib
import importlib.util
import pkgutil
import sys


def main(argv=None):
    package, *forbidden = sys.argv[1:] if argv is None else argv
    present = [name for name in forbidden if importlib.util.find_spec(name) is not None]
    if present:
        print("installed beside %s: %s" % (package, ", ".join(present)))
        return 1
    root = importlib.import_module(package)
    names = [package] + [
        m.name
        for m in pkgutil.walk_packages(root.__path__, package + ".")
        if m.name.rsplit(".", 1)[-1] != "__main__"
    ]
    for name in names:
        importlib.import_module(name)
    leaked = sorted({m.split(".")[0] for m in sys.modules} & set(forbidden))
    if leaked:
        print("%s imports %s" % (package, ", ".join(leaked)))
        return 1
    print("%d modules of %s import without %s" % (len(names), package, ", ".join(forbidden)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
