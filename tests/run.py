"""Select ordinary feedback or the expensive independent checks.

Normal unittest discovery still runs every check, including extended ones.
"""

import argparse
from pathlib import Path
import unittest


def cases(suite):
    """Flatten a discovered suite without changing test identities."""
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from cases(item)
        else:
            yield item


def is_extended(test):
    """Read the explicit marker; doctests and import failures stay in fast."""
    return bool(getattr(getattr(test, test._testMethodName, None), "extended", False))


def main():
    """Run one disjoint tier or the full suite using the standard runner."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tier", choices=("fast","extended","full"), nargs="?", default="full")
    parser.add_argument("--count", action="store_true", help="Count selected tests without running them")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    discovered = unittest.defaultTestLoader.discover(str(root/"tests"),top_level_dir=str(root))
    selected = unittest.TestSuite(test for test in cases(discovered)
                                  if args.tier=="full" or is_extended(test)==(args.tier=="extended"))
    print(f"{args.tier}: {selected.countTestCases()} tests",flush=True)
    if args.count:
        return 0
    return int(not unittest.TextTestRunner(verbosity=2 if args.verbose else 1).run(selected).wasSuccessful())


if __name__ == "__main__":
    raise SystemExit(main())
