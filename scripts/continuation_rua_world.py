"""Check the sealed feedback run against the publisher's original non-robot dynamics."""

import argparse
import sys
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    from scripts import check_rua_world
    from scripts.continuation_rua import RUN, batch, rua, sources

    # Keep the original checker and all source hashes in the evaluation manifest unchanged.
    argv = ["check_rua_world", "--root", str(RUN), "--workers", str(args.workers)]
    with (
        patch.object(rua, "sources", sources),
        patch.object(batch, "sources", sources),
        patch.object(sys, "argv", argv),
    ):
        rua.locked(RUN)
        check_rua_world.main()


if __name__ == "__main__":
    main()
