"""Command line interface for JSON and JSON Lines inputs."""

import argparse, json, sys
from . import classify, example, propose_directions, direction_features, __version__


def main():
    p = argparse.ArgumentParser(
        description="Check a Newtonian triple or propose planar velocity directions"
    )
    p.add_argument("--version", action="version", version=__version__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("case", nargs="?", help="JSON file, or - for stdin")
    g.add_argument("--example", type=int, choices=[0, 48, -48, 192])
    p.add_argument("--mode", choices=["research", "analytic"], default="research")
    p.add_argument("--precision", type=int, default=384)
    p.add_argument(
        "--refine",
        action="store_true",
        help="try the slower radical-sign barrier on unresolved inputs",
    )
    p.add_argument("--jsonl", action="store_true", help="one JSON object per line")
    p.add_argument(
        "--directions",
        action="store_true",
        help="propose two planar trials instead of classifying",
    )
    p.add_argument(
        "--target-zero",
        action="store_true",
        help="rescale trials to the fitted zero surface",
    )
    a = p.parse_args()
    if a.target_zero and not a.directions:
        p.error("--target-zero requires --directions")
    if a.refine and a.directions:
        p.error("--refine applies only to classification")
    if a.jsonl and a.example is not None:
        p.error("--jsonl requires a file or stdin")

    def emit(d):
        if (
            not isinstance(d, dict)
            or not {"masses", "positions", "velocities"} <= set(d)
            or set(d) - {"masses", "positions", "velocities", "G"}
        ):
            raise ValueError("Expected masses, positions, velocities and optional G")
        if a.directions:
            out = dict(
                features=direction_features(**d),
                trials=[
                    t.to_dict()
                    for t in propose_directions(**d, target_zero=a.target_zero)
                ],
            )
        else:
            out = classify(
                **d, mode=a.mode, precision=a.precision, refine=a.refine
            ).to_dict()
        print(json.dumps(out, indent=None if a.jsonl else 2, allow_nan=False))

    n = None
    try:
        if a.example is not None:
            emit(example(a.example))
            return
        from contextlib import nullcontext

        with (
            nullcontext(sys.stdin)
            if a.case == "-"
            else open(a.case, encoding="utf-8-sig")
        ) as stream:
            if a.jsonl:
                for n, line in enumerate(stream, 1):
                    if line.strip():
                        emit(json.loads(line, parse_float=str))
            else:
                emit(json.load(stream, parse_float=str))
    except (TypeError, ValueError, ArithmeticError, OSError) as exc:
        p.error((f"Line {n}: " if n else "") + str(exc))


if __name__ == "__main__":
    main()
