"""Audit two saved evaluations offline. Schema: docs/EVAL_COMPARISON.md.

Exit 0: comparable declarations/coverage; 1: not comparable; 2: malformed input.
No model execution, API calls or inferred settings. Fixture scores are suppressed.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from helioslm_v5.eval.eval_comparison import audit_comparison  # noqa: E402


def _reject_constant(value):
    raise ValueError("nonfinite JSON constant: " + value)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key: " + key)
        result[key] = value
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--vary", action="append", default=[])
    parser.add_argument("--comparison-kind", choices=["equal_budget", "recommended_config"],
                        default="equal_budget")
    parser.add_argument("--out", help="Optional report path; defaults to stdout")
    args = parser.parse_args(argv)
    try:
        inputs = [Path(p).resolve() for p in (args.baseline, args.candidate)]
        if args.out:
            output = Path(args.out).resolve()
            if output in inputs or (output.exists() and any(output.samefile(p) for p in inputs)):
                raise ValueError("output must not overwrite an input")
        payloads = [p.read_bytes() for p in inputs]
        runs = [json.loads(data.decode("utf-8"), parse_constant=_reject_constant,
                           object_pairs_hook=_unique_object) for data in payloads]
        report = audit_comparison(*runs, varying=args.vary, comparison_kind=args.comparison_kind)
        report["input_sha256"] = {
            name: hashlib.sha256(data).hexdigest()
            for name, data in zip(("baseline", "candidate"), payloads)
        }
        rendered = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        if args.out:
            output.write_text(rendered, encoding="utf-8")
        else:
            print(rendered, end="")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0 if report["status"] == "comparable" else 1


if __name__ == "__main__":
    sys.exit(main())
