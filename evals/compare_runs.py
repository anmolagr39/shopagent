"""Before/after view for Phase 2.   python -m evals.compare_runs before/results.jsonl after/results.jsonl"""
import json
import sys


def load(path):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in (json.loads(l) for l in f if l.strip())}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__)
        return 2
    a, b = load(argv[0]), load(argv[1])
    mark = lambda r: {True: "PASS", False: "FAIL", None: "REVIEW"}[r["passed"]]
    print(f"{'id':4} {'before':7} {'after':7} {'steps':>9} {'tokens':>15}")
    fixed = broke = 0
    for qid in sorted(set(a) & set(b)):
        x, y = a[qid], b[qid]
        flag = ""
        if x["passed"] is False and y["passed"] is True:
            fixed, flag = fixed + 1, "  <- fixed"
        if x["passed"] is True and y["passed"] is False:
            broke, flag = broke + 1, "  <- REGRESSION"
        print(f"{qid:4} {mark(x):7} {mark(y):7} {x['steps']:>4}->{y['steps']:<4} {x['tokens']:>6}->{y['tokens']:<7}{flag}")
    ta, tb = sum(r["tokens"] for r in a.values()), sum(r["tokens"] for r in b.values())
    print(f"\nfixed {fixed}, regressions {broke}; total tokens {ta} -> {tb} ({(tb - ta) / max(ta, 1):+.0%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
