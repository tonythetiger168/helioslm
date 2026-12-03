"""Procedural SWE-style training tasks (harness SFT, E4B round 2).

The 20 ``swe_bench`` tasks are the evaluation set and are never used for
training. The 2026-12-03 E4B harness LoRA scored 0.15 on them (stock
E4B-it: 0.60): trained only on one-line shell tasks, it edited Python
with long ``sed`` one-liners that broke the code, and said DONE without
running anything. This module builds *new* small-repository bug-fix tasks
in the same envelope (``swe_bench._as_term_task`` wording, the
``term_bench`` bash protocol) whose scripted trajectories show the
behaviour the evaluation rewards:

    look (ls / cat) -> run the visible test -> rewrite the whole file with
    a heredoc -> run the visible test again -> try the issue's example
    with ``python3 -c`` -> DONE

Families are deliberately different topics from the 20 evaluation tasks
(no slugify, pagination, config defaults, LRU, dates, CSV, median,
retries, merge, versions, word count, mutable defaults, binary search,
durations, overdraft, chunks, roman numerals, flatten, leap years or env
booleans). Every task is checked before it is returned: the buggy repo
fails its hidden test, the scripted trajectory runs in a real sandbox
(expected non-zero exits are marked ``allow_fail``), and afterwards the
visible and hidden tests both pass. Tests are never edited.

No model, network, upstream benchmark text or teacher API is involved.
"""
import random
import shutil
import tempfile
from pathlib import Path

from helioslm_v5.eval import swe_bench as sb
from helioslm_v5.eval import term_bench as tb
from helioslm_v5.eval import term_bench_gen as tg

GEN_PREFIX = "gen/swe-"
_PRELUDE = "import sys\nsys.path.insert(0, '.')\n"


def _test(body):
    return _PRELUDE + body.strip() + "\nprint('ok')\n"


def _ident(rng):
    w = tg._pseudo(rng) if rng.random() < 0.5 else tg._pick(rng, tg._STEMS)
    return "".join(c for c in w if c.isalnum()).lower() or "mod"


# ---------------------------------------------------------------- families
# (rng) -> dict(fn, buggy, fixed, issue, visible, hidden, probe)
# ``probe`` is a python expression (using fn) printed after the fix.

def _f_inclusive_total(rng):
    fn = rng.choice(["total_upto", "sum_to", "add_through", "series_total"])
    n = rng.randint(4, 9)
    want = n * (n + 1) // 2
    body = "def {fn}(n):\n    \"\"\"Sum of 1..n inclusive.\"\"\"\n    s = 0\n    for i in range(1, {stop}):\n        s += i\n    return s\n"
    return dict(fn=fn, buggy=body.format(fn=fn, stop="n"),
                fixed=body.format(fn=fn, stop="n + 1"),
                issue=f"{fn}({n}) returns {want - n} but should return {want}: "
                      f"the sum must include n itself.",
                visible=f"assert {fn}(0) == 0\n",
                hidden=f"assert {fn}({n}) == {want}\nassert {fn}(1) == 1\n",
                probe=f"{fn}({n})")


def _f_threshold(rng):
    fn = rng.choice(["is_eligible", "can_vote", "passes", "qualifies"])
    lim = rng.choice([18, 21, 50, 60, 65, 70])
    body = ("LIMIT = {lim}\n\n\ndef {fn}(value):\n"
            "    \"\"\"True when value is at least LIMIT.\"\"\"\n"
            "    return value {op} LIMIT\n")
    return dict(fn=fn, buggy=body.format(lim=lim, fn=fn, op=">"),
                fixed=body.format(lim=lim, fn=fn, op=">="),
                issue=f"{fn}({lim}) returns False, but a value equal to the "
                      f"limit ({lim}) must count: 'at least {lim}'.",
                visible=f"assert {fn}({lim + 5})\nassert not {fn}({lim - 5})\n",
                hidden=f"assert {fn}({lim})\nassert not {fn}({lim - 1})\n",
                probe=f"{fn}({lim})")


def _f_case_lookup(rng):
    fn = rng.choice(["find_user", "lookup", "get_member", "find_name"])
    names = rng.sample(tg._NAMES, 3)
    body = ("def {fn}(names, wanted):\n"
            "    \"\"\"Index of wanted in names, ignoring case; -1 if absent.\"\"\"\n"
            "    for i, n in enumerate(names):\n"
            "        if {cond}:\n            return i\n    return -1\n")
    lst = repr([n.capitalize() for n in names])
    return dict(fn=fn, buggy=body.format(fn=fn, cond="n == wanted"),
                fixed=body.format(fn=fn, cond="n.lower() == wanted.lower()"),
                issue=f"{fn}({lst}, '{names[1]}') returns -1; the lookup must "
                      f"ignore case and return 1.",
                visible=f"assert {fn}({lst}, '{names[0].capitalize()}') == 0\n",
                hidden=f"assert {fn}({lst}, '{names[1]}') == 1\n"
                       f"assert {fn}({lst}, '{names[2].upper()}') == 2\n"
                       f"assert {fn}({lst}, 'zzz') == -1\n",
                probe=f"{fn}({lst}, '{names[1]}')")


def _f_tags_strip(rng):
    fn = rng.choice(["parse_tags", "split_labels", "tag_list", "parse_keywords"])
    a, b, c = rng.sample(tg._WORDS, 3)
    body = ("def {fn}(text):\n"
            "    \"\"\"Comma-separated tags, stripped, empty ones dropped.\"\"\"\n"
            "    return {expr}\n")
    return dict(fn=fn, buggy=body.format(fn=fn, expr="text.split(',')"),
                fixed=body.format(fn=fn, expr="[t.strip() for t in text.split(',') if t.strip()]"),
                issue=f"{fn}('{a}, {b} ,,{c}') returns ['{a}', ' {b} ', '', '{c}']; "
                      f"tags must be stripped and empty ones dropped.",
                visible=f"assert {fn}('{a},{b}') == ['{a}', '{b}']\n",
                hidden=f"assert {fn}('{a}, {b} ,,{c}') == ['{a}', '{b}', '{c}']\n"
                       f"assert {fn}('') == []\n",
                probe=f"{fn}('{a}, {b} ,,{c}')")


def _f_mean_empty(rng):
    fn = rng.choice(["mean", "average", "avg_score", "mean_value"])
    body = ("def {fn}(values):\n"
            "    \"\"\"Arithmetic mean; 0.0 for an empty list.\"\"\"\n"
            "{guard}    return sum(values) / len(values)\n")
    xs = [rng.randint(1, 9) for _ in range(rng.randint(2, 4))]
    return dict(fn=fn, buggy=body.format(fn=fn, guard=""),
                fixed=body.format(fn=fn, guard="    if not values:\n        return 0.0\n"),
                issue=f"{fn}([]) raises ZeroDivisionError; it must return 0.0.",
                visible=f"assert {fn}({xs}) == {sum(xs) / len(xs)!r}\n",
                hidden=f"assert {fn}([]) == 0.0\nassert {fn}({xs}) == {sum(xs) / len(xs)!r}\n",
                probe=f"{fn}([])")


def _f_clamp(rng):
    fn = rng.choice(["clamp", "bound", "limit_to", "squeeze"])
    lo, hi = rng.randint(0, 5), rng.randint(10, 20)
    body = ("def {fn}(x, lo, hi):\n"
            "    \"\"\"x limited to the range [lo, hi].\"\"\"\n"
            "    return {expr}\n")
    return dict(fn=fn, buggy=body.format(fn=fn, expr="min(lo, max(x, hi)) if x > hi else max(lo, x)"),
                fixed=body.format(fn=fn, expr="max(lo, min(x, hi))"),
                issue=f"{fn}({hi + 7}, {lo}, {hi}) returns {lo}; values above hi "
                      f"must become hi ({hi}) and values below lo must become lo.",
                visible=f"assert {fn}({lo}, {lo}, {hi}) == {lo}\n",
                hidden=f"assert {fn}({hi + 7}, {lo}, {hi}) == {hi}\n"
                       f"assert {fn}({lo - 3}, {lo}, {hi}) == {lo}\n"
                       f"assert {fn}({(lo + hi) // 2}, {lo}, {hi}) == {(lo + hi) // 2}\n",
                probe=f"{fn}({hi + 7}, {lo}, {hi})")


def _f_percent(rng):
    fn = rng.choice(["percent", "share", "ratio_pct", "pct"])
    part, total = rng.randint(1, 8), rng.choice([3, 7, 9, 11])
    want = round(100 * part / total, 1)
    body = ("def {fn}(part, total):\n"
            "    \"\"\"part as a percentage of total, rounded to 1 decimal.\"\"\"\n"
            "    return {expr}\n")
    return dict(fn=fn, buggy=body.format(fn=fn, expr="100 * part // total"),
                fixed=body.format(fn=fn, expr="round(100 * part / total, 1)"),
                issue=f"{fn}({part}, {total}) returns {100 * part // total} but should "
                      f"return {want} (one decimal place, not integer division).",
                visible=f"assert {fn}(1, 2) == 50\n",
                hidden=f"assert {fn}({part}, {total}) == {want}\nassert {fn}(1, 4) == 25.0\n",
                probe=f"{fn}({part}, {total})")


def _f_vowels(rng):
    fn = rng.choice(["count_vowels", "vowel_count", "n_vowels"])
    w = rng.choice(["Apple", "Orange", "IGLOO", "Umbrella", "Echo"])
    want = sum(ch in "aeiou" for ch in w.lower())
    body = ("def {fn}(text):\n"
            "    \"\"\"Number of vowels (a e i o u), any case.\"\"\"\n"
            "    return sum(1 for ch in {src} if ch in 'aeiou')\n")
    return dict(fn=fn, buggy=body.format(fn=fn, src="text"),
                fixed=body.format(fn=fn, src="text.lower()"),
                issue=f"{fn}('{w}') returns {sum(ch in 'aeiou' for ch in w)} but "
                      f"should return {want}: upper-case vowels count too.",
                visible=f"assert {fn}('xyz') == 0\nassert {fn}('banana') == 3\n",
                hidden=f"assert {fn}('{w}') == {want}\nassert {fn}('AEIOU') == 5\n",
                probe=f"{fn}('{w}')")


def _f_last_n(rng):
    fn = rng.choice(["last_n", "tail_items", "latest", "take_last"])
    body = ("def {fn}(items, n):\n"
            "    \"\"\"The last n items (an empty list when n is 0).\"\"\"\n"
            "    return {expr}\n")
    xs = list(range(1, rng.randint(4, 7)))
    return dict(fn=fn, buggy=body.format(fn=fn, expr="items[-n:]"),
                fixed=body.format(fn=fn, expr="items[-n:] if n > 0 else []"),
                issue=f"{fn}({xs}, 0) returns the whole list; with n=0 it must "
                      f"return [].",
                visible=f"assert {fn}({xs}, 2) == {xs[-2:]}\n",
                hidden=f"assert {fn}({xs}, 0) == []\nassert {fn}({xs}, 1) == {xs[-1:]}\n",
                probe=f"{fn}({xs}, 0)")


def _f_initials(rng):
    fn = rng.choice(["initials", "monogram", "short_name"])
    a, b = (n.lower() for n in rng.sample(tg._NAMES, 2))
    body = ("def {fn}(full_name):\n"
            "    \"\"\"Upper-case initials of each word, e.g. 'AB'.\"\"\"\n"
            "    return ''.join({expr} for w in full_name.split())\n")
    return dict(fn=fn, buggy=body.format(fn=fn, expr="w[0]"),
                fixed=body.format(fn=fn, expr="w[0].upper()"),
                issue=f"{fn}('{a} {b}') returns '{a[0]}{b[0]}' but initials must "
                      f"be upper case: '{(a[0] + b[0]).upper()}'.",
                visible=f"assert {fn}('') == ''\n",
                hidden=f"assert {fn}('{a} {b}') == '{(a[0] + b[0]).upper()}'\n",
                probe=f"{fn}('{a} {b}')")


FAMILIES = {
    "inclusive_total": _f_inclusive_total,
    "threshold": _f_threshold,
    "case_lookup": _f_case_lookup,
    "tags_strip": _f_tags_strip,
    "mean_empty": _f_mean_empty,
    "clamp": _f_clamp,
    "percent": _f_percent,
    "vowels": _f_vowels,
    "last_n": _f_last_n,
    "initials": _f_initials,
}


def _verify_fn(visible, hidden):
    def verify(root):
        with tempfile.TemporaryDirectory(prefix="swegen_v_") as td:
            work = Path(td) / "w"
            shutil.copytree(root, work, ignore=shutil.ignore_patterns("__pycache__"))
            for rel, src in visible.items():          # restore visible tests
                (work / rel).write_text(src, encoding="utf-8")
            (work / sb.HIDDEN_NAME).write_text(hidden, encoding="utf-8")
            for rel in list(visible) + [sb.HIDDEN_NAME]:
                code, out = tb.run_command(f"python3 {rel}", work)
                if code != 0:
                    return False, f"{rel}: {out[-200:]}"
        return True, "visible + hidden tests pass"
    return verify


# A whole-file rewrite must change the file's size: CPython trusts a cached
# .pyc whose recorded source mtime (whole seconds) and size both match, so a
# same-size rewrite within the second the test first ran would test the old
# code. _build rejects such pairs (see generate()).


def _heredoc(rel, text):
    tag = "EOF"
    return f"cat > {rel} <<'{tag}'\n{text.rstrip()}\n{tag}"


def _build(rng, fam):
    spec = FAMILIES[fam](rng)
    if rng.random() < 0.5:
        # Half the tasks ship a visible test that already reproduces the
        # issue, so the trajectory shows: test fails -> rewrite -> passes.
        spec["visible"] += spec["hidden"].splitlines()[0] + "\n"
    pkg = _ident(rng) if rng.random() < 0.5 else ""
    mod = _ident(rng)
    rel = f"{pkg}/{mod}.py" if pkg else f"{mod}.py"
    imp = f"{pkg}.{mod}" if pkg else mod
    test_rel = f"tests/test_{mod}.py"
    files = {rel: spec["buggy"], test_rel: _test(f"from {imp} import {spec['fn']}\n" + spec["visible"])}
    if pkg:
        files[f"{pkg}/__init__.py"] = ""
    hidden = _test(f"from {imp} import {spec['fn']}\n" + spec["hidden"])
    listing = ", ".join(sorted(files))
    ins = (f"You are in a Python repository ({listing}). Issue: {spec['issue']} "
           f"Fix the code so the issue is resolved. Visible tests: "
           f"`python3 {test_rel}`. Hidden tests will also be run; do not edit "
           f"the tests.")
    steps = []
    steps.append(rng.choice(["ls", f"ls {pkg or '.'} tests", "ls -R"]))
    steps.append(f"cat {rel}")
    if rng.random() < 0.5:
        steps.append(f"cat {test_rel}")
    steps.append(f"python3 {test_rel}")
    steps.append(_heredoc(rel, spec["fixed"]))
    steps.append(f"python3 {test_rel}")
    steps.append(f"python3 -c \"from {imp} import {spec['fn']}; print({spec['probe']})\"")
    return ins, files, steps, {test_rel: files[test_rel]}, hidden


def generate(n, seed=20261203, families=None):
    """Return (tasks, report): ``n`` checked SWE-style tasks in the
    ``term_bench`` schema (instruction/files/solution/verify, plus
    ``allow_fail`` for the steps that exit non-zero by design)."""
    rng = random.Random(seed)
    names = sorted(families or FAMILIES)
    eval_instr = {t["instruction"].strip() for t in sb.load_tasks()}
    seen = set(eval_instr)
    tasks, report = [], {"rejected_duplicate": 0, "rejected_check": 0,
                         "per_family": {f: 0 for f in names}}
    prev = tg._NAME_MODE["v"]
    tg._NAME_MODE["v"] = 2
    try:
        attempts = 0
        while len(tasks) < n:
            attempts += 1
            if attempts > n * 20:
                raise tb.TermBenchError("swe_gen could not reach n tasks")
            fam = names[attempts % len(names)]
            ins, files, steps, visible, hidden = _build(rng, fam)
            if ins.strip() in seen:
                report["rejected_duplicate"] += 1
                continue
            verify = _verify_fn(visible, hidden)
            with tempfile.TemporaryDirectory(prefix="swegen_c_") as td:
                root = Path(td)
                tb.seed_sandbox({"files": files}, root)
                bug_ok, _ = verify(root)            # the bug must be real
                codes = [tb.run_command(s, root)[0] for s in steps]
                fixed_ok, detail = verify(root)
            edit_i = next(i for i, s in enumerate(steps) if s.startswith("cat > "))
            allow = [i for i, c in enumerate(codes) if c != 0]
            if bug_ok or not fixed_ok or any(i >= edit_i for i in allow):
                report["rejected_check"] += 1
                report.setdefault("check_failures", []).append(
                    f"{fam}: bug_ok={bug_ok} fixed_ok={fixed_ok} {detail}"[:200])
                continue
            tid = f"{GEN_PREFIX}{fam}-{len(tasks):05d}"
            task = tb._new_task(tid, ins, files, steps, "", "easy", "repair",
                                verify=verify)
            task["gen_family"] = "swe_" + fam
            if allow:
                task["allow_fail"] = allow
            seen.add(ins.strip())
            tasks.append(task)
            report["per_family"][fam] += 1
    finally:
        tg._NAME_MODE["v"] = prev
    report["n"] = len(tasks)
    return tasks, report
