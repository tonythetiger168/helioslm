"""Procedural term_bench-style training tasks (harness SFT, T2 path 1).

The 50 hand-written ``term_bench`` tasks are the evaluation set. Training
on their scripted solutions only teaches the model to recall those 50
tasks (2026-12-01 clean run: 0/10 on held-out tasks). This module builds
many *new* tasks of the same shape: parameterised families with random
file names, field names, values and instruction wording, each with a
scripted solution and an exact expected final state computed by a Python
golden model.

Every generated task is checked twice before it is returned: the scripted
solution is run in a real sandbox (``term_bench.run_command``) and the
resulting files must equal the Python golden; and the task must not repeat
an evaluation task (same instruction, or same seed files + solution).
Tasks use the ``term_bench`` dict schema, so ``render_prompt`` and the
harness SFT builder treat them exactly like the evaluation tasks.

No model, network, upstream benchmark text or teacher API is involved.
"""
import json
import random
import tempfile
from pathlib import Path

try:
    from . import term_bench as tb
except ImportError:  # pragma: no cover - script use
    import term_bench as tb

GEN_PREFIX = "gen/"

_WORDS = ["alpha", "beta", "gamma", "delta", "omega", "kappa", "sigma",
          "lambda", "theta", "zeta", "orion", "vega", "lyra", "nova",
          "atlas", "ember", "fjord", "grove", "harbor", "iris", "juniper",
          "kestrel", "lotus", "maple", "nectar", "onyx", "pebble", "quartz",
          "raven", "sable", "tundra", "umber", "violet", "willow", "yarrow"]
_NAMES = ["ana", "bo", "chen", "dara", "eli", "fatima", "goro", "hana",
          "ivan", "jun", "kofi", "lena", "mateo", "nia", "oskar", "priya",
          "quinn", "rui", "sven", "tala", "uma", "vik", "wen", "xiu", "yara"]
_LEVELS = ["INFO", "WARN", "ERROR", "DEBUG"]
_MSGS = ["disk full", "timeout", "oom", "slow io", "retry", "ok", "boot",
         "conn reset", "cache miss", "auth failed", "rate limited", "done"]
_EXTS = ["txt", "log", "md", "csv", "cfg", "json", "ini", "dat"]


def _pick(rng, seq, k=1):
    return rng.sample(seq, k) if k > 1 else rng.choice(seq)


# v2 names: the 2026-12-02 run showed the model reusing the small _WORDS
# pool (lyra, harbor, quartz ...) on evaluation tasks instead of copying
# the names given in the instruction. v2 draws file and directory names
# from a much larger space (realistic stems + random pseudo-words) so the
# only way to get a name right is to read it from the task.
_STEMS = ["app", "server", "access", "error", "events", "audit", "notes",
          "report", "sales", "users", "orders", "inventory", "metrics",
          "config", "settings", "deploy", "backup", "jobs", "hosts", "data",
          "summary", "results", "contacts", "people", "records", "items",
          "build", "worker", "api", "web", "db", "cache", "queue", "billing"]
_SYL_ON = "b c d f g h j k l m n p r s t v w z br ch dr gr kl pl st tr".split()
_SYL_NU = "a e i o u ai ea io ou".split()
_SYL_CO = ["", "", "", "n", "r", "s", "l", "x", "m"]
_NAME_MODE = {"v": 1}


def _pseudo(rng):
    return "".join(rng.choice(_SYL_ON) + rng.choice(_SYL_NU) + rng.choice(_SYL_CO)
                   for _ in range(rng.randint(2, 3)))


def _word(rng):
    """A file/directory stem: the small pool in v1, a large space in v2."""
    if _NAME_MODE["v"] < 2:
        return _pick(rng, _WORDS)
    r = rng.random()
    if r < 0.4:
        return _pick(rng, _STEMS)
    if r < 0.6:
        return f"{_pick(rng, _STEMS)}_{_pseudo(rng)}"
    return _pseudo(rng)


def _fname(rng, ext):
    if _NAME_MODE["v"] < 2:
        return f"{_pick(rng, _WORDS)}{rng.randint(1, 99)}.{ext}"
    stem = _word(rng)
    if rng.random() < 0.5:
        stem += rng.choice(["", "_", "-"]) + str(rng.randint(1, 99))
    return f"{stem}.{ext}"


def _phrase(rng, options):
    return rng.choice(options)


def _log_lines(rng, n):
    lines = []
    for i in range(n):
        lvl = _pick(rng, _LEVELS)
        msg = _pick(rng, _MSGS)
        lines.append((f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
                      f"T{rng.randint(0, 23):02d}:{i % 60:02d}:00", lvl, msg))
    return lines


# --------------------------------------------------------------- families
# Each family: (rng) -> (instruction, files, solution:list[str], expected:dict)

def _f_count_level(rng):
    log = _fname(rng, "log")
    out = _fname(rng, "txt")
    lines = _log_lines(rng, rng.randint(6, 30))
    lvl = _pick(rng, _LEVELS)
    n = sum(1 for _, l, _ in lines if l == lvl)
    text = "".join(f"{t} {l} {m}\n" for t, l, m in lines)
    ins = _phrase(rng, [
        f"{log} is a log whose second field is the level. Write the number "
        f"of {lvl} lines to {out} (just the number).",
        f"Count how many lines in {log} have level {lvl} (field 2) and save "
        f"only that count in {out}.",
        f"Put the count of {lvl}-level entries of {log} into {out}. The level "
        f"is the second whitespace-separated field."])
    sol = [f"awk '$2 == \"{lvl}\"' {log} | wc -l > {out}"]
    return ins, {log: text}, sol, {out: f"{n}\n"}


def _f_filter_level_msg(rng):
    log = _fname(rng, "log")
    out = _fname(rng, "log")
    lines = _log_lines(rng, rng.randint(8, 30))
    lvl, msg = _pick(rng, _LEVELS), _pick(rng, _MSGS)
    if not any(l == lvl and m == msg for _, l, m in lines):
        t = lines[0][0]
        lines.insert(rng.randrange(len(lines)), (t, lvl, msg))
    text = "".join(f"{t} {l} {m}\n" for t, l, m in lines)
    keep = "".join(f"{t} {l} {m}\n" for t, l, m in lines
                   if l == lvl and m == msg)
    ins = _phrase(rng, [
        f"Copy only the {lvl} lines of {log} whose message is exactly "
        f"'{msg}' to {out}, keeping their order.",
        f"From {log}, extract the lines with level {lvl} and message "
        f"'{msg}' into {out} in original order."])
    nf = len(msg.split())
    cond = " && ".join(f'${3 + i} == "{w}"' for i, w in enumerate(msg.split()))
    sol = [f"awk '$2 == \"{lvl}\" && NF == {2 + nf} && {cond}' {log} > {out}"]
    return ins, {log: text}, sol, {out: keep}


def _csv_rows(rng, n, cols):
    return [[_pick(rng, _NAMES)] + [str(rng.randint(0, 500)) for _ in cols[1:]]
            for _ in range(n)]


def _f_csv_sum(rng):
    cols = ["name"] + rng.sample(["qty", "price", "score", "hours", "units",
                                  "points", "visits"], rng.randint(2, 4))
    csv = _fname(rng, "csv")
    out = _fname(rng, "txt")
    rows = _csv_rows(rng, rng.randint(3, 15), cols)
    ci = rng.randrange(1, len(cols))
    total = sum(int(r[ci]) for r in rows)
    text = ",".join(cols) + "\n" + "".join(",".join(r) + "\n" for r in rows)
    ins = _phrase(rng, [
        f"{csv} has a header row. Write the sum of the {cols[ci]} column to "
        f"{out} (just the number).",
        f"Add up every value in the '{cols[ci]}' column of {csv} (skip the "
        f"header) and write the total to {out}."])
    sol = [f"awk -F, 'NR > 1 {{s += ${ci + 1}}} END {{print s+0}}' {csv} > {out}"]
    return ins, {csv: text}, sol, {out: f"{total}\n"}


def _f_csv_max_name(rng):
    cols = ["name", rng.choice(["score", "total", "points", "load"])]
    csv = _fname(rng, "csv")
    out = _fname(rng, "txt")
    names = rng.sample(_NAMES, rng.randint(3, 10))
    vals = rng.sample(range(1, 999), len(names))
    rows = list(zip(names, vals))
    best = max(rows, key=lambda r: r[1])[0]
    text = ",".join(cols) + "\n" + "".join(f"{n},{v}\n" for n, v in rows)
    ins = _phrase(rng, [
        f"Write the name with the highest {cols[1]} in {csv} to {out}.",
        f"{csv} lists name,{cols[1]} with a header. Save the name of the row "
        f"with the largest {cols[1]} in {out}."])
    sol = [f"tail -n +2 {csv} | sort -t, -k2,2nr | head -1 | cut -d, -f1 > {out}"]
    return ins, {csv: text}, sol, {out: f"{best}\n"}


def _f_distinct_sorted(rng):
    src = _fname(rng, "txt")
    out = _fname(rng, "txt")
    vals = [_pick(rng, _WORDS) for _ in range(rng.randint(5, 25))]
    text = "".join(v + "\n" for v in vals)
    want = "".join(v + "\n" for v in sorted(set(vals)))
    ins = _phrase(rng, [
        f"Write the distinct lines of {src}, sorted, to {out}.",
        f"{src} has one word per line with repeats. Save each word once, in "
        f"sorted order, to {out}."])
    return ins, {src: text}, [f"sort -u {src} > {out}"], {out: want}


def _f_rename_ext(rng):
    d = _word(rng)
    a, b = rng.sample(_EXTS, 2)
    keep_ext = rng.choice([e for e in _EXTS if e not in (a, b)])
    names = rng.sample(_WORDS, rng.randint(2, 5))
    files = {f"{d}/{n}.{a}": f"{n}\n" for n in names}
    files[f"{d}/keep.{keep_ext}"] = "keep\n"
    exp = {f"{d}/{n}.{b}": f"{n}\n" for n in names}
    exp[f"{d}/keep.{keep_ext}"] = "keep\n"
    ins = _phrase(rng, [
        f"In {d}/, rename every .{a} file to the same name with a .{b} "
        f"extension. Leave other files alone.",
        f"Change the extension of all .{a} files in the {d} directory to "
        f".{b}; do not touch any other file."])
    sol = [f"cd {d} && for f in *.{a}; do mv \"$f\" \"${{f%.{a}}}.{b}\"; done"]
    absent = [f"{d}/{n}.{a}" for n in names]
    return ins, files, sol, exp, absent


def _f_replace_in_glob(rng):
    d = _word(rng)
    ext = rng.choice(["ini", "cfg", "conf"])
    old, new = rng.sample(["localhost", "db-old", "cache01", "10.0.0.5",
                           "staging", "api-v1", "queue-a"], 2)
    names = rng.sample(_WORDS, rng.randint(2, 4))
    files, exp = {}, {}
    for n in names:
        body = f"host={old}\nname={n}\nbackup={old}\n"
        files[f"{d}/{n}.{ext}"] = body
        exp[f"{d}/{n}.{ext}"] = body.replace(old, new)
    other = f"{d}/notes.txt"
    files[other] = exp[other] = f"mentions {old}\n"
    ins = _phrase(rng, [
        f"Replace every '{old}' with '{new}' in all .{ext} files in {d}/. Do "
        f"not modify any other file.",
        f"In the .{ext} files under {d}/, change each occurrence of {old} to "
        f"{new}. Other files must stay unchanged."])
    return ins, files, [f"sed -i 's/{old}/{new}/g' {d}/*.{ext}"], exp


def _f_head_tail(rng):
    src = _fname(rng, "txt")
    out = _fname(rng, "txt")
    lines = [f"{_pick(rng, _WORDS)} {i}" for i in range(rng.randint(8, 30))]
    k = rng.randint(1, 6)
    first = rng.random() < 0.5
    sel = lines[:k] if first else lines[-k:]
    text = "".join(x + "\n" for x in lines)
    which = "first" if first else "last"
    ins = _phrase(rng, [
        f"Save the {which} {k} lines of {src} to {out}.",
        f"Write the {which} {k} line(s) of {src}, in order, into {out}."])
    cmd = f"{'head' if first else 'tail'} -n {k} {src} > {out}"
    return ins, {src: text}, [cmd], {out: "".join(x + "\n" for x in sel)}


def _f_sort_numeric(rng):
    src = _fname(rng, "txt")
    out = _fname(rng, "txt")
    rows = [(_pick(rng, _NAMES), rng.randint(0, 999))
            for _ in range(rng.randint(4, 15))]
    desc = rng.random() < 0.5
    rows_sorted = sorted(rows, key=lambda r: (-r[1] if desc else r[1], r[0]))
    text = "".join(f"{n} {v}\n" for n, v in rows)
    order = "descending" if desc else "ascending"
    ins = _phrase(rng, [
        f"{src} has lines 'name value'. Write them to {out} sorted by value "
        f"({order}, numeric); break ties by name.",
        f"Sort the lines of {src} numerically by the second field in "
        f"{order} order (ties: by name) and save the result as {out}."])
    flag = "nr" if desc else "n"
    cmd = f"sort -k2,2{flag} -k1,1 {src} > {out}"
    return ins, {src: text}, [cmd], {
        out: "".join(f"{n} {v}\n" for n, v in rows_sorted)}


def _f_json_field(rng):
    src = _fname(rng, "json")
    out = _fname(rng, "txt")
    key = rng.choice(["name", "owner", "region", "tier"])
    flag = rng.choice(["active", "enabled", "paid"])
    recs = [{key: _pick(rng, _NAMES), flag: rng.random() < 0.6,
             "id": i} for i in range(rng.randint(3, 10))]
    want = "".join(r[key] + "\n" for r in recs if r[flag])
    ins = _phrase(rng, [
        f"{src} is a JSON list of objects. Write the {key} of every object "
        f"whose {flag} is true to {out}, one per line, in list order.",
        f"From the JSON array in {src}, list the '{key}' values of entries "
        f"with {flag}=true (keep order) into {out}, one per line."])
    cmd = (f"python3 -c \"import json;d=json.load(open('{src}'));"
           f"open('{out}','w').write(''.join(x['{key}']+'\\n' for x in d "
           f"if x['{flag}']))\"")
    return ins, {src: json.dumps(recs, indent=1) + "\n"}, [cmd], {out: want}


def _f_json_setdefault(rng):
    src = _fname(rng, "json")
    base = {k: rng.randint(1, 9) for k in rng.sample(
        ["timeout", "workers", "port", "level", "batch", "depth"], 3)}
    k1, k2 = rng.sample(["retries", "debug", "verbose", "limit", "mode"], 2)
    v1, v2 = rng.randint(1, 9), rng.choice([True, False])
    if rng.random() < 0.5:
        base[k1] = rng.randint(10, 20)  # existing value must survive
    want = dict(base)
    want.setdefault(k1, v1)
    want.setdefault(k2, v2)
    ins = (f"Add the missing defaults {k1}={v1} and {k2}="
           f"{str(v2).lower()} to {src} without overwriting existing values. "
           f"Write it back as JSON with sorted keys and indent 2.")
    cmd = (f"python3 -c \"import json;p='{src}';d=json.load(open(p));"
           f"d.setdefault('{k1}',{v1});d.setdefault('{k2}',{v2});"
           f"open(p,'w').write(json.dumps(d,sort_keys=True,indent=2)+'\\n')\"")
    return ins, {src: json.dumps(base) + "\n"}, [cmd], {
        src: json.dumps(want, sort_keys=True, indent=2) + "\n"}


def _f_ini_set(rng):
    src = _fname(rng, "ini")
    keys = rng.sample(["port", "host", "mode", "workers", "level", "path"], 3)
    vals = {k: str(rng.randint(1, 9000)) for k in keys}
    k = rng.choice(keys)
    new = str(rng.randint(1, 9000))
    text = "[main]\n" + "".join(f"{x}={vals[x]}\n" for x in keys)
    want = "[main]\n" + "".join(
        f"{x}={new if x == k else vals[x]}\n" for x in keys)
    ins = _phrase(rng, [
        f"In {src}, set {k} to {new}. Change nothing else.",
        f"Update the {k} entry of {src} to {new}, leaving every other line "
        f"as is."])
    return ins, {src: text}, [f"sed -i 's/^{k}=.*/{k}={new}/' {src}"], {
        src: want}


def _f_cron_step(rng):
    src = _fname(rng, "cron")
    jobs = rng.sample(["/usr/bin/cleanup", "/opt/backup.sh", "/usr/bin/rotate",
                       "/opt/report.sh", "/usr/bin/sync"], 3)
    steps = [rng.choice([5, 10, 15, 20, 30]) for _ in jobs]
    i = rng.randrange(len(jobs))
    new = rng.choice([s for s in (5, 10, 15, 20, 30) if s != steps[i]])
    text = "".join(f"*/{s} * * * * {j}\n" for s, j in zip(steps, jobs))
    want = "".join(f"*/{new if n == i else s} * * * * {j}\n"
                   for n, (s, j) in enumerate(zip(steps, jobs)))
    ins = (f"In {src}, make {jobs[i]} run every {new} minutes instead of "
           f"every {steps[i]}. Leave the other jobs unchanged.")
    esc = jobs[i].replace("/", "\\/")
    cmd = f"sed -i 's/^\\*\\/{steps[i]} \\(.*{esc}\\)$/*\\/{new} \\1/' {src}"
    return ins, {src: text}, [cmd], {src: want}


def _f_fix_offbyone(rng):
    mod = _word(rng).replace("-", "_") + "_util"
    fn = rng.choice(["total", "accumulate", "series", "running_sum"])
    kind = rng.choice(["sum", "squares", "evens"])
    body = {"sum": "s += i", "squares": "s += i * i",
            "evens": "s += i if i % 2 == 0 else 0"}[kind]
    desc = {"sum": "the sum of 1..n inclusive",
            "squares": "the sum of i*i for i in 1..n inclusive",
            "evens": "the sum of the even numbers in 1..n inclusive"}[kind]
    buggy = (f"def {fn}(n):\n    \"\"\"Return {desc}.\"\"\"\n    s = 0\n"
             f"    for i in range(1, n):\n        {body}\n    return s\n")
    fixed = buggy.replace("range(1, n)", "range(1, n + 1)")
    ins = (f"{mod}.py defines {fn}(n), which should return {desc}, but it "
           f"misses the last term. Fix the function (keep its name and "
           f"signature).")
    cmd = f"sed -i 's/range(1, n)/range(1, n + 1)/' {mod}.py"
    return ins, {f"{mod}.py": buggy}, [cmd], {f"{mod}.py": fixed}


def _f_mkdir_layout(rng):
    root = _word(rng)
    subs = rng.sample(["src", "tests", "docs", "data", "scripts", "conf"],
                      rng.randint(2, 4))
    files = {f"{root}/{s}/.keep": "" for s in subs}
    readme = f"{root}/README.md"
    title = _pick(rng, _WORDS).capitalize()
    exp = dict(files)
    exp[readme] = f"# {title}\n"
    ins = (f"Create the directory {root}/ with subdirectories "
           f"{', '.join(subs)} (each containing an empty .keep file) and a "
           f"{readme} whose only line is '# {title}'.")
    cmd = (f"mkdir -p {' '.join(f'{root}/{s}' for s in subs)} && touch "
           f"{' '.join(f'{root}/{s}/.keep' for s in subs)} && printf '# "
           f"{title}\\n' > {readme}")
    return ins, {}, [cmd], exp


def _f_extract_emails(rng):
    src = _fname(rng, "txt")
    out = _fname(rng, "txt")
    domains = ["example.org", "corp.example", "mail.test", "site.example"]
    addrs = [f"{_pick(rng, _NAMES)}@{_pick(rng, domains)}"
             for _ in range(rng.randint(2, 6))]
    parts = []
    for a in addrs:
        shown = a.upper() if rng.random() < 0.3 else a
        parts.append(f"{_pick(rng, ['reach', 'cc', 'mail', 'ping'])} {shown};")
    text = " ".join(parts) + "\n"
    want = "".join(a + "\n" for a in sorted({a.lower() for a in addrs}))
    ins = (f"{src} contains free text with email addresses. Write every "
           f"distinct address, lowercased and sorted, one per line, to {out}.")
    cmd = (f"grep -oiE '[a-z0-9._%+-]+@[a-z0-9.-]+\\.[a-z]+' {src} | "
           f"tr 'A-Z' 'a-z' | sort -u > {out}")
    return ins, {src: text}, [cmd], {out: want}


def _f_word_count(rng):
    src = _fname(rng, "txt")
    out = _fname(rng, "txt")
    lines = [" ".join(_pick(rng, _WORDS) for _ in range(rng.randint(1, 8)))
             for _ in range(rng.randint(2, 12))]
    unit = rng.choice(["lines", "words"])
    n = len(lines) if unit == "lines" else sum(len(x.split()) for x in lines)
    ins = (f"Write the number of {unit} in {src} to {out} (just the "
           f"number).")
    flag = "-l" if unit == "lines" else "-w"
    cmd = f"wc {flag} < {src} | tr -d ' ' > {out}"
    return ins, {src: "".join(x + "\n" for x in lines)}, [cmd], {
        out: f"{n}\n"}


FAMILIES = {
    "count_level": ("log", _f_count_level),
    "filter_level_msg": ("log", _f_filter_level_msg),
    "csv_sum": ("data", _f_csv_sum),
    "csv_max_name": ("data", _f_csv_max_name),
    "distinct_sorted": ("text", _f_distinct_sorted),
    "rename_ext": ("filesystem", _f_rename_ext),
    "replace_in_glob": ("config", _f_replace_in_glob),
    "head_tail": ("text", _f_head_tail),
    "sort_numeric": ("data", _f_sort_numeric),
    "json_field": ("data", _f_json_field),
    "json_setdefault": ("config", _f_json_setdefault),
    "ini_set": ("config", _f_ini_set),
    "cron_step": ("schedule", _f_cron_step),
    "fix_offbyone": ("repair", _f_fix_offbyone),
    "mkdir_layout": ("filesystem", _f_mkdir_layout),
    "extract_emails": ("text", _f_extract_emails),
    "word_count": ("text", _f_word_count),
}


def _eval_signatures():
    sig = set()
    instr = set()
    for t in tb.load_tasks():
        instr.add(t["instruction"].strip())
        sig.add((json.dumps(t["files"], sort_keys=True),
                 tuple(t["solution"])))
    return instr, sig


def _typo(rng, name):
    """A near-miss of ``name`` (one character changed) that does not exist."""
    stem, dot, ext = name.rpartition(".")
    if not stem:
        stem, dot, ext = name, "", ""
    i = rng.randrange(len(stem))
    c = rng.choice([x for x in "aeiourstln" if x != stem[i]])
    return stem[:i] + c + stem[i + 1:] + dot + ext


def _peek(rel, files):
    text = files.get(rel, "")
    return f"cat {rel}" if text.count("\n") <= 8 else f"head -n 8 {rel}"


def _multistep(rng, files, sol, expected, absent):
    """v2 trajectory: look before acting, act, check the result, then DONE.

    The 2026-12-02 run (one scripted command then DONE) produced 451
    invalid replies in 480 evaluation steps: the model had never seen a
    step-2 prompt that carries real command output. Here every task gets
    read-only exploration first (``ls`` / ``cat`` / ``head`` on the files
    the instruction names), the scripted solution, then a read-only check
    of the produced files. In ~25% of tasks the first look uses a
    misspelt name, fails with a real shell error, and the next step lists
    the directory and continues with the correct name, so the model sees
    an error observation followed by a recovery. Returns (steps,
    allow_fail) where allow_fail holds the step indices expected to exit
    non-zero.
    """
    inputs = [f for f in sorted(files) if not f.endswith("/.keep")]
    dirs = sorted({f.split("/")[0] for f in files if "/" in f})
    steps, allow = [], []
    if inputs and rng.random() < 0.25:
        bad = _typo(rng, inputs[0])
        if bad not in files:
            steps.append(f"cat {bad}")
            allow.append(0)
            d = inputs[0].rpartition("/")[0]
            steps.append(f"ls {d}" if d else "ls")
    if not steps:
        r = rng.random()
        if dirs and r < 0.6:
            steps.append(f"ls {' '.join(dirs[:2])}")
        elif r < 0.4 or not inputs:
            steps.append("ls")
    for f in inputs[:rng.choice([1, 1, 2])]:
        if "/" in f and rng.random() < 0.5:
            continue
        steps.append(_peek(f, files))
    steps += list(sol)
    outs = [f for f in sorted(expected) if not f.endswith("/.keep")]
    for f in outs[:2]:
        steps.append(_peek(f, expected))
    if absent and not outs:
        d = absent[0].rpartition("/")[0]
        steps.append(f"ls {d}" if d else "ls")
    return steps, allow


def _check(task):
    """Run the scripted solution in a sandbox; return (ok, detail)."""
    allow = set(task.get("allow_fail", ()))
    with tempfile.TemporaryDirectory(prefix="tbgen_") as td:
        root = Path(td)
        tb.seed_sandbox(task, root)
        for i, cmd in enumerate(task["solution"]):
            code, out = tb.run_command(cmd, root)
            if (code != 0) != (i in allow):
                return False, f"step {i} exit {code}: {out[:120]}"
        return task["verify"](root)


def generate(n, seed=20261201, families=None, check=True, version=1):
    """Return (tasks, report). Tasks are unique by instruction and by
    (files, solution), never equal to an evaluation task, and (when
    ``check``) their scripted solution reproduces the golden final state
    in a real sandbox. Families rotate so every family is represented.

    ``version=2`` draws names from a large space (``_word``) and turns each
    solution into a multi-step trajectory (``_multistep``); version 1 is
    the 2026-12-01 generator, kept byte-for-byte for reproducibility."""
    if version not in (1, 2):
        raise ValueError("version must be 1 or 2")
    prev = _NAME_MODE["v"]
    _NAME_MODE["v"] = version
    try:
        return _generate(n, seed, families, check, version)
    finally:
        _NAME_MODE["v"] = prev


def _generate(n, seed, families, check, version):
    rng = random.Random(seed)
    names = sorted(families or FAMILIES)
    eval_instr, eval_sig = _eval_signatures()
    seen_instr, seen_sig = set(eval_instr), set(eval_sig)
    tasks, report = [], {"rejected_duplicate": 0, "rejected_check": 0,
                         "per_family": {f: 0 for f in names}}
    attempts = 0
    while len(tasks) < n:
        attempts += 1
        if attempts > n * 20:
            raise tb.TermBenchError("generator could not reach n unique tasks")
        fam = names[attempts % len(names)]
        family_kind, fn = FAMILIES[fam]
        out = fn(rng)
        absent = out[4] if len(out) == 5 else ()
        ins, files, sol, expected = out[:4]
        s = (json.dumps(files, sort_keys=True), tuple(sol))
        if ins.strip() in seen_instr or s in seen_sig:
            report["rejected_duplicate"] += 1
            continue
        allow = []
        if version == 2:
            sol, allow = _multistep(rng, files, sol, expected, absent)
        tid = f"{GEN_PREFIX}{fam}-{len(tasks):05d}"
        task = tb._new_task(tid, ins, files, sol, "", "easy", family_kind,
                            verify=tb._v_exact(expected, absent))
        task["gen_family"] = fam
        if allow:
            task["allow_fail"] = allow
        if check:
            ok, detail = _check(task)
            if not ok:
                report["rejected_check"] += 1
                report.setdefault("check_failures", []).append(
                    f"{fam}: {detail}"[:200])
                continue
        seen_instr.add(ins.strip())
        seen_sig.add(s)
        tasks.append(task)
        report["per_family"][fam] += 1
    report["n"] = len(tasks)
    return tasks, report
