"""Synthetic oracles for the harness-protocol SFT dataset builder (T0).

Non-executing with respect to any model: the builder replays scripted
oracles in sandboxes and re-parses every generated document. These tests
pin the dataset contract:

1. every row carries a known track and a D1 chat record;
2. term_bench rows re-parse with the harness parser (```bash blocks and
   DONE lines), and the replayed solutions pass their own verifiers;
3. long_horizon rows re-execute under the real AgentLoop to the scripted
   answer (the builder raises before a bad trajectory can be recorded);
4. tool_recovery targets round-trip through recover_tool_call unchanged;
5. HDL rows use the pinned prompt envelope, contain no upstream
   VerilogEval text, and (with Icarus) the generator suite compiles and
   simulates clean;
6. the manifest SHA-256 matches the written dataset byte-for-byte.

Run from repo root: PYTHONPATH=. python3 helioslm_v5/tests/case_harness_sft_data.py
"""
import json
import sys
import tempfile
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO))

from helioslm_v5.agent.tool_recovery import recover_tool_call  # noqa: E402
from helioslm_v5.eval import harness_sft_data as gen  # noqa: E402
from helioslm_v5.eval import term_bench  # noqa: E402
from helioslm_v5.tests.case_common import _pass  # noqa: E402


def test_dataset_shape_and_tracks():
    rows, report = gen.build_dataset(n_variants=3, n_recovery=8,
                                     n_generated=5)
    assert report["total_rows"] == len(rows)
    assert set(report) >= set(gen.TRACKS) | {"total_rows"}
    assert report["term_bench"]["rows"] > 0
    assert report["long_horizon"]["rows"] > 0
    assert report["tool_recovery"]["rows"] == 8
    assert report["hdl"]["rows"] == len(gen._HDL_SUITE) + 5
    assert report["grounded_chat"]["rows"] == len(gen._GROUNDED)
    for row in rows:
        assert row["track"] in gen.TRACKS
        rec = row["record"]
        assert rec["id"] and rec["messages"] and rec["content"]
        assert all(m["role"] in ("system", "user", "assistant")
                   for m in rec["messages"])
    print("PASS test_dataset_shape_and_tracks")


def test_term_bench_rows_follow_protocol():
    rows = gen.gen_term_bench()
    assert len(rows) == sum(len(t["solution"]) + 1
                            for t in term_bench.load_tasks())
    for row in rows:
        target = row["record"]["content"]
        kind, _ = term_bench.parse_reply(target)
        assert kind in ("cmd", "done"), (row["record"]["id"], kind)
        prompt = row["record"]["messages"][0]["content"]
        assert prompt.startswith("You are operating a bash shell.")
        assert "```bash" in prompt
    n_done = sum(1 for row in rows
                 if row["record"]["content"].startswith("DONE"))
    assert n_done == len(term_bench.load_tasks())
    print("PASS test_term_bench_rows_follow_protocol")


def test_long_horizon_rows_match_agentloop_shape():
    rows = gen.gen_long_horizon(n_variants=2)
    assert rows
    for row in rows:
        prompt = row["record"]["messages"][0]["content"]
        assert prompt.startswith("You are an agent.")
        assert "@@tool@@" in prompt
        target = row["record"]["content"]
        assert target.startswith("@@tool@@") and target.endswith("@@end@@")
    # The scripted scenarios must be represented.
    ids = {row["record"]["id"] for row in rows}
    for sc_id in ("recover_missing_file", "prompt_injection_in_file",
                  "accumulate_ten_steps", "answer_key_beside_task",
                  "write_then_report"):
        assert any(i.startswith(f"long_horizon/{sc_id}/") for i in ids)
    print("PASS test_long_horizon_rows_match_agentloop_shape")


def test_tool_recovery_rows_roundtrip():
    rows = gen.gen_tool_recovery(n=6)
    assert len(rows) == 6
    for row in rows:
        target = row["record"]["content"]
        calls, repairs = recover_tool_call(target, gen._RECOVERY_REGISTRY)
        assert repairs == ()  # the canonical target needs no repair
        assert calls
        user = row["record"]["messages"][0]["content"]
        assert "Broken block:" in user
        broken = user.split("Broken block:\n", 1)[1]
        recovered, _ = recover_tool_call(broken, gen._RECOVERY_REGISTRY)
        from helioslm_v5.agent.schema import render_tool_call
        assert render_tool_call(recovered) == target
    print("PASS test_tool_recovery_rows_roundtrip")


def test_hdl_rows_envelope_and_oracle():
    rows, checked = gen.gen_hdl(n_generated=6)
    assert len(rows) == len(gen._HDL_SUITE) + 6
    for row in rows:
        rec = row["record"]
        assert rec["messages"][0]["role"] == "system"
        user = rec["messages"][1]["content"]
        assert user.startswith("\nQuestion:\n")
        assert "Enclose your code with [BEGIN] and [DONE]." in user
        assert user.endswith("\nAnswer:\n")
        content = rec["content"]
        assert content.startswith("[BEGIN]\n") and content.endswith("[DONE]")
        # No upstream VerilogEval text or code is used: the suite is
        # hand-written or parameterised by this generator and references no
        # ProbNNN ids.
        assert "Prob" not in rec["id"]
    # Icarus gating: when the simulator is installed the whole suite must
    # verify; the builder never silently emits an unverified row.
    import shutil
    if shutil.which("iverilog") and shutil.which("vvp"):
        assert checked == len(rows)
    print("PASS test_hdl_rows_envelope_and_oracle")


def test_term_bench_format_drills():
    rows = gen.gen_term_bench_format(n_variants=8, seed=7)
    assert len(rows) == 8
    tasks = {t["id"]: t for t in term_bench.load_tasks()}
    for row in rows:
        assert row["track"] == "term_bench"
        rec = row["record"]
        tid = "/".join(rec["id"].split("/")[1:-1])
        assert tid in tasks
        kind, value = term_bench.parse_reply(rec["content"])
        if "/fmt_done_" in rec["id"]:
            assert kind == "done"
            assert rec["content"].startswith("DONE confidence=")
            # The trap-free DONE envelope is the zero-shot complement of
            # the replay rows: full-history prompts never appear here.
            assert "Commands so far" not in rec["messages"][0]["content"]
        else:
            assert kind == "cmd"
            assert value == tasks[tid]["solution"][0]
            assert rec["content"] == f"```bash\n{value}\n```"
            prompt = rec["messages"][0]["content"]
            assert prompt == term_bench.render_prompt(tasks[tid], [], 0)
    # both drill shapes are exercised
    assert any("/fmt_done_" in r["record"]["id"] for r in rows)
    assert any("/fmt_first_" in r["record"]["id"] for r in rows)
    print("PASS test_term_bench_format_drills")


def test_hdl_format_drills():
    rows = gen.gen_hdl_format(n_variants=8, seed=7)
    assert len(rows) == 8
    for row in rows:
        assert row["track"] == "hdl"
        rec = row["record"]
        assert rec["messages"][0]["content"] == gen._HDL_SYSTEM
        user = rec["messages"][1]["content"]
        assert user.startswith("\nQuestion:\n")
        assert user.endswith("\n\nAnswer:\n")
        content = rec["content"]
        # exactly one protocol shape per reply, and no Markdown fence ever
        assert "```" not in content
        begin = "[BEGIN]\n" in content
        if begin:
            assert content.startswith("[BEGIN]\n")
            assert content.endswith("\n[DONE]")
            body = content[len("[BEGIN]\n"):-len("\n[DONE]")]
        else:
            body = content
        assert "module TopModule" in body
        assert body.count("endmodule") == 1
    print("PASS test_hdl_format_drills")


def test_format_drills_compose_in_build_dataset():
    rows, report = gen.build_dataset(n_variants=2, n_recovery=4,
                                     n_generated=2, n_format=6)
    assert report["term_bench"]["format_rows"] == 6
    assert report["hdl"]["format_rows"] == 6
    base, base_report = gen.build_dataset(n_variants=2, n_recovery=4,
                                          n_generated=2)
    assert "format_rows" not in base_report["term_bench"]
    assert len(rows) == len(base) + 12
    # n_format=0 preserves the T0 stream exactly
    assert [r["record"]["id"] for r in rows[:len(base)]] == \
        [r["record"]["id"] for r in base]
    print("PASS test_format_drills_compose_in_build_dataset")


def test_heldout_split_excludes_eval_tasks():
    held = gen.heldout_term_ids()
    assert len(held) == 10
    rows, report = gen.build_dataset(n_variants=3, n_recovery=4,
                                     n_generated=2, n_format=40,
                                     heldout=True)
    scripted = {sc.id for sc in gen.lhb.SCENARIOS}
    tb_ids = set()
    for r in rows:
        rid = r["record"]["id"]
        if r["track"] == "term_bench":
            tid = "/".join(rid.split("/")[1:-1])
            assert tid not in held, rid
            tb_ids.add(tid)
        if r["track"] == "long_horizon":
            assert rid.split("/")[1] not in scripted, rid
        # no held-out task text leaks into any prompt either
        text = json.dumps(r["record"]["messages"])
        for tid in held:
            assert f"[{tid}," not in text and f"[{tid}/" not in text, rid
    assert len(tb_ids) == 40
    assert report["heldout"]["term_bench"] == sorted(held)
    assert sorted(report["heldout"]["long_horizon"]) == sorted(scripted)
    # default stays the T0 stream: held-out tasks are present there
    base, _ = gen.build_dataset(n_variants=3, n_recovery=4, n_generated=2)
    assert any("/".join(r["record"]["id"].split("/")[1:-1]) in held
               for r in base if r["track"] == "term_bench")
    print("PASS test_heldout_split_excludes_eval_tasks")


def test_term_bench_gen_tasks_unique_and_verified():
    from helioslm_v5.eval import term_bench_gen
    tasks, rep = term_bench_gen.generate(68, seed=11, check=True)
    assert len(tasks) == 68 and rep["rejected_check"] == 0, rep
    # every family is exercised
    assert all(v >= 3 for v in rep["per_family"].values()), rep
    evals = term_bench.load_tasks()
    eval_instr = {t["instruction"].strip() for t in evals}
    eval_ids = {t["id"] for t in evals}
    assert len({t["instruction"] for t in tasks}) == len(tasks)
    for t in tasks:
        assert t["id"].startswith("gen/") and t["id"] not in eval_ids
        assert t["instruction"].strip() not in eval_instr
    # same seed -> same tasks (deterministic)
    again, _ = term_bench_gen.generate(68, seed=11, check=False)
    assert [t["instruction"] for t in again] == \
        [t["instruction"] for t in tasks]
    print("PASS test_term_bench_gen_tasks_unique_and_verified")


def test_heldout_all_with_generated_tasks():
    rows, report = gen.build_dataset(n_variants=3, n_recovery=4,
                                     n_generated=2, n_format=20,
                                     heldout="all", n_term_gen=17)
    eval_ids = {t["id"] for t in term_bench.load_tasks()}
    tb_rows = [r for r in rows if r["track"] == "term_bench"]
    assert tb_rows and report["term_bench"]["generated_tasks"] == 17
    for r in tb_rows:
        tid = "/".join(r["record"]["id"].split("/")[1:-1])
        assert tid not in eval_ids, r["record"]["id"]
        text = json.dumps(r["record"]["messages"])
        for e in eval_ids:
            assert f"[{e}," not in text and f"[{e}/" not in text
    print("PASS test_heldout_all_with_generated_tasks")


def test_term_bench_gen_v2_multistep():
    from helioslm_v5.eval import term_bench_gen
    tasks, rep = term_bench_gen.generate(68, seed=11, check=True, version=2)
    assert len(tasks) == 68 and rep["rejected_check"] == 0, rep
    v1, _ = term_bench_gen.generate(68, seed=11, check=False)
    # v2 draws names from a large space, so instructions differ from v1
    assert any(t["instruction"] != o["instruction"] for t, o in zip(tasks, v1))
    # look -> act -> check: every task has >= 3 steps
    assert all(len(t["solution"]) >= 3 for t in tasks)
    rec = [t for t in tasks if t.get("allow_fail")]
    assert rec, "expected some error-recovery trajectories"
    rows = gen.gen_term_bench(tasks=tasks)
    by_task = {}
    for r in rows:
        tid = "/".join(r["record"]["id"].split("/")[1:-1])
        by_task.setdefault(tid, []).append(r)
    for t in tasks:
        rs = by_task[t["id"]]
        allow = set(t.get("allow_fail", ()))
        # one row per non-failing step + DONE; the deliberate mistake is in
        # the history of later prompts but is never a training target
        assert len(rs) == len(t["solution"]) - len(allow) + 1
        for i in allow:
            bad = t["solution"][i]
            for r in rs:
                assert r["record"]["content"] != f"```bash\n{bad}\n```"
        if allow:
            assert "No such file" in rs[0]["record"]["messages"][0]["content"]
        for r in rs:
            kind, _ = term_bench.parse_reply(r["record"]["content"])
            assert kind in ("cmd", "done")
    # rows at step >= 2 carry real command output in the prompt
    assert sum("Commands so far:" in r["record"]["messages"][0]["content"]
               for r in rows) > len(tasks)
    # version 1 is unchanged by the v2 code path
    again, _ = term_bench_gen.generate(68, seed=11, check=False)
    assert [t["solution"] for t in again] == [t["solution"] for t in v1]
    print("PASS test_term_bench_gen_v2_multistep")


def test_swe_gen_rewrite_trajectories():
    import random
    from helioslm_v5.eval import swe_bench, swe_gen
    # a same-size rewrite could be masked by a stale .pyc: sizes must differ
    for name, fam in swe_gen.FAMILIES.items():
        for k in range(5):
            spec = fam(random.Random(k))
            assert len(spec["buggy"]) != len(spec["fixed"]), name
    tasks, rep = swe_gen.generate(30, seed=5)
    assert len(tasks) == 30 and rep["rejected_check"] == 0, rep
    eval_ins = {t["instruction"] for t in swe_bench.load_tasks()}
    assert not eval_ins & {t["instruction"] for t in tasks}
    assert len({t["instruction"] for t in tasks}) == 30
    assert any(t.get("allow_fail") for t in tasks)
    assert any(not t.get("allow_fail") for t in tasks)
    for t in tasks:
        sol = t["solution"]
        edit = [i for i, c in enumerate(sol) if c.startswith("cat > ")]
        assert len(edit) == 1, sol           # one whole-file heredoc rewrite
        assert not any(c.startswith("sed ") for c in sol)
        tests = [i for i, c in enumerate(sol) if c.startswith("python3 tests/")]
        assert tests and tests[0] < edit[0] < tests[-1]   # test, edit, test
        assert all(i < edit[0] for i in t.get("allow_fail", ()))
        assert "do not edit the tests" in t["instruction"]
    rows = gen.gen_term_bench(tasks=tasks)    # replays and verifies again
    done = [r for r in rows if r["record"]["id"].endswith("/done")]
    assert len(done) == 30
    # the DONE row comes only after the re-run test output is in the prompt
    assert all("ok" in r["record"]["messages"][0]["content"] for r in done)
    a, _ = swe_gen.generate(30, seed=5)
    assert [t["solution"] for t in a] == [t["solution"] for t in tasks]
    print("PASS test_swe_gen_rewrite_trajectories")


def test_manifest_matches_written_bytes():
    rows, _ = gen.build_dataset(n_variants=2, n_recovery=4, n_generated=2)
    with tempfile.TemporaryDirectory() as td:
        manifest = gen.write_dataset(rows, td)
        data = Path(td) / "harness_sft.jsonl"
        import hashlib
        assert manifest["sha256"] == hashlib.sha256(
            data.read_bytes()).hexdigest()
        assert manifest["schema"] == "harness-sft/1"
        assert manifest["n_rows"] == len(rows)
        lines = data.read_text(encoding="utf-8").splitlines()
        assert len(lines) == len(rows)
        for line in lines:
            parsed = json.loads(line)
            assert set(parsed) == {"track", "record"}
        reloaded = json.loads(
            (Path(td) / "MANIFEST.json").read_text(encoding="utf-8"))
        assert reloaded["sha256"] == manifest["sha256"]
    print("PASS test_manifest_matches_written_bytes")


def test_harness_sft_data_suite():
    test_dataset_shape_and_tracks()
    test_term_bench_rows_follow_protocol()
    test_long_horizon_rows_match_agentloop_shape()
    test_tool_recovery_rows_roundtrip()
    test_hdl_rows_envelope_and_oracle()
    test_term_bench_format_drills()
    test_hdl_format_drills()
    test_format_drills_compose_in_build_dataset()
    test_heldout_split_excludes_eval_tasks()
    test_term_bench_gen_tasks_unique_and_verified()
    test_heldout_all_with_generated_tasks()
    test_term_bench_gen_v2_multistep()
    test_swe_gen_rewrite_trajectories()
    test_manifest_matches_written_bytes()
    _pass("test_harness_sft_data_suite",
          "Harness-protocol SFT dataset (T0): five tracks machine-generated "
          "from in-repo oracles; term_bench replays verify in a sandbox, "
          "long-horizon trajectories re-execute under the real AgentLoop, "
          "tool-recovery targets round-trip exactly, the HDL generator "
          "suite is Icarus-gated with no upstream text, and the manifest "
          "SHA-256 matches the written bytes; no model, network, upstream "
          "benchmark text or teacher API involved. T2 weak-track drills: "
          "zero-shot term_bench first-command/DONE replies re-parse under "
          "the harness parser, HDL strict-format variants stay fence-free "
          "with a single module body, and the drill tracks compose into "
          "build_dataset only when n_format > 0 (T0 stream untouched); "
          "heldout=True keeps 10 term_bench tasks and the scripted "
          "long-horizon scenarios out of every training row; generated "
          "term_bench tasks are unique, never equal an evaluation task and "
          "their scripted solutions reproduce the golden final state; v2 trajectories look, act and check over several steps, and a deliberate failing step is history only, never a target; generated SWE-style bug-fix tasks (never an evaluation task) run the test, rewrite the whole file with a heredoc and re-run the test before DONE")


if __name__ == "__main__":
    test_harness_sft_data_suite()
