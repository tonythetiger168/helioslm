"""Offline adapter-to-audit contract; no credentials or network."""
import hashlib
import io
import json
import random
import unittest

from helioslm_v5.eval.eval_comparison import audit_comparison
from helioslm_v5.hsh import Context, LLM, OpenAICompatAdapter, ScriptedAdapter

_REQUEST = {"header": {"config": {"provider": "fixture", "model": "requested"}},
            "messages": []}
_CHOICE = {"model": "served", "choices": [
    {"delta": {"content": "answer"}, "finish_reason": "stop"}]}
_WIRE = {"model": "served", "choices": [
    {"message": {"content": "answer"}, "finish_reason": "stop"}]}
_MISSING = object()


def _encoded(*chunks, done=True):
    data = b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks)
    return data + (b"data: [DONE]\n\n" if done else b"")


def _finish(usage):
    return {"choices": [], "usage": usage}


def _llm(raw, streaming=False, adapter=None):
    ctx = Context()
    ctx.plugin(LLM)

    def opener(req, timeout):
        assert req.full_url == "https://fixture.invalid/chat/completions"
        assert not req.has_header("Authorization")
        if streaming:
            assert json.loads(req.data)["stream_options"] == {"include_usage": True}
        return io.BytesIO(raw)

    if adapter is None:
        adapter = OpenAICompatAdapter("https://fixture.invalid", None,
                                     opener=opener, stream=streaming)
    ctx.llm.register("fixture", adapter)
    return ctx.llm.call(_REQUEST)


def _wire(usage=_MISSING):
    raw = _WIRE if usage is _MISSING else {**_WIRE, "usage": usage}
    return json.dumps(raw).encode()


def _run(tokens):
    digest = hashlib.sha256(b"synthetic").hexdigest()
    conf = dict.fromkeys(("checkpoint_sha256", "tokenizer_sha256", "corpus_sha256",
                          "prompt_sha256"), digest)
    conf.update(harness_revision="a" * 40, grader_revision="b" * 40,
                mode="not_applicable", temperature=0, top_p=1, top_k=0,
                presence_penalty=0, repetition_penalty=1, max_new_tokens=128,
                n_shot=0, stop_sequences=[], dtype="fp32", runtime="fixture",
                hardware="cpu")
    return {"schema_version": 1, "evidence_type": "schema_fixture", "config": conf,
            "plan": {"question_ids": ["q"], "seeds": [1], "samples_per_question": 2},
            "records": [dict(question_id="q", seed=1, sample_index=i, text="answer",
                             finish_reason="stop", correct=True, output_tokens=t,
                             repeated=False) for i, t in enumerate(tokens)]}


class HshEvalObservationTest(unittest.TestCase):
    def test_nonstreaming_missing_invalid_zero_and_positive(self):
        for usage, display, measured in (
            (_MISSING, 0, None), ({}, 0, None), ({"prompt_tokens": 12}, 0, None),
            ({"completion_tokens": None}, 0, None),
            ({"completion_tokens": True}, 1, None),
            ({"completion_tokens": -1}, -1, None),
            ({"completion_tokens": 0}, 0, 0),
            ({"completion_tokens": 12}, 12, 12),
        ):
            with self.subTest(usage=usage):
                result = _llm(_wire(usage))
                self.assertEqual(result["usage"]["output_tokens"], display)
                obs = result["evaluation_observation"]
                self.assertEqual(obs["output_tokens"], measured)
                self.assertEqual(obs["reported_model"], "served")

    def test_streaming_no_summary_partial_summary_and_true_zero(self):
        for events, done, observed in (
            ([_CHOICE], True, None),
            ([_CHOICE, _finish({"prompt_tokens": 3})], True, None),
            ([_CHOICE, _finish({"completion_tokens": 12})], False, None),
            ([{**_CHOICE, "usage": {"completion_tokens": 12}}], True, None),
            ([_CHOICE, _finish({"completion_tokens": 12}), _CHOICE], True, None),
            ([_CHOICE, _finish({"completion_tokens": 12}),
              _finish({"completion_tokens": 0})], True, None),
            ([_CHOICE, _finish({"completion_tokens": 0})], True, 0),
            ([_CHOICE, _finish({"completion_tokens": 12})], True, 12),
        ):
            with self.subTest(events=events, done=done):
                result = _llm(_encoded(*events, done=done), True)
                self.assertEqual(result["evaluation_observation"]["output_tokens"],
                                 observed)

    def test_wire_fallback_and_conflicting_models(self):
        original = _llm(_wire({"completion_tokens": 0}), True)
        new = _llm(_encoded(_CHOICE, {**_finish({"completion_tokens": 0}),
                                     "model": "another"}), True)
        self.assertEqual(original["evaluation_observation"]["reported_model"], "served")
        self.assertIsNone(new["evaluation_observation"]["reported_model"])
        self.assertEqual(new["evaluation_observation"]["output_tokens"], 0)

    def test_seeded_counts_and_no_double_count_reasoning(self):
        rng = random.Random(2026120709)
        for i in range(128):
            output = rng.randrange(128)
            reasoning = rng.randrange(output + 1)
            u = {"prompt_tokens": 3, "completion_tokens": output,
                 "completion_tokens_details": {"reasoning_tokens": reasoning}}
            data = _encoded(_CHOICE, _finish(u)) if i % 2 else _wire(u)
            obs = _llm(data, streaming=bool(i % 2))["evaluation_observation"]
            self.assertEqual((obs["input_tokens"], obs["output_tokens"],
                              obs["reasoning_tokens"]), (3, output, reasoning))

    def test_observed_input_to_actual_comparison_audit(self):
        known = _llm(_wire({"completion_tokens": 12}))
        missing = _llm(_wire())
        zero = _llm(_wire({"completion_tokens": 0}))

        def value(result):
            return result["evaluation_observation"]["output_tokens"]

        left = _run([value(known), value(missing)])
        right = _run([value(known), value(zero)])
        result = audit_comparison(left, right)
        self.assertEqual(result["status"], "comparable")
        self.assertEqual(result["baseline"]["observed_attempts"], 2)
        self.assertIsNone(result["baseline"]["mean_output_tokens_all_attempts"])
        self.assertEqual(result["candidate"]["mean_output_tokens_all_attempts"], 6)
        self.assertIsNone(result["baseline"]["accuracy_all_attempts"])

    def test_scripted_adapter_keeps_existing_result_shape(self):
        result = _llm(b"", adapter=ScriptedAdapter(["answer"]))
        self.assertNotIn("evaluation_observation", result)
        self.assertEqual(result["content"], "answer")


if __name__ == "__main__":
    unittest.main()
