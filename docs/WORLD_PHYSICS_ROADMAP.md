# Cross-repo world-conditioned video roadmap

## Implemented foundation and remaining acceptance

This change provides only `validate_director_plan` (structural validation,
host-supplied asset allowlist, exact JavaScript-safe timestamps, contiguous
shots) and `evaluate_vehicle_direction` (calibrated straight-segment signed
ground displacement). Even a direction `pass` retains `physics_status=unknown`.
The host must authenticate observations and calibration before calling it.
The shared JSON contract is vocabulary, not evidence that all nine rules run.

Scoped exception approval remains unsupported and is rejected by the structural
gate. No generation, publishing, paid tool or execution permission is granted.
Cross-repository runtime compatibility, geometry/detector authenticity, the
remaining physical rules, model routing and model-quality evaluation are NOT
implemented or accepted by this foundation. The P0/P1/P2 items below remain
the roadmap, not a checklist of completed features.

The daily CPU gate includes independent signed-axis expectations under rotations
and translations, actor/asset/calibration negatives and wire integer boundaries.

P0 — Extend existing hsh/agent/RLCD/TrustGate and deterministic grounding, not a new video model. Structured director/world reasoning adapter: script beats, character/cast/scene IDs, physical constraints, shot duration, camera/subject trajectories, exact dialogue/language and evidence references; JSON schema validation; do not invent missing Vista geometry or Aevum detector results.
P0 — Typed scoped exceptions (actor, action, shot, rule, trusted approval), default realistic, explicit uncertainty/abstention; do not let model-generated text approve itself or trigger paid generation or publishing. Preserve existing tool permission and confirmation semantics.
P1 — CPU oracle and synthetic evaluation: causal ordering, road grade and direction vs camera, contact/collision, reflections vs duplicate faces, flight vs xianxia, dialogue/SFX, cross-shot state and budget; malformed/unknown inputs fail closed. Compare local E4B base (not chat-tuned) and TW 26B-A4B preview only after appropriate eval; track schema validity, constraint accuracy, calibration, latency, token budget and hallucination. Integrate Vista world state, ZaoLang prompt compiler, Aevum QA results, Theama conditioning without duplicating geometry or DiT.
P2 — Licensed synthetic SFT/GRPO/RLCD experiments, ablate baseline; preserve main MoE/MLA and existing CPU oracle release gates. No paid calls/GPU, no model-quality claims or deployment.

## Shared acceptance protocol
- Versioned world-physics-v1 rule IDs, immutable asset hashes, timestamps and evidence; unknown blocks automatic acceptance; coverage is not semantic proof.
- P0 first; P1/P2 follow-up implementation tracked separately if large. No direct main writes, merge, deploy, paid API or GPU activation. No private footage or credentials in public repos.
- Fixed benchmark versions, seeds, duration/resolution/candidate budget, independent blind labels; report pass yield, accepted-minute cost, latency, confidence intervals and failure categories. Seedance 3.0 is a future target, not verified parity or a claimed release.
- CPU tests and existing regression gates required before review; real GPU/quality acceptance requires separate approval.
