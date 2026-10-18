### Rees Hogue

ML research engineer: RL environments for LLMs, training loops, and experiment
infrastructure. I like experiments with the acceptance criteria written down before the run,
and I report the ones that come out negative.

**Recent work** (private repositories; code and logs available to reviewers on request)

- **rlvr-school**: an LLM teacher writes verifiable RL environments as code; a sandboxed gate
  admits only environments that are sound and learnable by the current student (oracle, null-
  and random-policy checks, plus a pass-rate band found by binary search over difficulty); a
  0.8B model trains on them with full-parameter GRPO. On a teacher-written environment the
  student went from 0.167 to 0.479 on unseen instances (n=48); in a 5-environment pool,
  held-out pass@1 rose on every environment. 24 tests, runnable on a laptop with Docker.
- **arc**: an experiment runtime in which a local model proposes typed experiments and
  deterministic code validates, executes, independently evaluates and records them in an
  append-only ledger. It rejects self-declared completion and experiments that cannot
  distinguish the stated hypotheses. 61 tests.
- **radix-rnn**: a Triton forward/backward kernel for a radix-spaced sparse convolution,
  checked against a PyTorch reference on every gradient, and a matched-budget enwik8
  comparison in which Gated DeltaNet won (1.498 vs 1.691 bits per character).

**Open source**

- [nnutils.py](https://github.com/reeshogue22/nnutils.py): small PyTorch building blocks
  (RMSNorm, GeGLU, gated attention, causal conv), with tests.
- [POPLoss](https://github.com/reeshogue22/POPLoss): an ORPO-style odds-ratio term added to
  cross-entropy for pretraining. A matched-seed comparison found no gain over plain
  cross-entropy on a small char-level model.
- [VQVythia](https://github.com/reeshogue22/VQVythia) (2024): VQ-VAE plus a 3-D-convolution
  transformer for video frame prediction.

**How I work.** AI coding agents (Claude Code, Codex) write most of my implementation under my
direction; the questions, designs, experiments and acceptance criteria are mine, and I check
results against the logs. Each repository says which parts were agent-written.

[reeshogue.com](https://reeshogue.com)
