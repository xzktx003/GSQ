# V10 reproducibility snapshot

This release records the hard-checkpoint handoff test requested by the V9
review.  It starts from the independently trained and audited FP16 group-scale
checkpoint, freezes every scale, recomputes the current-codeword 8-way
functional alternatives, and trains only binary-Concrete assignment switches.

## Formal artifact

- Compact result:
  `experiments/results/20260829_184500_llama3_1_8b_scale_hard_assignment_repair_complete.json`
- Main launcher:
  `experiments/llama_qtip/run_llama3_1_8b_scale_hard_assignment_repair_local.sh`
- Assignment implementation:
  `experiments/nowag_d6/calibrate_task_local_assignments.py`
- Matched-cache builder:
  `experiments/llama_qtip/build_matched_llama_assignment_cache.py`

The formal run used Meta-Llama-3.1-8B-Instruct layers 28--31, one physical
GPU, 512/256 training/validation examples per task, a pre-registered
31-example-per-task audit remainder, 4096-token text calibration, and full
WikiText2-2048 plus six-task lm-eval.  No learning-rate, group-size,
projection-ratio, or seed sweep was performed.

## Result

The proposal marked 98.1965% of 145,465,344 vectors as having some negative
first-order neighbor.  Nevertheless, all eight deployable hard projections
(two epochs times 1/8, 1/4, 1/2, and full) failed the scale endpoint's task
validation Gate.  Their Macro accuracy ranged from 67.1094% to 71.6406%, below
the 76.3281% scale baseline; the best hard loss was still 8.32% worse.

Selection therefore returned epoch 0 with zero switches.  The final endpoint
is bit-exact to scale-only: 10.9447565 WikiText2 PPL, 71.7222511% six-task
Macro, 72.5483625% common-five Macro, and 2.1207557 logical bpp.  The audit
flag is false because no changed candidate reached the audit stage; it is not
evidence that a nonzero candidate failed audit.

This negative result narrows the method claim.  Hard handoff prevents V9's
soft-mixture compensation from corrupting the scale state, but current
first-order local assignment repair does not stack on the scale endpoint.
Assignment should remain an independent Pareto branch until a
scale-conditioned curvature or cross-batch consensus proposal succeeds.

## Selector repair

The first diagnostic run exposed a logic error: nested sparse projections were
only evaluated if the full switch endpoint had already passed the source Gate.
That contradicted the intended non-monotone trust-region path.  V10 changes the
selector so every nonempty 1/8--full hard projection is evaluated and gated as
its own deployed state.  Regression tests lock this behavior.

The cache builder also accepts an expected prefix cache and refuses extension
unless every existing token row remains bit-exact.  The V10 cache preserves
the prior 5,440 rows and adds only rows 5,440--5,503 for the text audit.

## Storage and verification

Runtime checkpoints, token caches, and raw logs remain local because they are
large artifacts.  The compact JSON records the protocol, all eight projections,
formal metrics, timing, memory, state contract, the diagnostic run, and source
paths.  Focused tests pass (35 tests), Python files compile, the launcher passes
`bash -n`, compact JSON parses, and Git whitespace checks pass.
