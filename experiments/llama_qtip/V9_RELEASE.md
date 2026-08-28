# V9 reproducibility snapshot

This release records the complete negative result for simultaneous continuous
group-scale and local discrete-assignment adaptation on the matched
Llama-3.1-8B-Instruct 2-bit Vector-GSQ checkpoint.

## Formal artifact

- Compact result:
  `experiments/results/20260829_035900_llama3_1_8b_joint_scale_assignment_complete.json`
- Main launcher:
  `experiments/llama_qtip/run_llama3_1_8b_joint_scale_assignment_local.sh`
- Joint implementation and hard-projection audit:
  `experiments/llama_qtip/calibrate_task_local_assignments.py`

The formal run used layers 28--31, five task training splits, long-text
teacher/guard data, two epochs, a fixed shared codebook, deployable FP16 group
scales, and binary-Concrete switches restricted to each current codeword's
8-way neighborhood. The final candidate was evaluated once on previously
unread task and C4 audit examples before full WikiText2 and six-task lm-eval.

## Result

The selected epoch-1 half projection changed 0.860971% of assignments and all
5,521,408 trainable scales. It reached 11.4098 WikiText2 PPL and 69.7434%
six-task macro accuracy. The matched scale-only endpoint reached 10.9448 PPL
and 71.7223%, so it strictly dominates simultaneous joint adaptation.

The diagnostic hard state that kept the learned joint scales but removed all
assignment switches reached only 70.9375% validation macro, below both the
71.9531% anchor and 76.3281% independently trained scale endpoint. This is
evidence that scales compensated the non-deployable soft codeword mixture and
became mismatched after hard projection. The release therefore does not claim
a successful joint method.

## Reproduction and storage contract

Runtime checkpoints, caches, and raw evaluation directories remain excluded
from Git because they are multi-gigabyte artifacts. The compact JSON contains
the configuration, selected projection, audit, PPL, all six task metrics,
timings, peak memory, state integrity, and source-result references. The full
runtime directory is retained locally at:

`experiments/results/local_joint_scale_assignment/20260828_194520_llama3_1_8b_joint_scale_assignment_l28_31_gpu7`

The checkpoint contract passed: assignment and FP16 group scale changed;
codebook, normalizer, fixed metadata, and untouched state remained exact;
fresh reconstruction error was zero; and logical storage remained
2.1207557091 bpp.

## Verification

The joint code entered the V8 release after 79 focused pytest checks. For V9,
the completed status, compact JSON, formal metric values, state contract, and
Git whitespace were re-audited. The paper repository contains the timestamped
full report, plot source, figure, Chinese paper, split LaTeX, and independent
review.
