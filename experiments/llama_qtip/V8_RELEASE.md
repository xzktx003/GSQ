# V8 reproducibility snapshot

This branch is the executable companion to paper V8.  It preserves the
matched Llama-3.1-8B comparison between two adaptation coordinates of the same
2-bit block-scaled Vector-GSQ checkpoint:

1. local discrete assignment switches; and
2. continuous input-group scale updates.

The paper evidence is represented by these compact result records:

- `experiments/results/20260828_031157_llama3_1_8b_matched_structure_aware_vector_gsq_complete.json`
- `experiments/results/20260828_162226_llama3_1_8b_text_teacher_only_assignment_complete.json`
- `experiments/results/20260828_192042_llama3_1_8b_matched_task_group_scale_complete.json`

## Main entry points

- `run_llama3_1_8b_matched_vector_assignment_chain_local.sh` builds the
  matched Vector-GSQ anchor and assignment-adapted endpoint.
- `run_llama3_1_8b_text_teacher_only_assignment_local.sh` runs the
  supervision ablation without task examples in optimization or selection.
- `run_llama3_1_8b_matched_task_group_scale_local.sh` trains only deployable
  group scales from the same anchor.
- `build_matched_llama_assignment_cache.py` extends the matched FineWeb/C4
  cache while verifying tokenizer equivalence and disjoint guard rows.

Model, checkpoint, cache, GPU, memory threshold, result root, and run ID are
environment-overridable.  The launchers intentionally do not contain
credentials.  Checkpoints and token caches are excluded from Git because they
are multi-gigabyte runtime artifacts.

## Forward candidate

`run_llama3_1_8b_joint_scale_assignment_local.sh` and the joint mode in
`calibrate_task_local_assignments.py` are included as the next method candidate
motivated by the V8 review.  They are not counted as V8 evidence until their
formal result is complete and uploaded with the next paper version.

## Verification

The release gate ran 79 focused pytest checks covering cache identity,
task-split disjointness, group-scale folding, local assignment projection,
joint parameterization, launch contracts, logical checkpoint evaluation, and
formal metric wiring.  Python and shell syntax plus Git whitespace checks also
passed.  PDF compilation is tracked in the paper repository and was unavailable
on the current host.
