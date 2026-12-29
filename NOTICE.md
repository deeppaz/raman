# Third-party material

The task sets in `tasks/` (train pool and frozen evaluation sets) contain
functions derived from these sources, mutated by the rules in `tasks/mutate.py`:

- **TheAlgorithms/Python**, commit `dd4b2656806e64d1c28301ded3b5c4d863de76db`
  (2020-12-28). MIT License, Copyright (c) 2016-2020 The Algorithms.
  https://github.com/TheAlgorithms/Python
- **MBPP** (Mostly Basic Python Problems), `mbpp.jsonl` from
  google-research/google-research. Dataset licensed CC BY 4.0, repository
  Apache-2.0. Austin et al., "Program Synthesis with Large Language Models"
  (2021). https://github.com/google-research/google-research/tree/master/mbpp

The pretraining corpus (permissively licensed Python from PyPI, see
`docs/phase2.md`) is not included in this repository.

Exam 2 (`tasks/frozen_hard/`), converted to referee tasks by `tasks/hard_tier.py`:

- **DebugBench**, Python subset, thunlp/DebugBench. Apache-2.0. Tian et al.,
  "DebugBench: Evaluating Debugging Capability of Large Language Models" (2024).
  Problems originate from LeetCode. https://github.com/thunlp/DebugBench
- **HumanEvalPack / HumanEvalFix**, Python, bigcode-project/octopack. MIT
  License, Copyright (c) 2023 Muennighoff. Built on OpenAI HumanEval (MIT).
  https://github.com/bigcode-project/octopack
