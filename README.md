# MorphDraft

**Transformation-Aware Drafting for Speculative Decoding with CPU Learning and GPU Verification**

MorphDraft learns repeated code edits from a language model's already committed output. The CPU generalizes symbolic edit rules, rewrites known source code, and proposes continuations. The GPU target verifies every proposed token. There is no additional neural drafter or weight training.

[Read the paper PDF](paper/MorphDraft-paper.pdf) · [Paper source](paper/manuscript.md) · [Measured results](research/gpu_experiment/7b_measured/summary.json) · [Benchmark implementation](research/gpu_experiment/benchmark.py)

## Measured result

| Approach | How the edit is produced | Pooled measured throughput | Decode or verification calls |
|---|---|---:|---:|
| **GPU does the whole edit (ordinary greedy)** | Target LLM generates every token individually | **41.05 tokens/s** | 9,015 |
| **CPU n-gram drafting + GPU verification** | CPU proposes copied token sequences | **132.52 tokens/s** | 2,375 |
| **CPU simple edit heuristic + GPU verification** | CPU applies a pattern after one example | **153.24 tokens/s** | 2,005 |
| **MorphDraft CPU rules + GPU verification** | CPU generalizes transformations from completed edits | **205.55 tokens/s** | **1,475** |

MorphDraft delivers **55.1% higher pooled throughput than indexed n-gram** on eight constructed code-editing cases, with five timing repetitions and four methods: 160 measured requests. All outputs match ordinary greedy reference token IDs. The target model is Qwen2.5-Coder-7B-Instruct in BF16, on an NVIDIA A100 80GB PCIe GPU with an Intel Xeon Silver 4210R host CPU, batch size and concurrency one.

![MorphDraft measured results](paper/results.png)

This is a restricted mechanism study, not a production vLLM benchmark. The one-example heuristic wins on simpler edits; unchanged and isolated-edit cases show small slowdowns. Token agreement preserves the target's mistakes: only five of eight cases satisfy the requested AST edits when constant-keyword ordering is ignored. There are no NVIDIA CPU measurements, stochastic-sampling results, or claims of established novelty.

## How it works

1. **Observe completed edits.** Match statements the model has finished generating to their original versions using unchanged assignment names.
2. **Learn the repeated pattern.** Compare two edits of the same API to identify a reusable transformation, such as renaming a function, adding an argument, or swapping arguments.
3. **Check the rule.** Confirm that the transformation reproduces earlier matching edits. Discard it if new observations conflict.
4. **Draft upcoming code on the CPU.** Apply the learned rules to a copy of the original code, convert it into tokens, and retrieve short continuations using indexed n-gram matching. Use ordinary n-gram matching when the transformed source provides no draft.
5. **Verify on the GPU.** Check each draft against the target model’s greedy predictions. Accept the matching tokens, use the model’s correction at the first mismatch, and discard unused attention-cache (KV) states.

The prototype currently handles Python functions containing simple sequences of assignments. It uses Python abstract syntax trees (ASTs) to analyze and rewrite code, which standardizes formatting. Matching edits across more complex programs remains future work. The implementation and saved results use the name `rules` for MorphDraft to preserve benchmark reproducibility.

## Decoding control flow

MorphDraft operates during decoding, after prompt prefill. The current prototype alternates CPU proposal work and GPU execution; it does not overlap them.

```mermaid
flowchart TD
    A["Editing instruction and original source"] --> B["GPU: prefill prompt"]
    B --> C["CPU: inspect committed output<br/>Initially empty"]
    C --> D["Align completed assignments with source<br/>Learn and validate rules when examples exist"]
    D --> E{"Draft available from<br/>rewritten-source index?"}
    E -- Yes --> F["Propose up to 8 tokens"]
    E -- No --> G["Try ordinary indexed n-gram retrieval"]
    G --> H{"Fallback draft available?"}
    H -- Yes --> F
    H -- No --> I["GPU: ordinary next-token prediction"]
    F --> J["GPU: verify draft against greedy predictions"]
    J --> K["Commit matching prefix and target correction<br/>or bonus token; discard unused KV states"]
    I --> L["Update committed output"]
    K --> L
    L --> M{"EOS or output limit?"}
    M -- No --> C
    M -- Yes --> N["Return output"]
```

Only completed, committed statements teach the rule learner. Unverified drafts never become training examples. On a mismatch, tokens after the matching prefix are discarded and the target supplies the correction. An entirely accepted draft can also produce one extra target token. These steps are implemented in [the decoding loop](research/gpu_experiment/benchmark.py) and [CPU proposer](research/gpu_experiment/proposers.py).

## Worked example

Suppose the instruction is: **replace `old_send` with `client.send` and swap its two positional arguments.** This is an illustrative example, not an additional measured benchmark.

Original source:

```python
def send_messages():
    r1 = old_send(alice, msg1)
    r2 = old_send(bob, msg2)
    r3 = old_send(carol, msg3)
    r4 = old_send(david, msg4)
```

During decoding, the target first commits two completed edits, potentially using ordinary n-gram speculation along the way:

```python
    r1 = client.send(msg1, alice)
    r2 = client.send(msg2, bob)
```

The CPU matches `r1` and `r2` to their original assignments. It generalizes the two pairs together, retaining the relationship between arguments in the original and edited calls:

```text
Original pattern:  old_send(A, B)
Edited pattern:    client.send(B, A)
```

Here `A` and `B` are placeholders for syntax subtrees. The CPU applies this rule to a copy of the source, making the remaining transformed statements available for retrieval:

```python
    r3 = client.send(msg3, carol)
    r4 = client.send(msg4, david)
```

MorphDraft does not commit these entire lines directly. It tokenizes the rewritten source and retrieves short drafts matching the current output suffix, up to eight tokens at a time. The GPU checks each draft, accepting only the prefix that matches its own greedy choices. This can reduce sequential model calls while preserving the model's behavior, including any editing mistakes.

## Integration with an inference engine such as vLLM

**Status: proposed integration, not implemented or benchmarked.** MorphDraft currently runs in a custom Transformers loop. Its natural integration point is a speculative token proposer within an inference engine. vLLM documents [speculative decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/), including n-gram methods and experimental custom speculators; this provides a potential extension path, not evidence of drop-in compatibility.

An integration would need to:

1. Maintain isolated per-request source code, committed output, observed edits, rules, and retrieval indexes. The current benchmark supplies the original source separately; a serving adapter would need an explicit way to receive or extract it.
2. Feed only committed target tokens back into the CPU learner and return draft token IDs to the engine's speculative verification path.
3. Use the engine's scheduler, acceptance logic, and KV-cache management rather than copying the prototype's Transformers cache-cropping calls.
4. Handle batching, request preemption and cancellation, tokenizer boundaries, and CPU-to-GPU synchronization. Bound proposal work so CPU parsing and rewriting do not stall other requests.
5. Start with greedy decoding, then evaluate correctness and performance against the same engine with speculation disabled and with its built-in n-gram proposer. Stochastic sampling requires an appropriate speculative acceptance procedure beyond the prototype's greedy verifier.

CPU/GPU overlap and adaptive draft lengths are possible future optimizations. Their benefit must be measured, along with request latency, acceptance rates, CPU overhead, and throughput at realistic concurrency. The reported 1.55× gain over indexed n-gram speculation is specific to the existing batch-one Transformers experiment and is not a vLLM speedup claim.

## Repository contents

- `paper/`: manuscript, PDF, figure, paper builder, and family-bootstrap analysis.
- `research/gpu_experiment/`: CPU proposers, GPU verifier, task generator, tests, audits, final measurements, and separately labeled smoke runs.
- `research/gpu_experiment/7b_measured/source_snapshot/`: **unchanged code that produced the measured results**, identified by protocol hashes.
- `research/edit_rule_proof.py`: shared-hole symbolic rule implementation.
- `research/`: earlier research pilots, including negative results and simple heuristic controls. These earlier studies are not pooled with the final GPU experiment.
- `scripts/`: pinned checkpoint downloader, family-bootstrap analysis, and artifact verification.
- `artifacts/`: original experiment archives. Model weights and downloaded tokenizers are excluded; model revisions are retained.

## Verify saved results without a GPU

From the repository root, with Python 3.11 or later:

```sh
python scripts/verify_artifacts.py
python research/gpu_experiment/test_proposers.py
python research/gpu_experiment/audit.py
python scripts/family_bootstrap.py
```

These checks validate existing results and CPU proposer behavior. They do not run new GPU timing experiments. Historical pilot scripts under `research/` retain their original host paths and are archival; the supported portable rerun entry point is the GPU benchmark below.

## Run a new GPU experiment

Create a separate Python environment and install a CUDA-compatible PyTorch build matching your system. The measured runtime used PyTorch 2.11.0+cu130 and Transformers 4.57.1. Install the remaining dependencies:

```sh
python -m pip install -r requirements.txt
python scripts/download_model.py --model 7b --output models/qwen-coder-7b
python research/gpu_experiment/benchmark.py --model 7b \
  --model-path models/qwen-coder-7b --repeats 5 \
  --output-dir runs/7b-new
```

The downloader fetches the pinned public model from Hugging Face. It can require substantial disk space. The benchmark itself loads only local files. Use `--smoke --repeats 1` for a four-case check, or `--model small` with a separately downloaded small checkpoint for development. The full paper result uses the 7B checkpoint, not the small model.

The portable runner differs from the frozen measured source only in environment/path handling, output-directory protection, input checks, and CPU identification. It refuses existing output directories so it cannot overwrite the saved measurements. The proposer and verifier algorithm are unchanged. Portable-run timing has **not** been remeasured for this publication package.

To analyze a new run:

```sh
python -c "import sys; from pathlib import Path; sys.path.insert(0,'research/gpu_experiment'); from analyze import analyze; analyze(Path('runs/7b-new'))"
python -c "import sys; from pathlib import Path; sys.path.insert(0,'research/gpu_experiment'); from audit import audit; audit(Path('runs/7b-new'))"
```

## Rebuild the paper

```sh
python -m pip install -r requirements-paper.txt
python paper/build_paper.py
```

The PDF builder uses DejaVu fonts from `/usr/share/fonts/truetype/dejavu` (on Debian/Ubuntu, install `fonts-dejavu-core`). Figures read the saved measured summary; they do not rerun inference.

## Provenance and third-party material

`ARTIFACT_MANIFEST.json` records package file hashes. The original protocol and source hashes are preserved within each measurement directory; original archive manifests describe the original snapshots, not the portable packaging changes. `PORTABILITY.md` explains the distinction.

The earlier HumanEval-derived pilot includes its upstream MIT license in `research/HUMANEVAL_LICENSE.txt` and dataset provenance in `research/dataset_source.json`. Model weights remain subject to the upstream model's license and are downloaded separately. This repository does not assign a new license to third-party material.
