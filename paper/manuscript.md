# MorphDraft: Transformation-Aware Speculative Decoding for Code Editing

## Abstract

Repeated code edits expose a limitation of retrieval-based speculative decoding: exact token matching can copy existing text, but cannot directly express transformations such as API migration or argument reordering. We present MorphDraft, a decoding prototype that learns symbolic edit rules on the CPU and constructs continuations for GPU verification. The CPU aligns completed target-model statements with their original source, generalizes pairs of edits into rewrite rules, and indexes a transformed copy of the source. The GPU verifies short drafts against its greedy predictions, retaining authority over every output token. No auxiliary draft model or weight training is required. Across eight constructed Python editing cases with five timing repetitions per method, Qwen2.5-Coder-7B-Instruct on an A100 achieves 205.55 generated tokens/s: 1.55× indexed n-gram speculation and 5.01× ordinary greedy decoding. Decode/verification calls fall by 37.9% relative to n-gram speculation, and all measured speculative outputs match their greedy references token-for-token. Gains concentrate on repeated argument reordering; simpler edits favor a cheaper heuristic. The results identify a useful role for online CPU rule induction within speculative decoding.

## 1 Introduction

Code-editing requests often repeat a small transformation across many statements: rename an API, add a keyword argument, or exchange two arguments. A language model may recognize the change, yet ordinary autoregressive decoding still invokes the target model for each generated token. Speculative decoding reduces this sequential work by proposing tokens and verifying them together in a target-model pass [1].

Retrieval-based proposers avoid an auxiliary neural model by copying continuations from available text. Code editing provides abundant reusable source, but a structural transformation can interrupt copying at the same location in every statement. The desired continuation may not appear verbatim in the input or the committed output. Repeatedly rediscovering fragments leaves predictable structure unused.

Our observation is that the target's completed edits supply examples of the missing transformation. Once the model edits two calls to the same API, a symbolic learner can infer how the callee and arguments changed. Applying that rule to the remaining source creates text that ordinary retrieval can exploit. The CPU performs the syntax manipulation; the GPU verifies the tokens. A rule need only predict the target's continuation, because its proposals cannot bypass verification.

MorphDraft implements this separation. It observes committed statements, learns rewrite rules with shared placeholders, and indexes rewritten source. Its verifier follows greedy speculative execution, including correction tokens and rollback of uncommitted KV-cache states. Learning is local to the current request and does not update model weights.

We evaluate the mechanism on eight constructed Python cases. On Qwen2.5-Coder-7B-Instruct with an A100 GPU and Intel Xeon host, MorphDraft raises pooled throughput from 132.52 to 205.55 tokens/s over indexed n-gram speculation. A one-example heuristic reaches 153.24 tokens/s and wins on simpler edits. This comparison exposes both the benefit and cost of richer rule induction.

The contributions are an online symbolic proposer that transforms source into retrievable drafts; a controlled comparison of copying, restricted edit reuse, and generalized rules; and an analysis of acceptance, CPU overhead, and output agreement that explains when the mechanism helps.

## 2 Background and Motivation

### 2.1 Speculative decoding

Inference begins with prefill, which processes the prompt, followed by decoding. Ordinary greedy decoding selects one token per target invocation. A speculative proposer supplies several candidates instead. The target processes the block causally, accepts its longest matching prefix, and supplies a correction at the first mismatch or a bonus token after a fully accepted draft. Uncommitted KV states are discarded before continuing.

Speculation changes the number of sequential model calls, not the editing objective. It is profitable when saved target execution exceeds proposal and verification overhead. Our prototype implements greedy verification; exact stochastic speculative sampling requires a different acceptance procedure.

### 2.2 Why transformation-aware drafts?

Consider replacing `old_send(A, B)` with `client.send(B, A)`. Exact retrieval can reuse fragments, but the new call combines a changed callee with arguments in different positions. Copying a previous edited call carries the wrong argument values. A shared-variable rule represents the structural change and the correspondence between values.

The systems question is whether additional CPU computation produces useful drafts cheaply enough to lower generation time. CPU placement is a design choice for parsing and rewriting; the study does not compare CPU and GPU implementations of the same symbolic algorithm.

## 3 Design

### 3.1 Overview

Figure 1 shows the main execution steps. After prefill, the prototype alternates CPU proposal work with GPU generation or verification. The two do not overlap. Before enough examples exist to learn a rule, ordinary n-gram speculation supplies drafts when possible; otherwise, the target generates the next token normally.

![MorphDraft decoding flow](control-flow.pdf)

**Figure 1.** Main control flow. The CPU learns from committed output and proposes tokens; the GPU verifies and commits them. The middle three steps repeat until termination. Ordinary n-gram retrieval supplies the fallback.

Each request supplies an original Python function, an editing instruction, and an assistant prefix containing a code fence and function header. The learner sees the source and committed output, but does not interpret the instruction or access future tokens. State is request-local: examples, rules, and retrieval indexes are reset between requests.

### 3.2 Running example

Suppose the instruction renames `old_send` and swaps its arguments. The input function contains:

```python
r1 = old_send(alice, msg1)
r2 = old_send(bob, msg2)
r3 = old_send(carol, msg3)
r4 = old_send(david, msg4)
```

After the target commits two edited statements, the CPU has two aligned examples:

```python
r1 = client.send(msg1, alice)
r2 = client.send(msg2, bob)
```

The preserved assignment names identify the source counterparts. Generalizing both pairs together yields:

```text
old_send(A, B) => client.send(B, A)
```

Here `A` and `B` denote matched syntax subtrees. Applying the rule makes `client.send(msg3, carol)` and `client.send(msg4, david)` available in rewritten source. MorphDraft retrieves short token blocks from this text rather than committing whole statements directly. Every draft still passes through the target. This example illustrates the mechanism; it is not an additional measured case.

### 3.3 Learning consistent rules

The CPU parses only newline-terminated generated text, ignoring incomplete trailing statements. The aligner supports single-target assignments to calls in a top-level function. It matches them through unique, preserved assignment names and groups observations by the original API callee.

The latest two examples in each family produce a candidate through joint anti-unification. Source and replacement trees are generalized together: differing subtree pairs become placeholders, and the same pair receives the same placeholder wherever it occurs. This preserves relationships such as argument permutations. Every placeholder in the replacement must be bound by the source match.

A candidate must reproduce all prior observations whose source matches its pattern. A conflict removes the active rule. Consistency with observed examples does not establish correctness on future statements; target verification makes such generalization safe for speculative use.

### 3.4 Rewriting and retrieving

Active rules rewrite a copy of the original AST. Python AST unparsing normalizes formatting. The CPU tokenizes the rewritten text and refreshes its index only when that text changes.

For retrieval, the proposer uses the suffix of the prompt plus committed output. It tries exact n-gram lengths from eight down to two, takes the earliest occurrence on ties, and proposes up to eight following tokens. If the rewritten index supplies no continuation, it falls back to ordinary indexed n-gram lookup over the prompt and committed text. Both paths use the target tokenizer.

Unchanged or isolated-edit requests may never activate a rule. Their decoding can still use ordinary retrieval, but observation adds CPU work. An adaptive policy that disables unproductive learning is future work.

### 3.5 Verifying and committing

The target processes each proposed block in a causal forward pass. It commits the matching prefix followed by its correction or bonus token, subject to EOS and the output limit. It crops uncommitted KV states and appends committed tokens to the output. Only that output updates the learner; rejected drafts never become examples.

With the same target next-token function, logit processing, tie breaking, termination rules, and correct cache rollback, this procedure preserves greedy output [1]. Each accepted token agrees with the target at the current prefix; at the first disagreement, the target supplies the correction. Induction over committed prefixes gives agreement for any proposer. Since numerical execution paths can affect logits, we also check agreement empirically.

## 4 Implementation

The prototype comprises a Python CPU proposer and a custom Transformers decoding loop. The proposer parses statements, induces rules, rewrites source, and returns token IDs. The verifier uses causal logits and crops the Transformers KV cache after verification. All speculative baselines use the same target and verifier. MorphDraft retains the identifier `rules` in code and measurement records.

The implementation handles straight-line Python functions with preserved assignment identifiers. It does not implement general scope analysis, alignment under arbitrary variable renaming, or formatting-preserving rewriting. It reparses a growing prefix and may rebuild the whole source. These operations have no constant-time guarantee or enforced CPU budget, making their scaling behavior an important integration concern.

## 5 Evaluation

We ask three questions: Does transformation-aware drafting improve throughput? Which edits benefit? Do target savings offset CPU overhead while preserving output?

### 5.1 Setup

**Model and hardware.** Qwen2.5-Coder-7B-Instruct runs in BF16 on one NVIDIA A100 80GB PCIe GPU with an Intel Xeon Silver 4210R host, one PyTorch CPU thread, batch size one, and concurrency one. The runtime uses PyTorch 2.11.0+cu130, Transformers 4.57.1, and scaled dot-product attention. It does not use vLLM, tensor parallelism, torch.compile, or CUDA graphs.

**Workloads.** Eight constructed cases cover five families: migration at eight and sixteen calls; argument reordering at both sizes; unchanged source at both sizes; one isolated edit among eight calls; and a twelve-call mixed example with two APIs. Preserved assignment names and a supplied function header simplify alignment. No request reaches the 512-token limit. A smoke study informed the heuristic control, so the cases are not held out.

**Baselines.** Greedy decoding generates one token per call. Indexed n-gram speculation copies continuations. The one-example heuristic copies a changed callee and literal keywords while retaining positional arguments; it supports keyword insertion, deletion, and replacement but not positional reordering. MorphDraft generalizes two examples. The latter two methods share rewritten-source retrieval and ordinary fallback. Their comparison changes both expressiveness and observation count, rather than isolating either.

**Measurement.** Five repetitions per case and method yield 160 requests, in randomized order with seed 42. Separate untimed greedy runs supply references. Timing includes tokenization, index construction, prefill, proposals, learning, verification, synchronization, and rollback, but excludes loading and warmup. Pooled throughput is total generated tokens divided by total wall time. Each method generates 9,015 tokens across forty requests, including EOS and excluding the supplied header. Per-case results are medians over repetitions.

### 5.2 Overall performance

| Method | Tokens/s | Time (s) | Calls |
|---|---:|---:|---:|
| Greedy | 41.05 | 219.59 | 9,015 |
| N-gram | 132.52 | 68.03 | 2,375 |
| Heuristic | 153.24 | 58.83 | 2,005 |
| MorphDraft | **205.55** | **43.86** | **1,475** |

**Table 1.** Pooled throughput and time over forty requests per method. Calls count decoding or verification passes, excluding prefill.

MorphDraft improves throughput by 55.1% over n-gram speculation, 34.1% over the heuristic, and 5.01× over greedy decoding. Relative to n-gram speculation it removes 900 target calls, a 37.9% reduction. These ratios describe the tested workload mix and implementation, not production serving capacity.

### 5.3 Which edits benefit?

![MorphDraft case speedups](case-speedups.pdf)

**Figure 2.** Per-case median throughput relative to indexed n-gram speculation. Values above one indicate improvement. The heuristic wins on simple migration and mixed edits; generalized rules help most with reordering.

On reorder16, MorphDraft reaches 213.32 tokens/s versus 97.05 for n-gram speculation, a 2.20× gain. On reorder8 it reaches 173.91 versus 98.42. Shared placeholders express the argument permutation, whereas the heuristic retains original positional arguments. Longer repetitions offer more opportunities to amortize learning.

For migration, the heuristic is faster: 199.81 versus 194.14 tokens/s on migrate8, and 210.38 versus 206.08 on migrate16. On mixed12 it reaches 172.01 versus MorphDraft's 156.54. It starts after one example and avoids richer generalization. The results favor the cheapest proposer expressive enough for the edit.

Unchanged and isolated-edit controls are approximately 0.9–1.7% slower under MorphDraft than n-gram speculation. They use the same number of target calls, leaving CPU work as overhead. First rules appear after 38 generated tokens for migration, 52 for reordering, and 62 for mixed edits; none activates on the unchanged or isolated-edit controls.

### 5.4 Where does the time go?

Across forty requests, CPU proposal and learning time rises from 0.056 seconds for n-gram speculation to 1.306 for MorphDraft: 1.40 versus 32.66 milliseconds per request. Verification time falls from 66.02 to 40.88 seconds. Approximately 1.25 extra seconds of proposal work therefore accompany 25.14 fewer seconds in verification. These are wall-clock components, not isolated kernel timings.

MorphDraft accepts 7,580 of 10,565 proposed tokens (71.7%), compared with 6,680 of 17,800 (37.5%) for n-gram speculation. Generated tokens per decode/verification call rise from 3.80 to 6.11. Better proposals reduce sequential target calls enough to outweigh the additional CPU work.

### 5.5 Agreement and sensitivity

Every measured speculative output matches its ordinary greedy reference token IDs. Audits check 2,974 verification steps in thirty-two first-repetition traces, accounting, and source hashes. Independent Hugging Face model.generate checks agree with the custom greedy loop on two cases. All six CPU proposer tests pass.

Agreement preserves the target's errors. All eight outputs parse, but only five satisfy the requested AST edits when constant-keyword ordering is ignored. Migration drops an existing retries argument; mixed edits also apply keywords to the wrong API families. All failures remain in the primary timing results. Generated code is not executed, so agreement does not establish functional correctness.

Repetitions reduce timing noise but do not create independent tasks. A descriptive bootstrap resamples the five families, keeping related cases together. With 20,000 resamples, the median-time speedup is 1.549 with a 95% percentile interval of 1.084–1.881 over n-gram speculation; against the heuristic it is 1.340 with interval 0.941–1.807. These intervals describe workload-mix sensitivity within this small study, not real-repository generalization.

## 6 Discussion and Limitations

**Serving integration.** A possible vLLM integration would extend its speculative proposer while retaining engine-managed scheduling, acceptance, and KV state [9]. Requests need isolated source, output, rules, and indexes; an adapter must receive or extract source explicitly. Batching, preemption, cancellation, and CPU–GPU synchronization require engineering. There is no implemented vLLM integration or measured CPU/GPU overlap. The next evaluation should compare ordinary decoding, built-in n-gram speculation, and MorphDraft within the same engine across concurrency levels.

**Scope.** The study covers one target and hardware configuration, greedy generation, and eight short constructed cases with convenient alignment. Real-repository edits, longer contexts, multiple languages and targets, stochastic sampling, and energy remain untested. Direct comparisons with released retrieval and edit-oriented systems, and ablations separating rule induction from rewriting and indexing, are still needed. The evidence supports the tested mechanism, not state-of-the-art performance or novelty of its individual components.

## 7 Related Work

Speculative decoding separates proposal from target verification [1]; MorphDraft changes the proposer while using the standard greedy argument. CopySpec reuses repeated context [2], SAM Decoding uses suffix automata [3], and Cacheback constructs drafts with n-gram caches [4]. AdaPLD broadens lexical reuse through adaptive retrieval and branched hypotheses [8]. Our local n-gram baseline is not a direct evaluation against these systems.

EfficientEdit combines source reuse with edit-oriented drafts and verification [5]. EditLord extracts transformation rules for code editing using language models [6]; Getafix learns generalized fix patterns through anti-unification [7]. MorphDraft investigates rules induced symbolically from the current target generation, applied on the CPU to create retrieval text, with every token verified by the unchanged target. These established components motivate broader comparisons of the combined mechanism.

## 8 Conclusion

MorphDraft turns completed edits into CPU-generated drafts for GPU verification. On eight constructed cases it raises pooled throughput from 132.52 to 205.55 tokens/s over n-gram speculation while preserving tested greedy outputs. Repeated argument permutations provide the strongest gains; simple and non-repetitive edits expose the cost of richer learning.

## References

[1] Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast Inference from Transformers via Speculative Decoding. ICML, 2023. https://arxiv.org/abs/2211.17192

[2] Razvan-Gabriel Dumitru, Minglai Yang, Vikas Yadav, and Mihai Surdeanu. CopySpec: Accelerating LLMs with Speculative Copy-and-Paste Without Compromising Quality. 2025. https://arxiv.org/abs/2502.08923

[3] Yuxuan Hu et al. SAM Decoding: Speculative Decoding via Suffix Automaton. ACL, 2025. https://aclanthology.org/2025.acl-long.595/

[4] Zhiyao Ma, In Gim, and Lin Zhong. Cacheback: Speculative Decoding With Nothing But Cache. EMNLP, 2025. https://arxiv.org/abs/2511.21699

[5] Peiding Wang et al. EfficientEdit: Accelerating Code Editing via Edit-Oriented Speculative Decoding. ASE, 2025. https://arxiv.org/abs/2506.02780

[6] Weichen Li, Albert Jan, Baishakhi Ray, Junfeng Yang, Chengzhi Mao, and Kexin Pei. EditLord: Learning Code Transformation Rules for Code Editing. ICML, 2025. https://proceedings.mlr.press/v267/li25al.html

[7] Johannes Bader, Andrew Scott, Michael Pradel, and Satish Chandra. Getafix: Learning to Fix Bugs Automatically. OOPSLA, 2019. https://arxiv.org/abs/1902.06111

[8] Runheng Liu, Jincheng Xie, Wen Hu, Xingchen Xiao, and Heyan Huang. AdaPLD: Adaptive Retrieval and Reuse for Efficient Model-Free Speculative Decoding. 2026. https://arxiv.org/abs/2606.05742

[9] vLLM contributors. Speculative Decoding. Documentation, accessed December 1, 2026. https://docs.vllm.ai/en/latest/features/speculative_decoding/

