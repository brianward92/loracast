# The buyer has to sell the decision, too

*Opus 5.5 and Fable 5.2 in LoRACast · December 20, 2026*

A retailer has a full shelf. Giving a new product a slot means dropping
another one. Both extractors explained why that makes the incumbent the
supplier's real competition.

Fable followed the decision into the buyer's next meeting. The buyer has
to justify the swap to management. A supplier can help by giving the buyer
a credible comparison of sales and margin for the two products. Even a
buyer who likes the new product needs a case they can defend.

**What will the person I persuade have to explain to someone else?** That
question travels well beyond retail. It's the kind of reasoning LoRACast
aims to teach. Both answers in this example earned a strong grade. Neither
needed a stock closing sentence.

This study compared extracted training examples. The [LoRA ablation](#the-lora-ablation)
below would test whether a student model learns to make that move on an
unseen problem. No adapters were trained for this comparison.

## What improved?

We matched **1,326 episodes** from [seven shows](../README.md#podcasts-in-the-study)
published April 1 through December 20, 2026. The counts include empty
results. Both extractors produced at least one pair on 1,307 episodes.

The [example registry](../loracast/ingest/registry_default.toml) links to
each show's RSS feed. The feeds can change, so they identify the sources
without preserving the exact set of episodes we reviewed.

| Measure | Opus 5.5 | Fable 5.2 |
| --- | ---: | ---: |
| Retained Q&A pairs | 5,927 | 6,559 |
| Mean answer length in Gemma tokens | 176.7 | 176.4 |
| Strong examples in 210 random selections per model | 99 (47.1%) | 132 (62.9%) |
| Usable without substantive edits, including strong | 182 (86.7%) | 185 (88.1%) |
| Wins on 189 shared lessons | 52 | 87 |
| Final sentence opens with “The implication is” | 443 (7.5%) | 3,546 (54.1%) |

The clearest difference was **how often a usable answer was strong**.
Among usable examples, the reviewer graded 71% strong for Fable and
54% strong for Opus. Fable supplied 33 more strong examples in the
random selections, while the difference in usable examples was only
three. Its 632 additional pairs across the corpus can include different
ways of asking about an existing idea.

Of the 189 comparisons, 50 were ties. Fable won 87 of the 139 decisions
(62.6%) and 46.0% of all comparisons. In the 78 comparisons where
neither answer used the stock ending, Fable won 38, Opus won 19 and 21
tied. That subgroup was selected after reading the results.

The repeated ending is a style problem. A model can learn a verbal habit
even when the underlying reasoning is good. We measured the first three
words of the final sentence after lowercasing and removing punctuation,
using pySBD 0.3.4 with English segmentation. The grade assessed the
substance separately.

## How the comparison worked

| Setting | Production | Side-by-side comparison |
| --- | --- | --- |
| Requested model | `claude-opus-5-5` | `claude-fable-5-2` |
| Backend | Claude Code CLI | Claude Code CLI |
| Effort | `high` | `high` |
| Context window where recorded | 1M | 1M |
| Target and cap per episode | 3 strong pairs, at most 10 | Same |

The [runner](../loracast/extract/run.py) combined a shared extraction
specification with the episode metadata and transcript available at
the time of each [CLI backend](../loracast/extract/backends.py) call. It used
`claude -p` with `--output-format json`, the explicit model and effort.
The extractor set no sampling seed or temperature. The baseline spec's
SHA-256 is `0fc96b075919bccd148861b03783d35f02db3499700a619a3a61cccba6676e82`.
Retrieve it with
`git show 7f6aeee3b919470cfbbebfcb702306fadfa4e01b:loracast/extract/prompt.md`.

The jobs ran on different dates. Available CLI records span versions
2.1.281, 2.1.316, 2.1.341 and 2.1.353. Older rows lack some metadata,
including context size on 641 Fable results. The catalog identifies the
requested model. A CLI fallback can change which model finishes a reply.

As a check, we matched saved replies to both CLI sessions for 896
episodes. The complete user prompts differed on 25, and two more had a
fallback to Opus 4.8. Among the 869 with identical user prompts and the
requested final models, 118 had a reviewed shared lesson. Fable won 56,
Opus won 36 and 26 tied. CLI system context could still differ.

### Two views of quality

One AI reviewer in Codex graded both draws with model labels concealed
and sides randomized. Writing style can reveal the author. The study
didn't record a separate reviewer model version or effort setting.

1. **Random examples.** Sample within each of 21 show-by-quarter groups.
   The first draw took four episodes per group from 1,243 eligible
   episodes. The second took six per group from 1,000 remaining after
   tighter source checks and prior reviews. Each side contributed one
   uniformly selected pair per episode, giving 420 grades. The NumPy
   sampling seeds were `2026122001` and `34199027`.
2. **Shared lessons.** In the first draw the reviewer also identified
   questions addressed by the same core explanation and compared one
   linked example per episode. The second draw favored linked questions
   while preserving each side's uniform selection probability. The
   reviewer found 105 shared lessons and set aside 21 different topics.
   The two views overlap. The pooled results describe the samples.

The reviewer checked relevant transcript passages, including qualifiers,
numbers and dates. A strong pair had to stand alone and carry a supported
causal argument through a concrete example to a useful consequence.
Fidelity came first, then explanatory value and economy. The transcript
was the reference for support. A fact repeated by both models could still
be wrong in the source.

### Analysis models

* **Topic matching.** `BAAI/bge-small-en-v1.5` at
  `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, run in MLX, supplied
  normalized embeddings with a 512-token limit. We averaged question
  and answer cosine similarities, then found a one-to-one assignment
  maximizing the sum of positive margins above 0.765.
  We tuned on 42 episodes. On 42 others, 174 of 182 predicted links
  agreed with the reviewer, who had identified 178 links.
* **Source checks.** We tried `cross-encoder/nli-deberta-v3-base` at
  `6c749ce3425cd33b46d187e45b92bbf96ee12ec7` with the quantized ONNX
  model and a 512-token limit. Its mean score was close to chance at
  distinguishing examples flagged by the reviewer. It had no grading role.
* **Length.** The tokenizer for `mlx-community/gemma-4-26b-a4b-it-4bit`
  at `0d77464eeb233a2da68ebf9d7dc4edaac7db956d` counted each saved
  question and answer separately, without chat formatting or special
  tokens. These counts measure the text available for training.

## What did the extra reasoning cost?

For 684 episodes both results recorded usage. We counted the retained
extraction once per episode, including empty results. The CLI totals cover
the whole request, which can produce several pairs.

| Average per episode unless stated | Opus 5.5 | Fable 5.2 |
| --- | ---: | ---: |
| Total input tokens, including cache writes and reads | 27,862 | 34,443 |
| Output tokens, including thinking | 3,585 | 4,647 |
| Thinking tokens within that output | 1,987 | 2,792 |
| API equivalent in USD | $0.199 | $0.454 |
| API equivalent per retained pair | 4.58¢ | 9.28¢ |

The CLI estimated $136.26 for 2,973 Opus pairs and $310.36 for 3,346
Fable pairs. Comparable saved answer lengths can hide very different
generation costs. At this workload Fable cost about twice as much per
retained pair. That makes a stronger case for keeping a comparison stream
on new episodes than for regenerating the full archive.

We checked those estimates against [Anthropic's standard API prices](https://platform.claude.com/docs/en/about-claude/pricing)
on December 20, 2026. Per million tokens, Opus used $4 for uncached
input, $8 for one-hour writes, $0.20 for cache reads and $20 for output.
Fable used $8, $16, $0.20 and $40 respectively. All recorded writes in
this subset were one-hour writes. The totals retain the CLI's estimates
for two requests with model fallback. An API equivalent estimates the
value of this particular CLI workload. Subscription limits are separate.

## What happened after the prompt change

The [revised prompt](../loracast/extract/prompt.md) asks whose options
change, which constraint matters and what happens as a result. It lets
the writer put that consequence wherever the argument needs it. It also
asks the writer to stop at the evidence and remove canned conclusions.
The original results above all predate this change.

The first run with the revision covered **153 March 2026 episodes** on
Fable 5.2 High with CLI 2.1.353. All 153 produced pairs. Of 828 answers,
**zero** began their final sentence with “The implication is.” The most
common three-word opening occurred just 12 times (1.4%). Mean answer
length was 158.2 Gemma tokens. The revised spec's SHA-256 is
`cf4c95767593d3d03dbcd45b6f1a2be65a2754667456297e5ac7d0a46ebeeb32`.
The March Opus results used the original spec, so we excluded this month
from the head-to-head study.

To isolate the edit, keep the model, effort and exact input text fixed
and vary the spec on the same held-out episodes. Keep outputs in separate
version directories. Compare the frequency of the most common final
sentence openings as well as the named phrase. Blindly check whether
the consequence follows from the evidence and changes the reader's
understanding. A new stock phrase or an invented next step would defeat
the purpose. Comparing different publication months alone cannot
establish the effect of a prompt.

## The LoRA ablation

**Proposed experiment.** Does changing the source of supervision improve
reasoning on new problems at a fixed answer-token budget?

| Arm | What the student sees |
| --- | --- |
| Base | Unmodified Gemma 4 26B A4B IT, MLX 4-bit |
| Opus | One adapter trained on Opus examples |
| Fable | One adapter trained on Fable examples |
| Selective mix | Opus with reviewed Fable substitutions and additions, one version per lesson |

1. **Freeze the episode split.** Pair-level splitting put 586 of 608
   Opus test pairs and 652 of 670 Fable test pairs in episodes also seen
   in training. Screen suspect sources, later fetches, duplicates and
   near-duplicates first. Require both models to have examples. Use
   [`assign_split`](../loracast/train/build_dataset.py) with
   `podcast:{podcast_slug}:{episode_id}`, seed 42 and 70/20/10 ratios.
   Preserve the pair index for tracking. This is a proposed manifest.
   The default builder splits on individual pairs. The
   [grouped option](../README.md#keep-related-episodes-together) also
   keeps detected repeats in a single split. Recount the resulting groups
   before using that option for a new comparison.
2. **Match the training budgets.** The resulting 1,195 episodes split
   into 815 train, 239 validation and 141 test. Training contains 646,666
   Opus and 713,234 Fable raw answer tokens. Review 50 candidate swaps
   and 57 candidate additions within training. Recount supervised tokens
   after chat formatting and length filtering. Target about 600,000 per
   adapter, lowering all arms to the smallest feasible budget if needed.
3. **Hold the recipe fixed.** Use the same pinned Gemma checkpoint,
   episode pool, show and quarter balance, curation time and validation
   rule. Start from the [LoRA configuration](../loracast/train/lora_default.yaml)
   with rank 16, dropout 0.05, learning rate `1e-5`, 2,048-token sequences
   and prompt masking. Run each adapter with the same three training
   seeds. Keep the split fixed. Match actual supervised token counts
   across runs and record the effective settings. The current
   [training runner](../loracast/train/run.py) passes `--seed` to the
   dataset builder. Set the optimizer run's random seed separately in
   the trainer.
4. **Test transfer.** Write independent questions for the 104 test
   episodes outside the substantive review draws. Include new situations
   with the same underlying constraint. Mask system identities and
   randomize order. Score whether each answer identifies the constraint,
   explains the next decision and respects the evidence. Compare against
   Opus by episode, report ties and uncertainty across episodes and seeds,
   and count unsupported claims and formulaic endings separately.
5. **Check style sensitivity.** Run the [evaluator](../loracast/train/eval_score.py)
   on both sets of held-out answers with explicit filtered test files.
   Report assistant-token loss, scored examples and skips for every arm
   on each reference set. A gain confined to one writer's style leaves
   the transfer question open.

Set the minimum worthwhile gain before opening the test results.
Expand historical extraction only if the improvement on independent
questions holds across seeds with source support intact. If the selective
mix performs as well at lower cost, use it.
