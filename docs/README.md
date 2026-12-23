# LoRACast documentation

Start with the [installation instructions](../README.md#install) and
[quickstart](../README.md#quickstart) to take a feed from RSS to a scored
LoRA adapter.

## Opus 5.5 vs. Fable 5.2

[**The buyer has to sell the decision, too**](opus-fable-ablation.md)
follows a retail buyer from a crowded shelf to a meeting with management.
It asks what makes one explanation more useful than another when both
get the facts right.

The study covered 1,326 episodes from [seven shows](../README.md#podcasts-in-the-study).
In a sample of 210 episodes, one AI reviewer gave a strong rating to 63%
of Fable examples and 47% of Opus examples. Fable cost about twice as
much per retained pair.

| Question | Where to look |
| --- | --- |
| Which explanation did the reviewer prefer on shared topics? | [Results and ties](opus-fable-ablation.md#what-improved) |
| How were the models configured and graded? | [Model settings and masked review](opus-fable-ablation.md#how-the-comparison-worked) |
| Why did answers of similar length cost different amounts to generate? | [Token usage and API equivalents](opus-fable-ablation.md#what-did-the-extra-reasoning-cost) |
| Would a student model learn to apply the reasoning elsewhere? | [Proposed LoRA ablation](opus-fable-ablation.md#the-lora-ablation) |

More than half of Fable's answers opened the final sentence with the
same three words. The [prompt follow-up](opus-fable-ablation.md#what-happened-after-the-prompt-change)
explains how we revised the instructions and what we saw in 828 answers
from a different set of episodes.

## Source registry

See the [packaged examples](registry.md#study-feeds) or use the
[registry reference](registry.md) to configure your own local sources.
The [worked examples](registry.md#worked-example)
show how to configure a publisher with its own transcript pages and a
video-first show. The [key reference](registry.md#every-key) lists defaults
and requirements for each source.

## Pipeline design

The [design notes](writeup.md) explain how LoRACast
[resumes ingestion](writeup.md#ingest), [keeps model comparisons separate
from production](writeup.md#extract) and [scores the assistant's answer](writeup.md#train-and-eval).
For the commands that track coverage and replace older extractions, see
the [catalog guide](../README.md#catalog).
