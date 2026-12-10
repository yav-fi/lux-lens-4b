# Licensing and third-party notices

Lux-owned adapters, code, documentation, website and task environments are covered by the project [MIT license](LICENSE). Separate upstream works retain their applicable terms.

The pinned Qwen3.5-4B base, including its config, tokenizer, vocabulary, merges and chat template, is Apache 2.0. The release uses a separate copy of the pinned upstream [license](release/models/LICENSE-APACHE-2.0) and [attribution](release/models/QWEN-NOTICE.md). The base-model weights are downloaded upstream. The public reproduction tar redistributes the config and tokenizer files byte-for-byte.

Apache 2.0 Section 4 requires the license copy and preservation of applicable notices, an indication on changed upstream files, and a readable copy of upstream NOTICE material when provided. The pinned Qwen repository has a LICENSE and supplies no separate NOTICE file. Redistributed upstream files are unchanged. The model cards identify the adapters as Lux-trained changes for this base, and the separate attribution identifies the exact source revision. Section 4 permits separate terms on the distributor’s own contributions. [Apache 2.0 Section 4](https://www.apache.org/licenses/LICENSE-2.0#redistribution) · [Pinned Qwen repository](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a)

Reviewed the public Tinker Service Terms, including Sections 1(f), 1(g), 3 and Exhibit A. Third-party model rights follow the upstream terms. The provider publishes a PEFT export and Hub publishing workflow and disclaims ownership of customer LoRA deltas. The release includes Lux deltas and customer evidence. Account-specific, enterprise or grant terms, if any, must be checked by the account owner before release. [Tinker Service Terms](https://thinkingmachines.ai/legal/terms/) · [Checkpoint and export documentation](https://tinker-docs.thinkingmachines.ai/tinker/checkpoints-and-weights/) · [Provider Trust Center](https://trust.thinkingmachines.ai/faq)

Imports installed as dependencies and font files fetched by the browser remain subject to their own licenses. This release does not bundle those dependency distributions.
