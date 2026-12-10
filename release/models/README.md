# Lux Lens 4B portable adapters

[Manufacturing-aware adapter](https://huggingface.co/yavin/lux-lens-4b-manufacturing-aware-v3.1/tree/71f2b8b1bdff0d7910e1eb35f1f52fc54d18e2b4) · [Nominal-only adapter](https://huggingface.co/yavin/lux-lens-4b-nominal-only-v3.1/tree/a47c9dc402d0a9d105926a5b3341ccb61fb3934e)

Each staging directory contains the untouched exported PEFT config and safetensors, a public checksum receipt linked to the original per-arm receipt, a SHA-256 list, a model card, a loader, and license notices. See [publication instructions](../PUBLISH.md) for destinations and the staging location.

```sh
uv pip install 'torch==2.12.0' 'transformers==5.12.1' 'peft==0.18.1'
python release/models/load_adapter.py /path/to/portable /path/to/prompt.txt
```

For loading without generation, call `load_adapter(path_or_repo_id)`. Use the base and tokenizer at revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. This loader is for the text-only model layout. A task's Harbor instruction includes its frozen user prompt followed by a file-submission directive. Use just the user prompt for reproduction. The example decodes greedily for convenience. Registered unrestricted evaluation sampled with temperature 1, top-p 1, matched per-completion seeds and a 64-token cap. Local factor checks establish a lossless conversion. The recorded evaluation used the selected hosted samplers and different runtime kernels may change sampled responses.

The Lux-trained adapter weights, loader and documentation are MIT licensed. The pinned Qwen base and bundled tokenizer snapshot carry [Apache 2.0 terms](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a). The original Qwen license and attribution accompany the staged adapters as separate files.
