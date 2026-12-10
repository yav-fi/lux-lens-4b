"""Load a Lux update-32 adapter on its pinned text-only Qwen base."""

import argparse
from pathlib import Path


def load_adapter(adapter):
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    base_id = "Qwen/Qwen3.5-4B"
    revision = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    config = AutoConfig.from_pretrained(base_id, revision=revision).text_config
    # Transformers 5.12.1 maps model.language_model.* in the checkpoint
    # to model.* in Qwen3_5ForCausalLM. The portable PEFT keys use model.*.
    base, info = AutoModelForCausalLM.from_pretrained(
        base_id,
        revision=revision,
        config=config,
        dtype="auto",
        output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError("Pinned Qwen text-model checkpoint did not load exactly")
    tokenizer = AutoTokenizer.from_pretrained(base_id, revision=revision)
    return PeftModel.from_pretrained(
        base, adapter, is_trainable=False
    ).eval(), tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", help="Local PEFT directory or Hugging Face model ID")
    parser.add_argument(
        "prompt", type=Path, help="Text file with a frozen optical user prompt"
    )
    args = parser.parse_args()
    model, tokenizer = load_adapter(args.adapter)
    prompt = [{"role": "user", "content": args.prompt.read_text(encoding="utf-8")}]
    inputs = tokenizer.apply_chat_template(
        prompt,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    print(
        tokenizer.decode(
            output[0, inputs["input_ids"].shape[-1] :], skip_special_tokens=True
        )
    )


if __name__ == "__main__":
    main()
