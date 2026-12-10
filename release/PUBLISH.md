# V3.1 release inventory and publication

The scientific study is closed. The pending publication consists of these staged files, the source in this checkout, and the interactive site. Hosting names below are proposed. Confirm the destinations and file list before upload.

## Proposed destinations

- GitHub Release `yav-fi/lux-lens-4b` at tag `v3.1-update32` for the Harbor ZIP, closed-study tar, generation companion, their checksums and the original release manifest. The archives fit GitHub Releases’ 2 GiB per-file limit. [GitHub release limits](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)
- Hugging Face model repositories `yavin/lux-lens-4b-manufacturing-aware-v3.1` and `yavin/lux-lens-4b-nominal-only-v3.1`. The authenticated CLI identity is `yavin`. Keep model weights in the model repositories, and keep the reproduction downloads attached to the tagged source release. [Hugging Face storage limits](https://huggingface.co/docs/hub/main/en/storage-limits)
- Hugging Face Static Space `yavin/lux-lens-4b-publication` for the optional public interactive site. The repository keeps the [interactive publication source](../site/index.html). [Static Space configuration](https://huggingface.co/docs/hub/en/spaces-sdks-static)

The SHA-256 table records local bytes. Each adapter directory also has a `SHA256SUMS` list for its metadata and loader.

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| Closed-study tar | 794245120 | `ea96b00f65b8733b3be4f1c154b3f2a77d8d48ceb8c440347436f533adc7347c` |
| Optical-generation companion | 472998471 | `7b2b7e8195f303fcbcc331f47e7cfaf10828e459920dbf599d16382b88a89585` |
| Harbor ZIP | 8090312 | `5a40207e899bbf16f09097f90c4f52c9a48e9e8b6164c748fe04492b4216981b` |
| Manufacturing-aware portable safetensors | 171037992 | `be5a879c9131e035ea2ced6131175e97a436773c8a6960cc85797b6498ba8074` |
| Nominal-only portable safetensors | 171037992 | `c401fd2d2f02d0a704c9cd230825a349e6980f413f68017639959fbb39472331` |
| Portable PEFT config (both arms) | 9012 | `ae47ba3a20e1895a1fa7b3779ea47c1374727c0618fa293fbb1d4a3711e101ba` |

The staged model folders under `outputs/v31/release/huggingface/` each contain a config, safetensors, receipt, card, loader, requirements, license notices and checksums. The closed tar preserves original provider checkpoint identifiers and historical source paths in sealed records. The bundled Qwen tokenizer and chat template are Apache 2.0. Include the staged Qwen attribution and Apache license alongside the GitHub archive. The archive contains no full base-model weights.

## Publish after approval

Run from the repository root after confirming the release tag, destinations, artifact contents, and licensing. The Git commands include source and small raw examples. The ignored `outputs/` directory stays out of source history.

```sh
artifact_dir=outputs/v31/release
(
  cd "$artifact_dir"
  shasum -a 256 -c v31-update32-reproduction.tar.sha256
  shasum -a 256 -c v31-generation-evidence.tar.gz.sha256
  shasum -a 256 -c v31-harbor.zip.sha256
)
hf auth whoami
gh auth status

git add README.md SETTINGS.md TECHNICAL_REPORT.md reproduce.sh site release
git diff --cached --stat
git commit -m "Prepare Lux Lens 4B V3.1 reproducibility release"
git push origin HEAD:main

gh release create v3.1-update32 \
  --repo yav-fi/lux-lens-4b --target "$(git rev-parse HEAD)" \
  --title "Lux Lens 4B V3.1 (update 32)" \
  --notes "Selected adapters, frozen Harbor tasks, scientific reproduction archive, and original optical-generation evidence." \
  "$artifact_dir/v31-update32-reproduction.tar" "$artifact_dir/v31-update32-reproduction.tar.sha256" \
  "$artifact_dir/v31-generation-evidence.tar.gz" "$artifact_dir/v31-generation-evidence.tar.gz.sha256" \
  "$artifact_dir/v31-harbor.zip" "$artifact_dir/v31-harbor.zip.sha256" \
  "$artifact_dir/adapter-freeze.json" "$artifact_dir/scientific-evidence.json" \
  'release/models/LICENSE#Apache 2.0 license text' \
  'release/models/QWEN-NOTICE.md#Qwen base and tokenizer attribution'

for arm in manufacturing-aware nominal-only; do
  name="lux-lens-4b-${arm}-v3.1"
  (cd "$artifact_dir/huggingface/$name" && shasum -a 256 -c SHA256SUMS)
  hf repos create "yavin/$name" --repo-type model --no-private
  hf upload "yavin/$name" "$artifact_dir/huggingface/$name" .
done
```

Publish the site to the proposed Static Space if a standalone public URL is needed.

```sh
site_stage=$(mktemp -d /tmp/lux-publication.XXXXXX)
cp -R site/. "$site_stage/"
cat > "$site_stage/README.md" <<'SPACE'
---
title: Lux Lens 4B
sdk: static
app_file: index.html
license: mit
---
SPACE
hf repos create yavin/lux-lens-4b-publication --repo-type space --space-sdk static --no-private
hf upload yavin/lux-lens-4b-publication "$site_stage" . --repo-type space
```

Once all authorized uploads exist, replace the inventory links in the README and publication appendix with verified release and model URLs. For research citations, use the tagged GitHub release and each model’s uploaded commit revision.
