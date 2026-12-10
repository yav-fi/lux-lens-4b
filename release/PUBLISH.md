# V3.1 release inventory and publication

The corrections live on `prep`. Merge it into `main` through a pull request, then tag the verified merge commit.

## Destinations and assets

- GitHub Release `yav-fi/lux-lens-4b` at `v3.1-update32` for the Harbor ZIP, publication reproduction tar, generation companion, public manifest and SHA-256 sidecars. The archives fit the 2 GiB per-file limit. [GitHub release limits](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)
- Published MIT adapters at the verified revisions. [Manufacturing-aware adapter](https://huggingface.co/yavin/lux-lens-4b-manufacturing-aware-v3.1/tree/71f2b8b1bdff0d7910e1eb35f1f52fc54d18e2b4) · [Nominal-only adapter](https://huggingface.co/yavin/lux-lens-4b-nominal-only-v3.1/tree/a47c9dc402d0a9d105926a5b3341ccb61fb3934e)
- Optional Static Space `yavin/lux-lens-4b-publication` for the interactive report. [Static Space configuration](https://huggingface.co/docs/hub/en/spaces-sdks-static)

The Harbor ZIP has 680 environments. Its 512 training, 24 calibration, 24 legacy development, 24 clearance diagnostic and 96 independent confirmation profiles span 388, 24, 12, 24 and 90 physical pools, respectively. The confirmation cohort measures the registered independent endpoint.

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| Publication reproduction tar | 794265600 | `33776f23c32be9747507f5b9feaf69598f737abf75acbb703ed9c57d4f7a1cc3` |
| Public reproduction manifest | 367180 | `4f08667ff1a4eebb6d202b29c23195cd6dfeb6a6282b1f2de622b8c5d860c1be` |
| Optical-generation companion | 472999455 | `8a44c94865aa0271d7c9ef75e18d304765b99b58a45d2588043953caa6dbeafe` |
| Harbor ZIP | 9966978 | `4c9a613e991d060351eeab3b8a4289e55dd0005f40b8b26136d8f14295e36d8e` |
| Manufacturing-aware portable safetensors | 171037992 | `be5a879c9131e035ea2ced6131175e97a436773c8a6960cc85797b6498ba8074` |
| Nominal-only portable safetensors | 171037992 | `c401fd2d2f02d0a704c9cd230825a349e6980f413f68017639959fbb39472331` |
| Portable PEFT config (both arms) | 9012 | `ae47ba3a20e1895a1fa7b3779ea47c1374727c0618fa293fbb1d4a3711e101ba` |
| Original closed-study tar, private provenance | 794245120 | `ea96b00f65b8733b3be4f1c154b3f2a77d8d48ceb8c440347436f533adc7347c` |

The staged model directories include MIT LICENSE, separate upstream Apache license and Qwen attribution, and SHA256SUMS. The publication tar includes the upstream license and attribution. Keep the original closed tar, adapter-freeze.json and the original standalone scientific-evidence.json local. The publication tar carries the sealed evidence and its public manifest records replacements for the three historical notes. Review the [privacy disclosures](PRIVACY.md) and [third-party terms](../THIRD_PARTY.md) before uploading.

## Merge the prep branch

Run from the current checkout after approving the source and its retained history. If a prep pull request exists, use its URL for `pr` instead of creating another. Wait for required checks and review before merging.

```sh
git switch prep
git fetch origin main prep
git add -A -- README.md THIRD_PARTY.md TECHNICAL_REPORT.md release research site tests/test_v31_release.py
git diff --cached --check
git diff --cached --stat
git commit -m "Finalize Lux Lens V3.1 release licensing and reproducibility"
git push origin prep
prep_sha=$(git rev-parse HEAD)
pr=$(gh pr create --repo yav-fi/lux-lens-4b --base main --head prep \
  --title "Finalize Lux Lens V3.1 release" \
  --body "MIT adapters, recovered hosted replay, publication archive, and all 680 frozen Harbor environments.")
gh pr checks "$pr" --watch
gh pr merge "$pr" --merge --match-head-commit "$prep_sha"
merge_sha=$(gh pr view "$pr" --json mergeCommit --jq '.mergeCommit.oid // empty')
test -n "$merge_sha" || exit 1
git fetch origin main
git merge-base --is-ancestor "$merge_sha" origin/main || exit 1
```

## Publish the approved artifacts

Run after approving the staged contents and sealed-identifier disclosures and checking applicable account terms. Asset files stay outside Git history.

```sh
artifact_dir=outputs/v31/release
tag=v3.1-update32
(
  cd "$artifact_dir"
  shasum -a 256 -c v31-update32-public-reproduction.tar.sha256
  shasum -a 256 -c v31-generation-evidence.tar.gz.sha256
  shasum -a 256 -c v31-harbor.zip.sha256
)
hf auth whoami
gh auth status
gh release create "$tag" --draft --repo yav-fi/lux-lens-4b --target "$merge_sha" \
  --title "Lux Lens 4B V3.1 (update 32)" \
  --notes "Two MIT adapters, 680 frozen Harbor environments, and the publication archives of the V3.1 study." \
  "$artifact_dir/v31-update32-public-reproduction.tar" "$artifact_dir/v31-update32-public-reproduction.tar.sha256" \
  "$artifact_dir/public-reproduction-manifest.json" \
  "$artifact_dir/v31-generation-evidence.tar.gz" "$artifact_dir/v31-generation-evidence.tar.gz.sha256" \
  "$artifact_dir/v31-harbor.zip" "$artifact_dir/v31-harbor.zip.sha256" \
  LICENSE release/models/LICENSE-APACHE-2.0 release/models/QWEN-NOTICE.md

for arm in manufacturing-aware nominal-only; do
  name="lux-lens-4b-${arm}-v3.1"
  (cd "$artifact_dir/huggingface/$name" && shasum -a 256 -c SHA256SUMS) || exit 1
  hf repos create "yavin/$name" --repo-type model --no-private
  hf upload "yavin/$name" "$artifact_dir/huggingface/$name" .
done

gh release edit "$tag" --repo yav-fi/lux-lens-4b --draft=false
```

Publish the optional site from the merged source.

```sh
site_stage=$(mktemp -d /tmp/lux-publication.XXXXXX)
git archive "$merge_sha" site LICENSE | tar -xf - -C "$site_stage"
cp -R "$site_stage/site/." "$site_stage/"
cat > "$site_stage/README.md" <<'SPACE'
---
title: Lux Lens 4B
sdk: static
app_file: index.html
license: mit
---
SPACE
hf repos create yavin/lux-lens-4b-publication --repo-type space --space-sdk static --no-private
hf upload yavin/lux-lens-4b-publication "$site_stage" . --repo-type space --exclude 'site/**'
```

Use the GitHub release tag and the uploaded model commit revisions for public citations.
