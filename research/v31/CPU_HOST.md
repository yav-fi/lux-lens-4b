# V3.1 second CPU host

Run the provisioning commands only after the project, VM and cloud budget have
explicit authorization. Use an existing billed Google Cloud project with
Compute Engine and IAP access, permission to create the listed network
resources, and quota for 24 C4 vCPUs in `us-central1`. The worker receives
source, the training lineage audit and no optical evaluation assets or model
credentials. An existing second machine can start at installation and replay.

## Work and cost

Keep confirmation scoring and training indices below 900 on the Mac. Assign
indices 900–1199 to the second host. Start with 180 proposals, 60 each for
shape and reversal, and 30 each for alignment and clearance disagreement.
The current qualified pool inventory warrants the extra shape and reversal
weight. If the roster still needs coverage, the next 180 proposals use the
same mix at disjoint indices 1200–1499. Reassign any unused slots only after
checking the manifests on both machines. The parity replay is in a separate
workspace and never imported.

A `c4-standard-24` in Iowa is $1.18602/h. The configured project has a
24-vCPU C4 limit. A 64-GiB Hyperdisk Balanced boot
disk at baseline IOPS and throughput is about $0.00701/h. A standard external
IPv4 is $0.005/h for installation and outbound network access. The total is
about $1.19803/h, $4.79 for four hours or $9.58 for eight, before egress and
tax. The authorized infrastructure cap is $20. Benchmark at 4 and 12
workers before extrapolating and choose 12 production workers to start. The VM
automatically stops after eight hours. Disk charges continue until deletion.
[Compute pricing](https://cloud.google.com/products/compute/pricing/general-purpose?hl=en)
· [Disk pricing](https://cloud.google.com/compute/disks-image-pricing)
· [IPv4 pricing](https://cloud.google.com/vpc/pricing?e=0)

## Provision and transfer the source

Run from the repository root in a shell with the authorized project ID. The
dedicated VPC allows inbound SSH through IAP. The instance has no service
account. Project IAP permissions must already be in place.
[IAP setup](https://docs.cloud.google.com/iap/docs/using-tcp-forwarding)
· [VM runtime limits](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime)

```sh
export V31_PROJECT='<approved-project-id>'
export V31_ZONE=us-central1-a V31_REGION=us-central1
export V31_VM=v31-optics-cpu V31_NET=v31-optics-net V31_SUBNET=v31-optics-subnet
export V31_TRANSFER=$(mktemp -d /tmp/v31-cpu-transfer.XXXXXX)
gcloud services enable compute.googleapis.com iap.googleapis.com --project "$V31_PROJECT"
gcloud compute networks create "$V31_NET" --subnet-mode=custom --project "$V31_PROJECT"
gcloud compute networks subnets create "$V31_SUBNET" --network "$V31_NET" \
  --region "$V31_REGION" --range 10.31.0.0/24 --project "$V31_PROJECT"
gcloud compute firewall-rules create "$V31_NET-iap-ssh" --network "$V31_NET" \
  --allow tcp:22 --source-ranges 35.235.240.0/20 --target-tags v31-iap --project "$V31_PROJECT"
gcloud compute instances create "$V31_VM" --zone "$V31_ZONE" --project "$V31_PROJECT" \
  --machine-type c4-standard-24 --subnet "$V31_SUBNET" --tags v31-iap \
  --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud \
  --boot-disk-type hyperdisk-balanced --boot-disk-size 64GB \
  --boot-disk-provisioned-iops 3000 --boot-disk-provisioned-throughput 140 \
  --metadata=block-project-ssh-keys=true \
  --no-service-account --no-scopes --maintenance-policy TERMINATE --no-restart-on-failure \
  --max-run-duration 8h --instance-termination-action STOP
gcloud compute instances describe "$V31_VM" --zone "$V31_ZONE" --project "$V31_PROJECT" \
  --format='yaml(machineType,scheduling,status)'

tar --exclude='__pycache__' -czf "$V31_TRANSFER/inputs.tgz" \
  pyproject.toml uv.lock lux_frontier research/v26/expand.py research/v31 outputs/v31/lineages.json
(cd "$V31_TRANSFER" && shasum -a 256 inputs.tgz > inputs.tgz.sha256)
gcloud compute scp "$V31_TRANSFER/inputs.tgz" "$V31_TRANSFER/inputs.tgz.sha256" \
  "$V31_VM:~/" --tunnel-through-iap --zone "$V31_ZONE" --project "$V31_PROJECT"
```

## Install and replay on Linux

Use the saved Mac results at training indices 40–49 as the parity reference.
This range includes shape, alignment, focus, clearance disagreement, strict
reversals and verified tiers. Compare discrete decisions, action IDs and
random streams exactly. Check each candidate's stored identity hash against
its prescription. Compare the nominal briefs, starters and refined
prescription numbers at relative and absolute tolerance `1e-8`. Stop if parity
fails. Keep both results for diagnosis.

```sh
gcloud compute ssh "$V31_VM" --tunnel-through-iap --zone "$V31_ZONE" --project "$V31_PROJECT" --command='bash -s' <<'REMOTE'
set -euo pipefail
cd "$HOME"
sha256sum -c inputs.tgz.sha256
curl -fsSL https://astral.sh/uv/0.12.23/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
mkdir -p v31-parity v31-cpu
tar -xzf inputs.tgz -C v31-parity
tar -xzf inputs.tgz -C v31-cpu
cd v31-parity
uv sync --frozen --python 3.12.13
sh research/v31/run.sh amended train --start 40 --count 10 --workers 4
tar -czf "$HOME/parity.tgz" -C outputs/v31/amended train/proposals train/replay-data train-00040-00010.json
cd "$HOME"
sha256sum parity.tgz > parity.tgz.sha256
REMOTE

gcloud compute scp "$V31_VM:~/parity.tgz" "$V31_VM:~/parity.tgz.sha256" \
  "$V31_TRANSFER/" --tunnel-through-iap --zone "$V31_ZONE" --project "$V31_PROJECT"
(cd "$V31_TRANSFER" && shasum -a 256 -c parity.tgz.sha256)
mkdir "$V31_TRANSFER/parity"
tar -xzf "$V31_TRANSFER/parity.tgz" -C "$V31_TRANSFER/parity"
sh research/v31/run.sh cpu-shard parity "$V31_TRANSFER/parity"
```

## Generate and synchronize

After parity passes, run the 180 assigned proposals. Each receipt is resumable
with the same indexed command. Keep the SSH session open for this block or run
the remote script in a terminal multiplexer. Progress lines and the per-worker
logs make sustained throughput measurable. The first 12 completions are a
throughput check before using the rest of the authorized window.

```sh
cat > "$V31_TRANSFER/run-cpu.sh" <<'REMOTE'
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$HOME/v31-cpu"
uv sync --frozen --python 3.12.13
mkdir -p outputs/v31/amended
started=$(date +%s)
awk 'BEGIN {for (parent=180; parent<300; parent++) {print 5*parent+4; print 5*parent; print 5*parent+(parent%2 ? 3 : 1)}}' |
  sed -n "${1},${2}p" |
  xargs -P 12 -n 1 sh -c 'sh research/v31/run.sh amended train --start "$1" --count 1 --workers 1 > "outputs/v31/amended/worker-$1.log" && printf "%s completed %s\n" "$(date -u +%FT%TZ)" "$1"' worker
printf 'Batch took %s seconds\n' "$(( $(date +%s) - started ))"
(cd outputs/v31/amended && tar -czf "$HOME/production.tgz" train/proposals train/replay-data train-*.json)
(cd "$HOME" && sha256sum production.tgz > production.tgz.sha256)
REMOTE
gcloud compute ssh "$V31_VM" --tunnel-through-iap --zone "$V31_ZONE" --project "$V31_PROJECT" \
  --command='bash -s -- 1 12' < "$V31_TRANSFER/run-cpu.sh"
```

Use the first tranche to estimate how many additional proposals fit before the
VM stops. Run the remaining 168 if time permits. Split the interval as needed
and download a bundle between runs.

```sh
gcloud compute ssh "$V31_VM" --tunnel-through-iap --zone "$V31_ZONE" --project "$V31_PROJECT" \
  --command='bash -s -- 13 180' < "$V31_TRANSFER/run-cpu.sh"

gcloud compute scp "$V31_VM:~/production.tgz" "$V31_VM:~/production.tgz.sha256" \
  "$V31_TRANSFER/" --tunnel-through-iap --zone "$V31_ZONE" --project "$V31_PROJECT"
(cd "$V31_TRANSFER" && shasum -a 256 -c production.tgz.sha256)
mkdir "$V31_TRANSFER/production"
tar -xzf "$V31_TRANSFER/production.tgz" -C "$V31_TRANSFER/production"
sh research/v31/run.sh cpu-shard merge "$V31_TRANSFER/production" --start 900 --count 600
sh research/v31/run.sh cpu-shard merge "$V31_TRANSFER/production" --start 900 --count 600 --apply
sh research/v31/run.sh assess
```

After inspecting inventory, resume with intervals `181 264` and `265 360`
as needed and pull a new bundle after each interval. Use a fresh local staging
directory for every bundle. Stop generation once the full roster is feasible.

The merge checks the assignment, recipe fingerprint, proposal and replay
envelopes, and any existing destination records. It imports completed
proposals from the assigned range. Package another receipt between batches if
the eight-hour stop approaches. A stopped VM retains its boot disk.

If a single IAP copy stalls, transfer the archive as ordered 512-KiB byte
ranges over IAP and verify the full SHA-256 after reassembly. The December 4
run used this path for both parity and production. Its archived supervisor
and logs are under `outputs/v31/cpu-host-2026-12-04/`. To build an incremental
receipt, pass the completed logical proposal indices, one per line, to
`sh research/v31/run.sh cpu-shard pack "$indices" "$archive"`.

## Shut down

Stop after downloading the bundle. Delete the named resources after the local
checksum, merge validation and import succeed. Retain the bundles and receipts
locally. Run deletion only for this authorized dedicated worker and network.

```sh
gcloud compute instances stop "$V31_VM" --zone "$V31_ZONE" --project "$V31_PROJECT"
gcloud compute instances describe "$V31_VM" --zone "$V31_ZONE" --project "$V31_PROJECT" \
  --format='value(status)'
gcloud compute instances delete "$V31_VM" --zone "$V31_ZONE" --project "$V31_PROJECT" --delete-disks=boot
gcloud compute firewall-rules delete "$V31_NET-iap-ssh" --project "$V31_PROJECT"
gcloud compute networks subnets delete "$V31_SUBNET" --region "$V31_REGION" --project "$V31_PROJECT"
gcloud compute networks delete "$V31_NET" --project "$V31_PROJECT"
gcloud compute disks list --filter="name=$V31_VM" --project "$V31_PROJECT"
```
