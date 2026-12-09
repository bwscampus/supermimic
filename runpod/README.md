# Milestone 0 on a Runpod GPU pod

Upstream `train.py` on Unitree's G1 retarget of LAFAN1 (40 clips, 2.45 h), on one
H100 with a network volume at `/workspace`. The target is the paper's training
return of 0.82 within 2 h (paper Fig. 4c reports 1.2 h). Nothing here changes
upstream code: these scripts only set up the machine, prepare the data with
mjlab's own `csv_to_npz`/`pack_motions`, run `train.py` and copy the results to
Cloudflare R2.

| File | What it does |
|---|---|
| `pod.py` | Runpod REST API v2 from any machine: H100 availability, the network volume, pod up/exec/run/tail/stop/terminate/cost |
| `bootstrap.sh` | On the pod: git, uv, rclone; clone or update supermimic and mjlab_research side by side on `/workspace`; `uv sync --locked`. Idempotent on a populated volume (uv cache and Python live on the volume) |
| `r2env.sh` | Points rclone's `r2:` remote at the bucket from `R2_*` env vars; no config file or secret on disk |
| `sync.sh` | `push`/`pull`/`ls` between the pod and `r2:$R2_BUCKET` (copy only, never deletes) |
| `prep_lafan.py` | Download the 40 CSVs from Hugging Face (`lvhaidong/LAFAN1_Retargeting_Dataset`, `g1/`), convert each with `mjlab.scripts.csv_to_npz` (wandb disabled), pack with `mjlab.scripts.pack_motions` |
| `m0.sh` | `test` (upstream pytest), `prep`, `smoke`, `full`, `all` (then terminate the pod) |
| `curve.py` | The return curve from `train.log`: normalized return, hours, world-model 8-step loss |

## Runs

- **smoke**: stock `train.py SuperMimic-GenCoord-G1`, every default as released, on
  upstream's default clip `run1_subject5` read from disk (`--motion-file`) instead of
  the authors' wandb registry. 15 min.
- **full**: all 40 clips, plus the paper's deployable actor and iteration budget:
  `--runner.actor-obs proprio --runner.history-length 10 --runner.max-iterations 320000`.
  Stopped with SIGINT at 2 h; train.py checkpoints every 1000 iterations.
  The paper's cosine LR schedule is not in the release, so the LR stays at 2e-4.

wandb runs offline (`WANDB_MODE=offline`): metrics stay in the run's `wandb/`
directory and checkpoints in `logs/`, and the whole run directory is pushed to
`r2:$R2_BUCKET/supermimic/runs/<run>/` every 10 min and at the end. The checkpoint
artifact upload warns and continues without a wandb key.

LAFAN1 and its retargets are CC BY-NC-ND 4.0: the data and checkpoints go to the
private bucket, never to git.

## Use

```bash
export RUNPOD_API_KEY=... R2_ACCOUNT_ID=... R2_ACCESS_KEY_ID=... R2_SECRET_ACCESS_KEY=... R2_BUCKET=...
python runpod/pod.py gpus                         # pick a data center with H100 SXM
python runpod/pod.py volume --dc US-XX-N          # once; prints the volume id
python runpod/pod.py up --volume VOLUME_ID        # prints the pod id
python runpod/pod.py run POD boot 'apt-get update -qq && apt-get install -y -qq curl; curl -fsSL https://raw.githubusercontent.com/bwscampus/supermimic/main/runpod/bootstrap.sh | bash'
python runpod/pod.py tail POD boot
python runpod/pod.py run POD m0 'bash /workspace/supermimic/runpod/m0.sh all'
python runpod/pod.py tail POD m0                  # m0.sh all terminates the pod when it ends
python runpod/pod.py terminate POD                # always, if anything stops early
```

Set `SUPERMIMIC_REF`/`MJLAB_REF` (and the raw URL's branch) to run another branch.
`torch 2.15.0` bundles CUDA 13.2, so `pod.py up` asks for a host with CUDA >= 13.0.
