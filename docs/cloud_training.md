# Training on a Google Cloud VM

For long tracking-policy runs (M3 onward). Always run the `tiny` config on the laptop
first (`scripts/train_tracker.py --config tiny`).

## Which machine

The tracker's cost is MuJoCo physics on CPU (one process per worker) plus a small MLP, so
throughput scales with CPU cores, not with a GPU. Measured on the laptop (Apple M-series,
8 workers): about 4,000 control steps per second with a 1/1800 s timestep, roughly double
at the current 1/900 s.

- Best fit: a compute-optimised CPU VM with many cores (for example 32 to 60 vCPUs).
  Set `--workers` to the vCPU count minus two.
- A GPU VM works too if it has many vCPUs; the GPU itself sits mostly idle at this stage.
  GPUs matter later (perception models in M4, MuJoCo Warp if adopted).

## Setup (once per VM)

On the VM:

```
curl -LsSf https://astral.sh/uv/install.sh | sh
sudo apt-get install -y git make
```

From the laptop, copy the code (the repository is private) and the public data the clip
needs, then install:

```
git archive --format=tar.gz -o /tmp/secondserve.tar.gz HEAD
gcloud compute scp /tmp/secondserve.tar.gz VM_NAME:~ --zone ZONE
gcloud compute scp --recurse data/public VM_NAME:~/data_public --zone ZONE
```

```
mkdir -p secondserve && tar -xzf secondserve.tar.gz -C secondserve
mkdir -p secondserve/data && mv data_public secondserve/data/public
cd secondserve && make setup && make test
```

## Run

```
cd secondserve
nohup uv run python scripts/train_tracker.py --clip bath:39 --config full --workers 30 \
    > train_bath39.log 2>&1 &
tail -f train_bath39.log
```

Outputs go to `runs/<clip>_<config>/`: `log.jsonl` (one line per update, evaluation
every 10 updates), `policy.pt`, `eval.json`.

## Bring results back and stop the VM

```
gcloud compute scp --recurse VM_NAME:~/secondserve/runs/bath_39_full runs/ --zone ZONE
gcloud compute instances stop VM_NAME --zone ZONE
```

Runs are not committed (`runs/` is in `.gitignore`). Their evaluation goes to the
scoreboard through `secondserve.results.write_result`, on the laptop, from the copied run.
