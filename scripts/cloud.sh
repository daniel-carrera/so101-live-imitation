#!/usr/bin/env bash
# Everything the Mac does with the rented GPU, in one place. Settings: config/cloud.env (see config/cloud.env.example).
#
#   scripts/cloud.sh init                 make config/cloud.env with a random token (then fill in host and port)
#   scripts/cloud.sh check                can we log in? which GPU, which PyTorch?
#   scripts/cloud.sh speed                ping, and upload/download speed through SSH
#   scripts/cloud.sh push                 copy the code to the instance
#   scripts/cloud.sh push-session NAME    copy a recorded session's episodes (for the offline test)
#   scripts/cloud.sh bench                training speed on the instance at batch 960
#   scripts/cloud.sh offline NAME [...]   run the offline test on a pushed session (extra arguments are passed on)
#   scripts/cloud.sh start [...]          start the learner on the instance (extra arguments are passed on)
#   scripts/cloud.sh tunnel               open the SSH tunnel and keep it open (leave it running in its own tab)
#   scripts/cloud.sh status               ask the learner how it is doing (through the tunnel)
#   scripts/cloud.sh logs [FILE]          follow the learner's log (or offline.log)
#   scripts/cloud.sh stop                 tell the learner to save and stop
#   scripts/cloud.sh fetch                bring the learner's saved runs and offline results back
#   eval "$(scripts/cloud.sh env)"        set LI_CLOUD and LI_CLOUD_TOKEN in this shell, for run_live.py
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/config/cloud.env"
PY="${PYTHON:-python}"
cmd="${1:-help}"; shift || true

if [ "$cmd" = "help" ]; then sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 0; fi
if [ "$cmd" = "init" ]; then
  if [ -f "$ENV_FILE" ]; then echo "config/cloud.env already exists; left as it is."; exit 0; fi
  sed "s/^LI_CLOUD_TOKEN=.*/LI_CLOUD_TOKEN=$(openssl rand -hex 24)/" "$REPO/config/cloud.env.example" > "$ENV_FILE"
  chmod 600 "$ENV_FILE"
  echo "Wrote config/cloud.env with a new random token. Now fill in CLOUD_SSH_HOST and CLOUD_SSH_PORT."
  exit 0
fi

[ -f "$ENV_FILE" ] || { echo "No config/cloud.env yet: run  scripts/cloud.sh init"; exit 1; }
set -a; . "$ENV_FILE"; set +a
: "${CLOUD_PORT:=8299}" "${CLOUD_SSH_USER:=root}" "${REMOTE_DIR:=/workspace/so101-live-imitation}"
[ -n "${LI_CLOUD_TOKEN:-}" ] || { echo "LI_CLOUD_TOKEN is empty in config/cloud.env"; exit 1; }
KEY="${CLOUD_SSH_KEY/#\~/$HOME}"

if [ "$cmd" = "env" ]; then
  echo "export LI_CLOUD=127.0.0.1:$CLOUD_PORT LI_CLOUD_TOKEN=$LI_CLOUD_TOKEN"; exit 0
fi
if [ "$cmd" = "status" ] || [ "$cmd" = "stop" ]; then
  op=status; [ "$cmd" = "stop" ] && op=shutdown
  LI_CLOUD="127.0.0.1:$CLOUD_PORT" REPO="$REPO" "$PY" - "$op" <<'PYEOF'
import json, os, sys, time
sys.path.insert(0, os.environ.get("REPO", "."))
from live_imitation.cloud.client import Link, cloud_address
link = Link(cloud_address(), os.environ["LI_CLOUD_TOKEN"], timeout_s=10.0)
try:
    link.call({"op": "status"}); t0 = time.perf_counter(); head, _ = link.call({"op": sys.argv[1]})
except ConnectionError as exc:
    sys.exit(f"The learner did not answer at {os.environ['LI_CLOUD']}: {exc}\nIs the tunnel open (scripts/cloud.sh tunnel) and the learner started?")
print(f"round trip {1000 * (time.perf_counter() - t0):.0f} ms")
print(json.dumps(head, indent=2))
PYEOF
  exit 0
fi

[ -n "${CLOUD_SSH_HOST:-}" ] && [ -n "${CLOUD_SSH_PORT:-}" ] || { echo "Fill in CLOUD_SSH_HOST and CLOUD_SSH_PORT in config/cloud.env (RunPod: Connect -> SSH over exposed TCP)"; exit 1; }
SSH=(ssh -p "$CLOUD_SSH_PORT" -i "$KEY" -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o StrictHostKeyChecking=accept-new "$CLOUD_SSH_USER@$CLOUD_SSH_HOST")
remote() { "${SSH[@]}" "$@"; }

case "$cmd" in
  check)
    remote "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; python3 -c 'import torch; print(\"PyTorch\", torch.__version__, \"| CUDA ok:\", torch.cuda.is_available())'; df -h /workspace | tail -1" ;;
  speed)
    echo "--- ping (may be blocked; the tunnel round trip from 'status' is the number that matters)"; ping -c 5 "$CLOUD_SSH_HOST" | tail -2 || true
    echo "--- upload of 50 MB through SSH"; s=$(date +%s); dd if=/dev/zero bs=1m count=50 2>/dev/null | remote "cat > /dev/null"; e=$(date +%s); echo "$((e - s)) s  (about $((400 / (e - s + 1))) Mbit/s or more)"
    echo "--- download of 50 MB through SSH"; s=$(date +%s); remote "dd if=/dev/zero bs=1M count=50 2>/dev/null" > /dev/null; e=$(date +%s); echo "$((e - s)) s  (about $((400 / (e - s + 1))) Mbit/s or more)" ;;
  push)
    remote "mkdir -p '$REMOTE_DIR'"
    COPYFILE_DISABLE=1 tar -C "$REPO" --no-xattrs --exclude '__pycache__' --exclude '._*' -czf - live_imitation scripts tests config/layouts | remote "tar --no-same-owner -xzf - -C '$REMOTE_DIR'"
    remote "cd '$REMOTE_DIR' && umask 077 && printf '%s' '$LI_CLOUD_TOKEN' > .token && python3 -c 'import numpy' 2>/dev/null || pip install -q numpy"
    echo "Code copied to $REMOTE_DIR" ;;
  push-session)
    name="${1:?which session? e.g. 20261219_160803}"; src="${SESSIONS:-$REPO/results/sessions}/$name"
    [ -d "$src" ] || { echo "No such session: $src"; exit 1; }
    remote "mkdir -p '$REMOTE_DIR/sessions/$name'"
    (cd "$src" && COPYFILE_DISABLE=1 tar --no-xattrs -cf - ep_*.npz) | remote "tar --no-same-owner -xf - -C '$REMOTE_DIR/sessions/$name'"
    remote "ls '$REMOTE_DIR/sessions/$name' | wc -l; du -sh '$REMOTE_DIR/sessions/$name'" ;;
  bench)
    remote "cd '$REMOTE_DIR' && python3 scripts/cloud_bench.py train" ;;
  offline)
    name="${1:?which session?}"; shift
    remote "cd '$REMOTE_DIR' && nohup python3 -u scripts/cloud_offline_test.py --session 'sessions/$name' --out 'offline_$name.json' $* > offline.log 2>&1 < /dev/null & echo started; sleep 3; tail -3 offline.log"
    echo "Follow it with:  scripts/cloud.sh logs offline.log" ;;
  start)
    remote "cd '$REMOTE_DIR' && (pgrep -f '^python3 -u scripts/cloud_learner' > /dev/null && echo 'A learner is already running: stop it first' && exit 1; LI_CLOUD_TOKEN=\$(cat .token) nohup python3 -u scripts/cloud_learner.py --port $CLOUD_PORT $* > learner.log 2>&1 < /dev/null & sleep 8; tail -3 learner.log)" ;;
  tunnel)
    echo "Tunnel: this Mac's 127.0.0.1:$CLOUD_PORT -> the instance's 127.0.0.1:$CLOUD_PORT. Leave this running; Ctrl-C closes it."
    while true; do
      "${SSH[@]}" -N -o ExitOnForwardFailure=yes -L "127.0.0.1:$CLOUD_PORT:127.0.0.1:$CLOUD_PORT" || true
      echo "$(date +%H:%M:%S) tunnel closed; reopening in 2 s (Ctrl-C to stop)"; sleep 2
    done ;;
  logs)
    remote "tail -n 30 -f '$REMOTE_DIR/${1:-learner.log}'" ;;
  fetch)
    mkdir -p "$REPO/cloud_runs"
    remote "cd '$REMOTE_DIR' && tar -cf - cloud_runs offline_*.json learner.log offline.log 2>/dev/null" | tar -xf - -C "$REPO/cloud_runs"
    echo "Saved under cloud_runs/"; ls "$REPO/cloud_runs" ;;
  *) echo "Unknown command: $cmd"; exit 1 ;;
esac
