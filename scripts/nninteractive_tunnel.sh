#!/bin/bash
# Run on your laptop: find the running nnInteractive server job on the cluster, forward its port
# to localhost, and print what to paste into Slicer's nnInteractive "Configuration" tab.
#
#   scripts/nninteractive_tunnel.sh          # start the server first: sbatch scripts/submit_nninteractive_server.sh
set -euo pipefail

HOST="${WOODSEG_CLUSTER:-cluster.in.fit.cvut.cz}"
PORT="${PORT:-1527}"
command -v nmcli >/dev/null && nmcli connection up fit-vpn >/dev/null 2>&1 || true

NODE=$(ssh -o BatchMode=yes "$HOST" "squeue -u \$USER -n nninteractive -h -t RUNNING -o %N" | head -1)
if [ -z "$NODE" ]; then
  echo "No running nnInteractive job. Start one on the cluster:"
  echo "  ssh $HOST 'cd wood-defect-seg && sbatch scripts/submit_nninteractive_server.sh'"
  exit 1
fi
KEY=$(ssh -o BatchMode=yes "$HOST" "cat ~/.config/wood-seg/nninteractive.key")
echo "server on $NODE. In Slicer > nnInteractive > Configuration:"
echo "  Server URL: http://localhost:$PORT"
echo "  API key:    $KEY"
echo "Keep this terminal open; Ctrl+C closes the tunnel."
exec ssh -N -L "$PORT:$NODE:$PORT" "$HOST"
