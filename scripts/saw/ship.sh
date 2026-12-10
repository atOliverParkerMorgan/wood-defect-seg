#!/bin/bash
# Ship this worktree's code (src, scripts, configs: the whole tree, so rulings and the registry come along) to
# ~/val/code_saw on the cluster. Running jobs keep the files they already imported.
set -euo pipefail
HOST=${RQ_HOST:-morgaoli@cluster.in.fit.cvut.cz}
cd "$(dirname "$0")/../.."
tar czf - --exclude=.git --exclude=__pycache__ --exclude='*.egg-info' src scripts configs | \
  ssh -o BatchMode=yes $HOST 'mkdir -p ~/val/code_saw.new && tar xzf - -C ~/val/code_saw.new && rm -rf ~/val/code_saw.old && \
    { [ -d ~/val/code_saw ] && mv ~/val/code_saw ~/val/code_saw.old || true; } && mv ~/val/code_saw.new ~/val/code_saw && echo shipped'
