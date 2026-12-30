#!/bin/bash
# Laptop: the working tree (without data and paper builds) to the run home $1 on the cluster, unpacked under code/. bash ship15.sh ~/r15b RELEASE_README
set -e; H=morgaoli@cluster.in.fit.cvut.cz; cd "$(dirname "$0")/../../.."; R=${1:?run home, e.g. r15b}; T=$HOME/.cache/claude-big/r15code.tgz
git ls-files -co --exclude-standard | grep -v "__pycache__\|\.pyc$" | while read -r f; do [ -e "$f" ] && echo "$f"; done | tar czf $T -T -
ls -la $T | awk '{print $5}'; ssh -o BatchMode=yes $H "mkdir -p ~/$R/code ~/$R/after"; scp -q -o BatchMode=yes $T $H:$R/code.tgz; scp -q -o BatchMode=yes $2 $H:$R/RELEASE_README.md; ssh -o BatchMode=yes $H "cd ~/$R/code && tar xzf ../code.tgz && ls configs/edits | wc -l"
