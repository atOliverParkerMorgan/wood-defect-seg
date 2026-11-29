#!/bin/bash
# sbatch on the cluster, never on the render service's node (a job ending on a node kills the user's other
# processes there; CLAUDE.md gotcha #3) nor cf-prod-node-038:
#   [EXCLUDE=node,node] scripts/saw/submit.sh SCRIPT OUT "CASES" [P] [extra sbatch args, not --exclude]
set -euo pipefail
HOST=${RQ_HOST:-morgaoli@cluster.in.fit.cvut.cz}
SCRIPT=$1; OUT=$2; CASES=$3; P=${4:-4}; shift 4 || shift $#
ssh -o BatchMode=yes $HOST "node=\$(awk '{print \$2}' ~/val/rq/alive 2>/dev/null); ex=cf-prod-node-038\${node:+,\$node}${EXCLUDE:+,$EXCLUDE}; \
  sbatch --exclude=\$ex --export=ALL,SCRIPT=$SCRIPT,OUT=$OUT,CASES=\"$CASES\",P=$P $* ~/val/code_saw/scripts/saw/run.sbatch"
