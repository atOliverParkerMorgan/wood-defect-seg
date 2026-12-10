#!/bin/bash
# Submit a render request to the review service on the cluster, wait for it and fetch the images
# (docs/REVIEW_KIT.md).   scripts/review_kit/rq.sh REQUEST.json [LOCAL_DIR]
# The request's "id" names the output folder; LOCAL_DIR defaults to ~/wood-review/rq.
set -euo pipefail
REQ=$1
DEST=${2:-$HOME/wood-review/rq}
HOST=${RQ_HOST:-morgaoli@cluster.in.fit.cvut.cz}
RQ=${RQ_DIR:-val/rq}
ID=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['id'])" "$REQ")
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 $HOST"
$SSH "test -f $RQ/alive && echo service: \$(cat $RQ/alive)" || { echo "no service running"; exit 2; }
$SSH "rm -rf $RQ/out/$ID; cat > $RQ/in/$ID.json.part && mv $RQ/in/$ID.json.part $RQ/in/$ID.json" < "$REQ"
for i in $(seq 1 ${RQ_WAIT:-600}); do
  if $SSH "test -f $RQ/out/$ID/done.json"; then break; fi
  sleep 2
done
mkdir -p "$DEST"
$SSH "tar cf - -C $RQ/out $ID" | tar xf - -C "$DEST"
python3 -c "
import json,sys; d=json.load(open(sys.argv[1]))
bad=[x for x in d['items'] if not x['ok']]
print(d['id'], len(d['items']), 'items', d['seconds'], 's', len(bad), 'failed')
for x in bad[:5]: print(' ', x['name'], x['error']); print(x['trace'])
" "$DEST/$ID/done.json"
