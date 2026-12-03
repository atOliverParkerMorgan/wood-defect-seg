#!/bin/bash
# Render requests to the review service (scripts/review_kit/serve.py on branch sawmill-layers, docs/REVIEW_KIT.md),
# robust to the VPN dropping while waiting (round 9: the plain client hung for 20 min after a drop).
#   scripts/review2/r9/rq.sh REQ.json [REQ2.json ...]     -> ~/wood-review/rq/<id>/NNN.png
# FETCH_ONLY=1 only fetches finished requests.
set -uo pipefail
HOST=${RQ_HOST:-morgaoli@cluster.in.fit.cvut.cz}
RQ=${RQ_DIR:-val/rq}
DEST=${RQ_DEST:-$HOME/wood-review/rq}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10 $HOST"
vpn() { nmcli connection up fit-vpn >/dev/null 2>&1 || true; }
mkdir -p "$DEST"
for REQ in "$@"; do
  ID=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['id'])" "$REQ")
  if [ -z "${FETCH_ONLY:-}" ]; then
    for t in 1 2 3; do vpn; $SSH "rm -rf $RQ/out/$ID; cat > $RQ/in/$ID.json.part && mv $RQ/in/$ID.json.part $RQ/in/$ID.json" < "$REQ" && break; sleep 3; done
  fi
  ok=
  for i in $(seq 1 ${RQ_WAIT:-600}); do
    if $SSH "test -f $RQ/out/$ID/done.json" 2>/dev/null; then ok=1; break; fi
    [ $((i % 10)) -eq 0 ] && vpn
    sleep 3
  done
  [ -n "$ok" ] || { echo "$ID: timed out"; continue; }
  vpn; $SSH "tar cf - -C $RQ/out $ID" | tar xf - -C "$DEST"
  python3 -c "
import json,sys; d=json.load(open(sys.argv[1]))
bad=[x for x in d['items'] if not x['ok']]
print(d['id'], len(d['items']), 'items', d['seconds'], 's', len(bad), 'failed')
for x in bad[:5]: print(' ', x['name'], x.get('error'))
" "$DEST/$ID/done.json"
done
