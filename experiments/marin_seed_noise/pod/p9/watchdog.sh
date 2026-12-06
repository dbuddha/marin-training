#!/bin/bash
# usage: watchdog.sh POD_ID DEADLINE_EPOCH
POD=$1; DL=$2; D=$(dirname "$0")
while [ "$(date +%s)" -lt "$DL" ]; do
  st=$(bash $D/gql.sh "{\"query\":\"query { pod(input:{podId:\\\"$POD\\\"}) { id desiredStatus } }\"}")
  echo "$(date -u +%H:%M:%S) $st" >> $D/watchdog_$POD.log
  echo "$st" | grep -q '"pod":null' && { echo "$(date -u) pod gone" >> $D/watchdog_$POD.log; exit 0; }
  sleep 120
done
echo "$(date -u) DEADLINE terminate" >> $D/watchdog_$POD.log
bash $D/gql.sh "{\"query\":\"mutation { podTerminate(input:{podId:\\\"$POD\\\"}) }\"}" >> $D/watchdog_$POD.log
