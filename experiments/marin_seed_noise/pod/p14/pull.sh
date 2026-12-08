#!/bin/bash
# usage: pull.sh <pod_id> <size>; mirrors served outputs until FINISHED
d=../../../../local/p14/$2; mkdir -p $d; cd $d
u=https://$1-8000.proxy.runpod.net
n=0
while true; do
  curl -sf $u/ -o .index || { n=$((n+1)); [ $n -ge 15 ] && { echo GONE; exit 1; }; sleep 120; continue; }; n=0
  for f in $(/usr/bin/grep -o 'href="[^"]*"' .index | cut -d'"' -f2); do [ -s "$f" ] && [[ $f == *.json || $f == *.gz ]] || curl -sf "$u/$f" -o "$f"; done
  curl -sf $u/run.log -o run.log
  [ -f FINISHED ] && { curl -sf $u/run.log -o run.log; echo DONE; exit 0; }
  sleep 120
done
