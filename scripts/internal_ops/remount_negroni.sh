#!/usr/bin/env bash
# Remount the lab dataserver (negroni) for shared datasets.
# Usage:
#   export NEGRONI_PASS='…'   # or pass as arg1
#   bash scripts/remount_negroni.sh
set -euo pipefail

MNT="${NEGRONI_MNT:-/home/avilasha2/scratch/dataset_negroni}"
REMOTE="${NEGRONI_REMOTE:-data@negroni.cse.iitd.ac.in:/DATA/datasets}"
PASS="${1:-${NEGRONI_PASS:-}}"

if [[ -z "$PASS" ]]; then
  echo "Set NEGRONI_PASS or pass password as arg1"
  exit 1
fi

command -v sshfs >/dev/null || { echo "sshfs not installed"; exit 1; }
command -v sshpass >/dev/null || { echo "sshpass not installed (conda install sshpass)"; exit 1; }

echo "Unmounting stale mount at $MNT …"
for pid in $(pgrep -f "sshfs ${REMOTE} ${MNT}" 2>/dev/null || true); do
  kill "$pid" 2>/dev/null || true
done
fusermount -uz "$MNT" 2>/dev/null || umount -l "$MNT" 2>/dev/null || true
sleep 1
rm -rf "$MNT"
mkdir -p "$MNT"

echo "Mounting $REMOTE → $MNT"
SSHPASS="$PASS" sshpass -e sshfs "$REMOTE" "$MNT" \
  -o reconnect \
  -o ServerAliveInterval=15 \
  -o ServerAliveCountMax=3 \
  -o follow_symlinks \
  -o StrictHostKeyChecking=accept-new \
  -o workaround=rename \
  -f &
sleep 3

if ! mountpoint -q "$MNT"; then
  echo "ERROR: mount failed"
  exit 1
fi

echo "OK — listing top-level:"
ls "$MNT" | head -15
