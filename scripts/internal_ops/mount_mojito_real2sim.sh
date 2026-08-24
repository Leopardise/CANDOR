#!/usr/bin/env bash
# On vision05 (GH200): mount mojito real2sim via SSHFS so all writes land on mojito.
# Usage: bash mount_mojito_real2sim.sh
set -euo pipefail
MOJITO_IP="${MOJITO_IP:-10.208.23.178}"
MOJITO_USER="${MOJITO_USER:-avilasha2}"
REMOTE_PATH="${REMOTE_PATH:-/home/avilasha2/scratch/real2sim}"
MNT="${MNT:-$HOME/mnt/mojito_real2sim}"
KEY="${KEY:-$HOME/.ssh/id_ed25519_mojito}"

mkdir -p "$MNT"
if mountpoint -q "$MNT" 2>/dev/null; then
  echo "[mount] already mounted: $MNT"
  df -h "$MNT" | tail -1
  exit 0
fi

# reconnect/cache options for resilience
sshfs -o IdentityFile="$KEY" \
  -o StrictHostKeyChecking=accept-new \
  -o reconnect,ServerAliveInterval=15,ServerAliveCountMax=3 \
  -o cache=yes,kernel_cache,entry_timeout=30 \
  -o compression=no \
  "${MOJITO_USER}@${MOJITO_IP}:${REMOTE_PATH}" "$MNT"

echo "[mount] OK $MNT -> ${MOJITO_USER}@${MOJITO_IP}:${REMOTE_PATH}"
df -h "$MNT" | tail -1
ls "$MNT" | head
