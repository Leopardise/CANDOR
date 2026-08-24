#!/usr/bin/env bash
# Rsync this project to another host.
# Usage:
#   source configs/secrets.env   # optional
#   bash scripts/sync_project.sh user@host:~/real2sim
#   bash scripts/sync_project.sh user@host:~/real2sim --light
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
[[ -f "$ROOT/configs/secrets.env" ]] && source "$ROOT/configs/secrets.env"

DEST="${1:-}"
LIGHT="${2:-}"
if [[ -z "$DEST" ]]; then
  echo "Usage: $0 user@host:~/real2sim [--light]"
  exit 1
fi

EXCLUDES=(
  --exclude '.git/'
  --exclude 'configs/secrets.env'
  --exclude '__pycache__/'
  --exclude '*.log'
  --exclude 'outputs/colmap/dense/'
)
if [[ "$LIGHT" == "--light" ]]; then
  EXCLUDES+=(--exclude 'outputs/' --exclude 'dataset/frames/')
fi

USERHOST="${DEST%%:*}"
REMOTE_PATH="${DEST#*:}"
PASS="${REAL2SIM_SSH_PASS:-}"

echo "Sync $ROOT → $DEST"
# Prefer sshpass if present; else python pexpect wrapper
if command -v sshpass >/dev/null 2>&1 && [[ -n "$PASS" ]]; then
  rsync -aP "${EXCLUDES[@]}" -e "sshpass -p '$PASS' ssh -o StrictHostKeyChecking=accept-new" \
    "$ROOT/" "$DEST/"
else
  python - <<PY
import os, pexpect, shlex
root = r"$ROOT"
dest = r"$DEST"
passw = r"$PASS"
ex = """${EXCLUDES[*]}""".split()
cmd = ["rsync", "-aP", *ex, "-e", "ssh -o StrictHostKeyChecking=accept-new", root + "/", dest + "/"]
# Use pexpect to feed password to ssh inside rsync — fragile; use SSH_ASKPASS style
os.environ["SSHPASS"] = passw
# simpler: tar over ssh with pexpect
tar_cmd = f"tar czf - -C {shlex.quote(root)} ."
remote = dest.split(":", 1)
userhost, rpath = remote[0], remote[1]
child = pexpect.spawn(
    f"ssh -o StrictHostKeyChecking=accept-new -o PreferredAuthentications=password "
    f"-o PubkeyAuthentication=no {userhost} mkdir -p {shlex.quote(rpath)}",
    encoding="utf-8", timeout=60,
)
child.expect("(?i)password:")
child.sendline(passw)
child.expect(pexpect.EOF)
# stream tar
import subprocess, tempfile, pathlib
archive = pathlib.Path(tempfile.gettempdir()) / "real2sim_sync.tgz"
# exclude heavy dirs in tar
exclude_args = ["--exclude=outputs/colmap/dense", "--exclude=.git", "--exclude=configs/secrets.env"]
if "$LIGHT" == "--light":
    exclude_args += ["--exclude=outputs", "--exclude=dataset/frames"]
subprocess.check_call(["tar", "czf", str(archive), *exclude_args, "-C", root, "."])
print(f"archive {archive} size", archive.stat().st_size)
child = pexpect.spawn(
    f"scp -o StrictHostKeyChecking=accept-new -o PreferredAuthentications=password "
    f"-o PubkeyAuthentication=no {archive} {userhost}:{rpath}/_sync.tgz",
    encoding="utf-8", timeout=600,
)
child.expect("(?i)password:")
child.sendline(passw)
child.expect(pexpect.EOF)
print(child.before[-500:] if child.before else "")
child = pexpect.spawn(
    f"ssh -o PreferredAuthentications=password -o PubkeyAuthentication=no {userhost} "
    f"'mkdir -p {rpath} && tar xzf {rpath}/_sync.tgz -C {rpath} && rm {rpath}/_sync.tgz && echo SYNC_OK'",
    encoding="utf-8", timeout=300,
)
child.expect("(?i)password:")
child.sendline(passw)
child.expect(pexpect.EOF)
print(child.before)
archive.unlink(missing_ok=True)
PY
fi
echo "Done."
