#!/usr/bin/env bash
# Shared by toy.sh and qm9.sh. Not run directly.
#   PAR=N   runs N jobs at a time (default 1)
#   DRY=1   prints each run and its command without running it
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PATH="$HOME/.pixi/bin:$PATH" PIXI_FROZEN=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY="pixi run --frozen --no-install python"
EXP=experiments
PAR=${PAR:-1}
mkdir -p logs

# run DIR CMD...  runs CMD --dir DIR unless DIR is already finished.
run () {
  local d=$1; shift
  local name; name=$(basename "$d")
  if [ -n "${DRY:-}" ]; then echo "$d :: $* --dir $ROOT/$d"; return 0; fi
  if compgen -G "$d/.*done" > /dev/null || [ -f "$d/.done" ]; then echo "skip $name"; return 0; fi
  if pgrep -f -- "--dir $ROOT/$d( |\$)" > /dev/null; then echo "running elsewhere $name"; return 0; fi
  rm -rf "$d"; mkdir -p "$(dirname "$d")"
  echo "start $name $(date)"
  if "$@" --dir "$ROOT/$d" > "logs/$name.log" 2>&1; then
    touch "$d/.done"; echo "end $name $(date)"
  else
    echo "FAIL $name (logs/$name.log)"; return 1
  fi
}

# Reads lines "DIR CMD..." on stdin and runs them PAR at a time.
queue () { xargs -P "$PAR" -L 1 bash "$ROOT/jobs/common.sh" run; }

# Finished run directories matching a glob.
finished () { for d in "$@"; do compgen -G "$d/.*done" > /dev/null && echo "$d"; done; }

if [ "${BASH_SOURCE[0]}" = "$0" ] && [ "${1:-}" = run ]; then shift; run "$@"; fi