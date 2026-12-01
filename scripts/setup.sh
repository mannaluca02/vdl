#!/usr/bin/env bash
# Prepare an Orca worktree of this repo so it has everything main has.
#
# Orca runs this as the repo setup hook (`bash scripts/setup.sh`) after it
# creates a worktree. It is idempotent and can be run again at any time.
#
#   1. Link the gitignored local material from the main checkout:
#      .idea/ (Spaces snapshot), data/, checkpoints/, wandb/, Bewertung_*.xlsx.
#      Links instead of copies: one shared, always current state, and
#      checkpoints trained in a worktree survive when the worktree is removed.
#   2. Build a separate .venv per worktree from requirements.txt. A shared or
#      copied venv would be wrong: the editable install (`pip install -e .`)
#      points at one checkout's src/, so a worktree would import main's code.
#   3. Verify: links are gitignored, Python is 3.11, `import vdl` resolves to
#      this worktree's src/.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
worktree_root=$(pwd -P)

# Gitignored paths shared with the main checkout. Directories are created in
# main if missing, so the first download or training run lands there.
shared_dirs=(.idea data checkpoints wandb)
shared_file_glob='Bewertung_*.xlsx'

dry_run=false
case "${1:-}" in
  --dry-run) dry_run=true ;;
  '') ;;
  *) printf 'Aufruf: bash scripts/setup.sh [--dry-run]\n' >&2; exit 1 ;;
esac

say() { printf '%s\n' "$*"; }
warn() { printf '%s\n' "$*" >&2; }
run() {
  if $dry_run; then say "  [dry-run] $*"; else "$@"; fi
}

# The first entry of `git worktree list` is always the main checkout.
IFS= read -r -d '' main_line < <(git worktree list --porcelain -z)
main_root=$(cd "${main_line#worktree }" && pwd -P)

say "Worktree: $worktree_root"
say "Main:     $main_root"

# --- 1. Shared local material -----------------------------------------------
linked=()
link_from_main() {
  local name=$1 src="$main_root/$1" dst="$worktree_root/$1"
  if [[ -L "$dst" ]]; then
    if [[ "$(readlink "$dst")" == "$src" ]]; then
      say "  ok      $name (Link besteht)"
      linked+=("$name")
    else
      warn "  WARNUNG $name zeigt auf $(readlink "$dst"), nicht verändert"
    fi
  elif [[ -e "$dst" ]]; then
    warn "  WARNUNG $name existiert als echter Ordner/Datei, nicht verändert"
  else
    run ln -s "$src" "$dst"
    say "  link    $name -> $src"
    linked+=("$name")
  fi
}

if [[ "$worktree_root" == "$main_root" ]]; then
  say "1. Hauptcheckout: keine Links nötig"
else
  say "1. Lokales Material aus main verlinken"
  for dir in "${shared_dirs[@]}"; do
    if [[ ! -d "$main_root/$dir" ]]; then
      if [[ "$dir" == .idea ]]; then
        warn "  WARNUNG main hat kein .idea/ (Spaces noch nicht gezogen?), übersprungen"
        continue
      fi
      run mkdir -p "$main_root/$dir"
    fi
    link_from_main "$dir"
  done
  shopt -s nullglob
  for file in "$main_root"/$shared_file_glob; do
    link_from_main "$(basename "$file")"
  done
  shopt -u nullglob

  # A symlink is not matched by a trailing-slash pattern such as `.idea/`.
  # Stop if any link would show up as untracked: .idea holds personal data
  # and the repo is public.
  if ! $dry_run; then
    for name in "${linked[@]}"; do
      if ! git check-ignore -q "$name"; then
        warn "FEHLER: $name ist nicht gitignored. Muster in .gitignore ohne / am Ende schreiben."
        exit 1
      fi
    done
  fi
fi

# --- 2. Virtual environment -------------------------------------------------
say "2. Virtuelle Umgebung (.venv)"

# Use the same base interpreter as main's venv, fall back to python3.11.
python_bin=''
if [[ -x "$main_root/.venv/bin/python" ]]; then
  python_bin=$("$main_root/.venv/bin/python" -c 'import sys; print(sys._base_executable)')
fi
if [[ -z "$python_bin" || ! -x "$python_bin" ]]; then
  python_bin=$(command -v python3.11 || true)
fi
if [[ -z "$python_bin" ]]; then
  warn "FEHLER: Python 3.11 nicht gefunden (weder über main/.venv noch als python3.11)."
  exit 1
fi
py_version=$("$python_bin" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
if [[ "$py_version" != 3.11 ]]; then
  warn "FEHLER: $python_bin ist Python $py_version, verlangt ist 3.11."
  exit 1
fi
say "  Interpreter: $python_bin"

# Reinstall only when requirements.txt or pyproject.toml changed.
stamp_file=.venv/.setup-stamp
want_stamp=$(cat requirements.txt pyproject.toml | shasum -a 256 | cut -d' ' -f1)
have_stamp=$(cat "$stamp_file" 2>/dev/null || true)

if [[ ! -x .venv/bin/python ]]; then
  run "$python_bin" -m venv .venv
  have_stamp=''
fi

if [[ "$have_stamp" == "$want_stamp" ]]; then
  say "  ok      Pakete aktuell (requirements.txt unverändert)"
else
  say "  Installiere requirements.txt (nutzt den pip-Cache)"
  run .venv/bin/python -m pip install --quiet --upgrade pip
  run .venv/bin/python -m pip install --quiet -r requirements.txt
  run .venv/bin/python -m pip install --quiet -e . --no-deps
  if ! $dry_run; then printf '%s\n' "$want_stamp" > "$stamp_file"; fi
fi

# --- 3. Checks ----------------------------------------------------------------
if $dry_run; then
  say "Dry-run: keine Änderungen ausgeführt."
  exit 0
fi

say "3. Prüfungen"
vdl_file=$(.venv/bin/python -c 'import os, vdl; print(os.path.realpath(vdl.__file__))')
if [[ "$vdl_file" != "$worktree_root/src/vdl/"* ]]; then
  warn "FEHLER: import vdl lädt $vdl_file statt src/ dieses Worktrees."
  exit 1
fi
say "  ok      import vdl -> ${vdl_file#"$worktree_root"/}"
.venv/bin/python -c 'import torch; print("  ok      torch", torch.__version__, "| MPS:", torch.backends.mps.is_available())'

if ! grep -q 'api.wandb.ai' ~/.netrc 2>/dev/null && [[ -z "${WANDB_API_KEY:-}" ]]; then
  say "  HINWEIS W&B nicht angemeldet: .venv/bin/wandb login"
fi

say ''
say "Setup abgeschlossen. Aktivieren: source .venv/bin/activate"
