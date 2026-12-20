#!/bin/zsh
set -u
cd "${0:A:h}" || exit 1
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
if [[ -x .venv/bin/python3 ]]; then
  interpreter="$PWD/.venv/bin/python3"
elif command -v python3.11 >/dev/null; then
  interpreter="$(command -v python3.11)"
else
  echo "Install Python 3.11, then open this file again. See README.md."
  if [[ -t 0 ]]; then read -r "?Press Return to close. "; fi
  exit 1
fi
"$interpreter" run_foley.py "$@"
result=$?
if (( $# == 0 )) && [[ -t 0 ]]; then read -r "?Press Return to close. "; fi
exit "$result"
