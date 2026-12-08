#!/usr/bin/env sh
# Delete everything generated under data/ and outputs/
set -eu
cd "$(dirname "$0")/.."

targets="data outputs"
preview=$(git clean -ndX -- $targets)
if [ -z "$preview" ]; then
    echo "Nothing to clear."
    exit 0
fi
echo "$preview"
if [ "${1:-}" != "--yes" ]; then
    printf "Delete the above? [y/N] "
    read -r answer
    case "$answer" in y | Y | yes) ;; *) echo "Aborted."; exit 1 ;; esac
fi
git clean -fdX -- $targets
echo "Cleared."
