#!/usr/bin/env sh
# Stop running Airflow, MLflow, and project background processes for this repo.
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
AIRFLOW_ENV=${AIRFLOW_ENV:-.airflow-venv}
AIRFLOW_HOME=${AIRFLOW_HOME:-$ROOT/.airflow}
MLFLOW_PORT=${MLFLOW_PORT:-5000}

collect_pids() {
    {
        for pattern in \
            "$ROOT/$AIRFLOW_ENV" \
            "mlflow.*$ROOT" \
            "$ROOT/.venv/bin/(arxiv-mrl|mlflow|tensorboard|gunicorn|uvicorn)" \
            "gunicorn.*mlflow" \
            "uvicorn.*mlflow"
        do
            pgrep -f "$pattern" 2>/dev/null || true
        done

        if command -v lsof >/dev/null 2>&1; then
            lsof -nP -i "tcp:$MLFLOW_PORT" -F pc 2>/dev/null | awk '
                /^p/ { pid = substr($0, 2) }
                /^c/ {
                    cmd = tolower(substr($0, 2))
                    if (cmd ~ /(python|mlflow|gunicorn|uvicorn)/ && pid != "") {
                        print pid
                    }
                    pid = ""
                }
            ' || true
        fi
    } | awk -v self="$$" -v parent="$PPID" '
        /^[0-9]+$/ && $1 != self && $1 != parent && !seen[$1]++ { print $1 }
    '
}

expand_children() {
    {
        for pid in "$@"; do
            echo "$pid"
            pgrep -P "$pid" 2>/dev/null || true
        done
    } | awk -v self="$$" -v parent="$PPID" '
        /^[0-9]+$/ && $1 != self && $1 != parent && !seen[$1]++ { print $1 }
    '
}

pids=$(collect_pids)
if [ -n "$pids" ]; then
    # shellcheck disable=SC2086
    pids=$(expand_children $pids)
fi

if [ -z "$pids" ]; then
    echo "Nothing running (Airflow, MLflow, or project workers)."
    rm -f "$AIRFLOW_HOME"/*.pid 2>/dev/null || true
    exit 0
fi

echo "Stopping processes:"
for pid in $pids; do
    cmd=$(ps -p "$pid" -o command= 2>/dev/null || true)
    if [ -n "$cmd" ]; then
        echo "  [$pid] $cmd"
    else
        echo "  [$pid]"
    fi
done

# shellcheck disable=SC2086
kill -TERM $pids 2>/dev/null || true

# Wait up to 3 seconds for graceful shutdown.
i=0
while [ "$i" -lt 15 ]; do
    alive=""
    for pid in $pids; do
        if kill -0 "$pid" 2>/dev/null; then
            alive="$alive $pid"
        fi
    done
    if [ -z "$alive" ]; then
        break
    fi
    sleep 0.2
    i=$((i + 1))
done

if [ -n "${alive:-}" ]; then
    echo "Force killing remaining processes:$alive"
    # shellcheck disable=SC2086
    kill -KILL $alive 2>/dev/null || true
fi

rm -f "$AIRFLOW_HOME"/*.pid 2>/dev/null || true
echo "Stopped."
