# Sourced by ops/rl_run.sh and ops/teacher_runs.sh: is the code that makes the attempts the same as in an earlier version?
# Since 31 Dec 2026 every request has a connection of its own (docs/rl-training.md, section 9). That one line of rollout.py changes how a request is sent,
# not what is asked or answered, so it does not count as another version.
one_line() { sed 's/^    client = httpx\.Client(timeout=timeout, limits=httpx\.Limits(max_keepalive_connections=0)) .*$/    client = httpx.Client(timeout=timeout)/'; }
code_of_runs() {   # 16 characters for the code and settings of the runs, the same as before that line was changed
  local f=sdg_pipeline/db_bahn/rollout.py i blob tree
  i=$(mktemp -d) || return 1
  blob=$(git show "HEAD:$f" | one_line | git hash-object -w --stdin) && GIT_INDEX_FILE=$i/index git read-tree HEAD \
    && GIT_INDEX_FILE=$i/index git update-index --cacheinfo "$(git ls-tree HEAD "$f" | cut -d' ' -f1),$blob,$f" \
    && tree=$(GIT_INDEX_FILE=$i/index git write-tree --prefix=sdg_pipeline/db_bahn/) || { rm -rf "$i"; return 1; }
  rm -rf "$i"
  { echo "$tree"; git rev-parse HEAD:agent_format HEAD:config/pipeline_config.yaml; } | sha256sum | cut -c1-16
}
