#!/bin/sh
# Rebuild the checksum manifest for every stage directory that exists.
# Kept as a file because the stage name interpolation does not survive PowerShell quoting
# on the way through ssh.
set -e
P=/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123
for st in stage0 stage1 stage1a stage1b stage2 stage3 stage4; do
    if [ -d "$P/$st" ]; then
        printf '%s: ' "$st"
        python3 "$P/stage1/make_sums.py" "$P/$st" 2>&1 | tail -1
    fi
done
