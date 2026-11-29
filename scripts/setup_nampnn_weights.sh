#!/bin/sh
# Download the optional NA-MPNN design checkpoint; no model data is committed.
set -eu
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_dir=$(dirname "$script_dir")
checkpoint="$repo_dir/NAMPNN/models/design_model/s_19137.pt"
if [ -s "$checkpoint" ]; then
    echo "NA-MPNN checkpoint already present: $checkpoint"
    exit 0
fi
mkdir -p "$(dirname "$checkpoint")"
partial="$checkpoint.download.$$"
trap 'rm -f "$partial"' EXIT HUP INT TERM
curl --fail --location --retry 3 \
    "https://raw.githubusercontent.com/baker-laboratory/NA-MPNN/aafa32c87b65046a02db152f6e6235a7078e5fef/models/design_model/s_19137.pt" \
    --output "$partial"
mv "$partial" "$checkpoint"
echo "NA-MPNN checkpoint ready: $checkpoint"
