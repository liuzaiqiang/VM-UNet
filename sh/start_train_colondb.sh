#!/usr/bin/env bash
set -euo pipefail
# ColonDB: independent train/val/test, EMCAD paper parameters, original VM-UNet.
SELECTION_METRIC="${SELECTION_METRIC:-dice}" BEST_DICE_THRESHOLD="${BEST_DICE_THRESHOLD:-0}" \
exec bash "$(dirname "${BASH_SOURCE[0]}")/_launch.sh" train colondb "$@"
