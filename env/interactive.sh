# Source-only, auto-launch Slurm+Pyxis interactive container
# Usage:
#   source env/interactive.sh
# Overrides:
#   SD_PARTITION=A100-40GB SD_USE_GRES=0 source env/interactive.sh
#   SD_IMMEDIATE=600 source env/interactive.sh

# Must be run from bash (arrays, BASH_SOURCE, etc.)
if [[ -z "${BASH_VERSION:-}" ]]; then
  echo "ERROR: This script must be sourced from bash (not sh/zsh)." >&2
  echo "Try: bash --noprofile --norc, then: source env/interactive.sh" >&2
  return 2 2>/dev/null || exit 2
fi

# Must be sourced
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "ERROR: Use: source env/interactive.sh" >&2
  exit 2
fi

_sd_interactive_main() (
  set -u

  # ---------- defaults ----------
  local SD_PARTITION="${SD_PARTITION:-A100-40GB,A100-80GB,RTXA6000-AV,L40S-AV,A100-RP,A100-PCI,RTXA6000}"
  local SD_GPUS="${SD_GPUS:-1}"
  local SD_CPUS="${SD_CPUS:-16}"
  local SD_MEM="${SD_MEM:-24G}"
  local SD_TIME="${SD_TIME:-04:00:00}"
  local SD_IMMEDIATE="${SD_IMMEDIATE:-3600}"
  local SD_USE_GRES="${SD_USE_GRES:-1}"
  local SD_EXCLUDE="${SD_EXCLUDE:-}"
  local SD_DRYRUN="${SD_DRYRUN:-0}"

  local SD_CONTAINER_IMAGE="${SD_CONTAINER_IMAGE:-/netscratch/akdogan/containers/scenario-dreamer_pytorch_23.12.sqsh}"

  local HOST_PWD
  HOST_PWD="$(pwd)"
  local SD_CONTAINER_MOUNTS="${SD_CONTAINER_MOUNTS:-/netscratch:/netscratch:rw,${HOST_PWD}:${HOST_PWD}:rw}"

  # ---------- preflight ----------
  echo "[interactive] preflight..."
  echo "  partition : $SD_PARTITION"
  echo "  gpus      : $SD_GPUS (use_gres=$SD_USE_GRES)"
  echo "  cpus      : $SD_CPUS"
  echo "  mem       : $SD_MEM"
  echo "  time      : $SD_TIME"
  echo "  immediate : $SD_IMMEDIATE"
  echo "  image     : $SD_CONTAINER_IMAGE"
  echo "  workdir   : $HOST_PWD"
  echo "  mounts    : $SD_CONTAINER_MOUNTS"
  echo "  dryrun    : $SD_DRYRUN"

  if ! command -v srun >/dev/null 2>&1; then
    echo "ERROR: 'srun' not found in PATH. Are you on a Slurm login node / did you load the Slurm module?" >&2
    return 1
  fi

  # Check whether this Slurm has container flags (Pyxis/native). If not, fail early with a helpful message.
  if ! srun --help 2>&1 | grep -q -- "--container-image"; then
    echo "ERROR: Your 'srun' does not support --container-image." >&2
    echo "This usually means the Slurm container plugin (e.g., Pyxis/Enroot) isn't available in this environment." >&2
    echo "Fix: load the cluster module that provides Pyxis, or run from a node/partition where containers are enabled." >&2
    echo "As a quick check, run: srun --help | grep container" >&2
    return 1
  fi

  if [[ "$SD_USE_GRES" != "0" && "$SD_USE_GRES" != "1" ]]; then
    echo "ERROR: SD_USE_GRES must be 0 or 1 (got: $SD_USE_GRES)." >&2
    return 1
  fi

  if [[ ! "$SD_IMMEDIATE" =~ ^[0-9]+$ ]] || (( SD_IMMEDIATE < 1 || SD_IMMEDIATE > 3600 )); then
    echo "ERROR: SD_IMMEDIATE must be an integer in [1, 3600] (got: $SD_IMMEDIATE)." >&2
    return 1
  fi

  if [[ ! -f "$SD_CONTAINER_IMAGE" ]]; then
    echo "ERROR: container image not found: $SD_CONTAINER_IMAGE" >&2
    return 1
  fi

  # Basic mount existence check (host side)
  local IFS=','
  local -a _mnts=()
  read -ra _mnts <<< "$SD_CONTAINER_MOUNTS"
  local m host_path
  for m in "${_mnts[@]}"; do
    host_path="${m%%:*}"
    if [[ ! -e "$host_path" ]]; then
      echo "ERROR: mount host path does not exist: $host_path" >&2
      echo "Fix SD_CONTAINER_MOUNTS to only include real paths." >&2
      return 1
    fi
  done

  # GPU args
  local -a GPU_ARGS=()
  if [[ "$SD_USE_GRES" == "1" ]]; then
    GPU_ARGS+=(--gres="gpu:${SD_GPUS}")
  else
    GPU_ARGS+=(--gpus="${SD_GPUS}")
  fi

  local -a EX_ARGS=()
  if [[ -n "$SD_EXCLUDE" ]]; then
    EX_ARGS+=(--exclude="$SD_EXCLUDE")
  fi

  # Build and print the command (so you can see exactly what's run)
  local -a CMD=(srun --pty
    --partition="$SD_PARTITION"
    "${GPU_ARGS[@]}"
    "${EX_ARGS[@]}"
    --cpus-per-task="$SD_CPUS"
    --mem="$SD_MEM"
    --nodes=1
    --time="$SD_TIME"
    --immediate="$SD_IMMEDIATE"
    --container-image="$SD_CONTAINER_IMAGE"
    --container-workdir="$HOST_PWD"
    --container-mounts="$SD_CONTAINER_MOUNTS"
    /bin/bash -i
  )

  echo "[interactive] running:"
  printf '  %q' "${CMD[@]}"
  echo

  if [[ "$SD_DRYRUN" == "1" ]]; then
    echo "[interactive] dry-run enabled; not launching srun."
    return 0
  fi

  # Now actually run it. If it fails, show the exit code.
  "${CMD[@]}"
  local rc=$?
  if [[ "$rc" -ne 0 ]]; then
    echo "ERROR: srun failed with exit code $rc" >&2
    echo "Most common fixes:" >&2
    echo "  1) Cluster policy: ensure SD_TIME<=04:00:00 and SD_IMMEDIATE<=3600" >&2
    echo "  2) Wrong partition: try SD_PARTITION=<your_real_partition>" >&2
    echo "  3) Wrong GPU flag: try SD_USE_GRES=0" >&2
    echo "  4) Bad mounts: try SD_CONTAINER_MOUNTS=\"/netscratch:/netscratch:rw,${HOST_PWD}:${HOST_PWD}:rw\"" >&2
    echo "  5) Container flags unsupported: run 'srun --help | grep container'" >&2
    return "$rc"
  fi
)

_sd_interactive_main
_sd_interactive_rc=$?
unset -f _sd_interactive_main
return "$_sd_interactive_rc"
