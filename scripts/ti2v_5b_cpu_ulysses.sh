#!/bin/bash
# Eight-process Ulysses on one CPU node. Each rank runs ti2v_5b_cpu_py311.sh.
set -euo pipefail

cd /home/share/sibowen/zhenghao/Wan2.2
mkdir -p outputs

WORLD_SIZE="${ULYSSES_WORLD:-8}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29531}"
export SAVE_FILE="${SAVE_FILE:-/home/share/sibowen/zhenghao/Wan2.2/outputs/ti2v5b_cpu_f5_s1_py311_ulysses${WORLD_SIZE}.mp4}"
export WAN_SAVE_LATENT="${WAN_SAVE_LATENT:-/home/share/sibowen/zhenghao/Wan2.2/outputs/ti2v5b_cpu_f5_s1_py311_ulysses${WORLD_SIZE}_latent.pt}"

if ! command -v numactl >/dev/null 2>&1; then
  echo "numactl is required to bind each rank" >&2
  exit 1
fi

mapfile -t PLACEMENT < <(python3 - <<'PY'
import os

def parse_list(spec):
    cpus = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            cpus.extend(range(int(start), int(end) + 1))
        else:
            cpus.append(int(part))
    return cpus

def read_allowed():
    with open("/proc/self/status", encoding="ascii") as handle:
        for line in handle:
            if line.startswith("Cpus_allowed_list:"):
                return parse_list(line.split(":", 1)[1])
    raise SystemExit("Cpus_allowed_list is missing")

allowed = read_allowed()
online = os.cpu_count() or len(allowed)
# Donau records the cpu request but still lets the process see every core.
# Pinning that list would occupy the whole node. ULYSSES_CPUS is the dsub cpu count.
unconfined = len(allowed) >= max(8, int(online * 0.9))
allowed_set = set(allowed)
nodes = []
base = "/sys/devices/system/node"
for name in sorted(os.listdir(base)):
    if not (name.startswith("node") and name[4:].isdigit()):
        continue
    path = os.path.join(base, name, "cpulist")
    if not os.path.isfile(path):
        continue
    with open(path, encoding="ascii") as handle:
        node_cpus = parse_list(handle.read())
    present = [cpu for cpu in node_cpus if cpu in allowed_set]
    if present:
        nodes.append((int(name[4:]), present, len(present) == len(node_cpus)))

world = int(os.environ.get("ULYSSES_WORLD", "8"))
rows = []
layout_req = os.environ.get("ULYSSES_LAYOUT", "").strip()
if layout_req == "die":
    # First `world` compute NUMAs, numeric order. World 4 is DIE 0 (NUMA 0-3).
    # The last core of each 38-core NUMA is reserved for the OS.
    compute = []
    for node_id, present, _full in nodes:
        usable = [cpu for cpu in present if cpu % 38 != 37]
        if len(present) >= 8 and usable:
            compute.append((node_id, usable))
    compute.sort(key=lambda item: item[0])
    if len(compute) < world:
        raise SystemExit(
            f"ULYSSES_LAYOUT=die needs {world} compute NUMAs, found {len(compute)}")
    raw = os.environ.get("ULYSSES_CPUS", "").strip()
    if not raw.isdigit():
        raise SystemExit("ULYSSES_LAYOUT=die requires ULYSSES_CPUS")
    requested = int(raw)
    if requested < world:
        raise SystemExit(f"ULYSSES_CPUS={requested} is below {world}")
    base_n, extra = divmod(requested, world)
    chosen = []
    # One compute NUMA has about 32 GiB. Each rank loads a full T5, DiT and
    # VAE, about 34 GiB, so binding memory to that one NUMA is killed.
    # Four copies fit in the eight NUMAs of this socket, and stay off the
    # other socket. CPUs stay on the first DIE.
    socket_nodes = [str(node_id) for node_id, _cpus in compute[:min(8, len(compute))]]
    mem_nodes = ",".join(socket_nodes)
    for rank, (node_id, cpus) in enumerate(compute[:world]):
        threads = min(base_n + (1 if rank < extra else 0), len(cpus))
        if threads < 1:
            raise SystemExit(f"NUMA {node_id} has no usable cpu")
        rows.append((threads, mem_nodes, ",".join(str(cpu) for cpu in cpus)))
        chosen.append(str(node_id))
    layout = "die nodes=" + ",".join(chosen) + " mem=" + mem_nodes
elif unconfined:
    raw = os.environ.get("ULYSSES_CPUS", "").strip()
    if not raw.isdigit():
        raise SystemExit(
            "Cpus_allowed_list covers the whole node. "
            "Set ULYSSES_CPUS to the cpu count passed to dsub.")
    requested = int(raw)
    if requested < world:
        raise SystemExit(f"ULYSSES_CPUS={requested} is below {world}")
    base_n, extra = divmod(requested, world)
    for rank in range(world):
        rows.append((base_n + (1 if rank < extra else 0), "-", "-"))
    layout = "unconfined"
else:
    full_nodes = [node for node in nodes if node[2]]
    if len(full_nodes) >= world and len(full_nodes) % world == 0:
        per = len(full_nodes) // world
        for rank in range(world):
            chunk = full_nodes[rank * per:(rank + 1) * per]
            cpus = [cpu for node in chunk for cpu in node[1]]
            mem = ",".join(str(node[0]) for node in chunk)
            rows.append((len(cpus), mem, ",".join(str(cpu) for cpu in cpus)))
        layout = "numa"
    else:
        if len(allowed) < world:
            raise SystemExit(
                f"need at least {world} CPUs, Cpus_allowed_list has {len(allowed)}")
        cpu_to_node = {}
        for node_id, present, _full in nodes:
            for cpu in present:
                cpu_to_node[cpu] = node_id
        base_n, extra = divmod(len(allowed), world)
        index = 0
        for rank in range(world):
            count = base_n + (1 if rank < extra else 0)
            cpus = allowed[index:index + count]
            index += count
            mem_ids = []
            for cpu in cpus:
                node_id = cpu_to_node.get(cpu)
                if node_id is not None and node_id not in mem_ids:
                    mem_ids.append(node_id)
            mem = ",".join(str(node_id) for node_id in mem_ids) or "-"
            rows.append((len(cpus), mem, ",".join(str(cpu) for cpu in cpus)))
        layout = "cpuset"

print(
    f"# layout={layout} allowed={len(allowed)} online={online} nodes={len(nodes)}",
    flush=True)
for threads, mem, cpu_spec in rows:
    print(f"{threads} {mem} {cpu_spec}", flush=True)
PY
)

echo "PLACEMENT ${PLACEMENT[0]}"
if [[ "${#PLACEMENT[@]}" -ne $((WORLD_SIZE + 1)) ]]; then
  printf '%s\n' "${PLACEMENT[@]}" >&2
  echo "expected ${WORLD_SIZE} rank lines" >&2
  exit 1
fi

pids=()
for rank in $(seq 0 $((WORLD_SIZE - 1))); do
  line="${PLACEMENT[$((rank + 1))]}"
  threads="${line%% *}"
  rest="${line#* }"
  mem="${rest%% *}"
  cpus="${rest#* }"
  echo "LAUNCH rank=${rank} threads=${threads} membind=${mem}"
  log="${ULYSSES_LOG_PREFIX:-outputs/ulysses_f5_s1}_rank${rank}.log"
  # DIE placement keeps the numactl mask on the main thread. OMP_PROC_BIND
  # would shrink that mask to one core before the GEMM binder reads it.
  cmd=(
    env "RANK=${rank}" "LOCAL_RANK=${rank}" "WORLD_SIZE=${WORLD_SIZE}"
    "MASTER_ADDR=${MASTER_ADDR}" "MASTER_PORT=${MASTER_PORT}"
    "OMP_NUM_THREADS=${threads}"
  )
  if [[ "${PLACEMENT[0]}" != *"layout=die"* ]]; then
    cmd+=(OMP_PROC_BIND=close OMP_PLACES=cores)
  fi
  cmd+=(bash scripts/ti2v_5b_cpu_py311.sh)
  if [[ "${mem}" == "-" ]]; then
    "${cmd[@]}" >"${log}" 2>&1 &
  elif [[ "${PLACEMENT[0]}" == *"layout=die"* ]]; then
    numactl --physcpubind="${cpus}" --interleave="${mem}" "${cmd[@]}" >"${log}" 2>&1 &
  elif [[ -n "${mem}" ]]; then
    numactl --physcpubind="${cpus}" --membind="${mem}" "${cmd[@]}" >"${log}" 2>&1 &
  else
    numactl --physcpubind="${cpus}" "${cmd[@]}" >"${log}" 2>&1 &
  fi
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done

echo "ULYSSES_EXIT ${status}"
exit "${status}"
