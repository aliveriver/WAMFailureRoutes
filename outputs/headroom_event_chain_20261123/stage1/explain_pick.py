"""Show exactly what the watcher's picker decides and why, for each GPU."""
import subprocess


def main():
    gpus = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu",
         "--format=csv,noheader"], text=True)
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
         "--format=csv,noheader"], text=True)
    busy = {}
    for line in apps.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        busy.setdefault(parts[0], []).append({"pid": parts[1], "used": parts[2]})
    print("compute apps:")
    for uuid, items in busy.items():
        print(f"  {uuid}: {items}")
    print("\nper-GPU decision:")
    for line in gpus.splitlines():
        index, uuid, name, used, util = [p.strip() for p in line.split(",")]
        used_mib = float(used.split()[0])
        util_pct = float(util.split()[0])
        reasons = []
        if uuid in busy:
            reasons.append(f"has {len(busy[uuid])} compute app(s)")
        if "4090" not in name:
            reasons.append("not a 4090")
        if util_pct != 0:
            reasons.append(f"utilisation {util_pct}%")
        if used_mib >= 512:
            reasons.append(f"{used_mib:.0f} MiB >= 512")
        verdict = "FREE" if not reasons else "skip: " + "; ".join(reasons)
        print(f"  GPU{index} {name}: used={used_mib:.0f} MiB util={util_pct}% -> {verdict}")


if __name__ == "__main__":
    main()
