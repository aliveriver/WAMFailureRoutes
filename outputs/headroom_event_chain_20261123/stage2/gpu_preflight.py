"""Prove CUDA ordinal and the actual robosuite EGL display use the same RTX 4090."""
import csv
import ctypes as ct
from datetime import datetime
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import uuid


def smi(*arguments):
    return subprocess.check_output(["nvidia-smi", *arguments], text=True, timeout=20).strip()


def pci(value):
    domain, bus, function = value.strip().lower().split(":")
    return f"{int(domain, 16):04x}:{bus}:{function}"


def snapshot(index):
    full = smi()
    fields = "index,name,uuid,pci.bus_id,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,compute_mode"
    rows = smi(f"--query-gpu={fields}", "--format=csv,noheader,nounits")
    columns = [line.strip() for line in fields.split(",")]
    cards = [dict(zip(columns, row)) for row in csv.reader(rows.splitlines(), skipinitialspace=True)]
    selected, = [card for card in cards if int(card["index"]) == index]
    processes = smi("--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits")
    compute = [{"uuid": row[0], "pid": int(row[1]), "process": row[2], "memory_mib": row[3]}
               for row in csv.reader(processes.splitlines(), skipinitialspace=True)]
    graphics = smi("pmon", "-i", str(index), "-c", "1")
    occupants = {item["pid"] for item in compute if item["uuid"] == selected["uuid"]}
    for line in full.splitlines():
        row = re.match(r"\|\s+(\d+)\s+\S+\s+\S+\s+(\d+)\s+\S+\s+", line)
        if row and int(row[1]) == index:
            occupants.add(int(row[2]))
    for line in graphics.splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[0] == str(index) and fields[1].isdigit():
            occupants.add(int(fields[1]))
    owners = [subprocess.run(["ps", "-p", str(pid), "-o", "pid=,user=,comm="], text=True, capture_output=True,
                             timeout=5).stdout.strip() for pid in sorted(occupants)]
    return {"at": datetime.now().astimezone().isoformat(), "nvidia_smi": full, "cards": cards,
            "compute_processes": compute, "pmon": graphics, "selected": selected,
            "preexisting_pids": sorted(occupants), "process_owners": owners}


def checked_cuda():
    cuda = ct.CDLL("libcuda.so.1")

    def call(name, *args):
        code = getattr(cuda, name)(*args)
        if code != 0:
            raise RuntimeError(f"{name} failed with CUDA driver result {code}")

    call("cuInit", 0)
    count, device = ct.c_int(), ct.c_int()
    call("cuDeviceGetCount", ct.byref(count))
    if count.value != 1:
        raise RuntimeError(f"CUDA_VISIBLE_DEVICES did not isolate one card: {count.value}")
    call("cuDeviceGet", ct.byref(device), 0)
    address = ct.create_string_buffer(32)
    identifier = (ct.c_ubyte * 16)()
    call("cuDeviceGetPCIBusId", address, len(address), device)
    call("cuDeviceGetUuid", ct.byref(identifier), device)
    return {"ordinal": 0, "pci": pci(address.value.decode()), "uuid": f"GPU-{uuid.UUID(bytes=bytes(identifier))}"}


def checked_egl(index, selected):
    from robosuite.renderers.context import egl_context

    library = ct.CDLL("libEGL.so.1")
    library.eglGetProcAddress.argtypes = [ct.c_char_p]
    library.eglGetProcAddress.restype = ct.c_void_p

    def entry(name, restype, *argument_types):
        pointer = library.eglGetProcAddress(name.encode())
        if not pointer:
            raise RuntimeError(f"EGL extension query unavailable: {name}")
        return ct.CFUNCTYPE(restype, *argument_types)(pointer)

    query_display = entry("eglQueryDisplayAttribEXT", ct.c_uint, ct.c_void_p, ct.c_int, ct.POINTER(ct.c_ssize_t))
    query_string = entry("eglQueryDeviceStringEXT", ct.c_char_p, ct.c_void_p, ct.c_int)
    context = egl_context.EGLGLContext(32, 32, device_id=index)
    try:
        context.make_current()
        pointer = ct.c_ssize_t()
        display = ct.cast(egl_context.EGL_DISPLAY, ct.c_void_p)
        if not query_display(display, 0x322C, ct.byref(pointer)) or not pointer.value:
            raise RuntimeError("EGL display did not resolve to a physical device")
        extensions = query_string(pointer.value, 0x3055).decode().split()
        nodes = {name: query_string(pointer.value, token) for name, token in
                 (("EGL_EXT_device_drm_render_node", 0x3377), ("EGL_EXT_device_drm", 0x3233)) if name in extensions}
        paths = [Path(node.decode()) for node in nodes.values() if node]
        pci_ids = {pci((Path("/sys/class/drm") / path.name / "device").resolve(strict=True).name) for path in paths}
        if not pci_ids or pci_ids != {pci(selected["pci.bus_id"])}:
            raise RuntimeError(f"EGL render nodes {paths} resolve to {pci_ids}, expected {selected['pci.bus_id']}")
        egl_devices = egl_context.EGL.eglQueryDevicesEXT()
        if ct.cast(egl_devices[index], ct.c_void_p).value != pointer.value:
            raise RuntimeError("EGL display resolved to a different index than MUJOCO_EGL_DEVICE_ID")
        return {"egl_index": index, "pci": next(iter(pci_ids)), "uuid": selected["uuid"],
                "drm_nodes": [str(path) for path in paths], "extensions": extensions}
    finally:
        context.free()


def require_headroom(evidence, peak_mib, reserve_mib):
    selected = evidence["selected"]
    free = int(selected["memory.free"])
    if ("RTX 4090" not in selected["name"] or int(selected["temperature.gpu"]) >= 80
            or selected["compute_mode"] != "Default" or free < peak_mib + reserve_mib):
        raise RuntimeError(f"selected GPU has no verified safe headroom: {selected}, need {peak_mib + reserve_mib} MiB free")
    if any(not row for row in evidence["process_owners"]):
        raise RuntimeError(f"pre-existing GPU process changed or has unknown owner: {evidence['preexisting_pids']}")


def device_mapping(index, first, peak_mib, reserve_mib):
    if (os.environ["CUDA_VISIBLE_DEVICES"], os.environ["MUJOCO_EGL_DEVICE_ID"], os.environ["CUDA_DEVICE_ORDER"]) != (
            str(index), str(index), "PCI_BUS_ID"):
        raise ValueError("set CUDA_DEVICE_ORDER=PCI_BUS_ID and explicitly set both device selectors to the verified index")
    require_headroom(first, peak_mib, reserve_mib)
    second = first
    if first["preexisting_pids"]:
        time.sleep(5)
        second = snapshot(index)
        require_headroom(second, peak_mib, reserve_mib)
        if (second["preexisting_pids"] != first["preexisting_pids"] or
                abs(int(first["selected"]["memory.used"]) - int(second["selected"]["memory.used"])) > 512):
            raise RuntimeError("shared GPU occupants or VRAM are unstable; do not launch")
    selected = second["selected"]
    cuda, egl = checked_cuda(), checked_egl(index, selected)
    if (cuda["pci"], cuda["uuid"]) != (egl["pci"], egl["uuid"]):
        raise RuntimeError(f"CUDA/MuJoCo physical mapping mismatch: {cuda}, {egl}")
    return {"cuda": cuda, "mujoco_egl": egl, "uuid": cuda["uuid"], "shared": bool(second["preexisting_pids"]),
            "secondary_snapshot": second if second is not first else None,
            "project_peak_mib": peak_mib, "required_spare_mib": reserve_mib,
            "initial_margin_mib": int(selected["memory.free"]) - peak_mib,
            "environment": {key: os.environ[key] for key in ("CUDA_VISIBLE_DEVICES", "MUJOCO_EGL_DEVICE_ID", "CUDA_DEVICE_ORDER", "MUJOCO_GL")}}


def storage(project, added_bytes):
    blocks = int(subprocess.check_output(["du", "-sB1", str(project)], text=True, timeout=90).split()[0])
    free = shutil.disk_usage(project).free
    cap = 256 * 2 ** 30
    reserve = 30 * 2 ** 30
    return {"project": str(project), "project_bytes": blocks, "free_bytes": free,
            "projected_batch_bytes": added_bytes, "cap_bytes": cap, "required_free_bytes": reserve,
            "pass": blocks + added_bytes <= cap and free - added_bytes >= reserve}
