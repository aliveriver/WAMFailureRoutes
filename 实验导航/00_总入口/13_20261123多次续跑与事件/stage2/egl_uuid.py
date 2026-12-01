"""Verify the active MuJoCo EGL display through the NVIDIA device UUID."""
import ctypes
import uuid

from gpu_preflight import pci


def checked_egl_uuid(index, selected):
    from robosuite.renderers.context import egl_context

    library = ctypes.CDLL("libEGL.so.1")
    library.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    library.eglGetProcAddress.restype = ctypes.c_void_p

    def entry(name, result_type, *argument_types):
        pointer = library.eglGetProcAddress(name.encode("ascii"))
        if not pointer:
            raise RuntimeError(f"EGL extension query unavailable: {name}")
        return ctypes.CFUNCTYPE(result_type, *argument_types)(pointer)

    attribute_pointer = ctypes.POINTER(ctypes.c_ssize_t)
    query_display = entry("eglQueryDisplayAttribEXT", ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, attribute_pointer)
    query_device = entry("eglQueryDeviceAttribEXT", ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, attribute_pointer)
    query_string = entry("eglQueryDeviceStringEXT", ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)
    query_binary = entry("eglQueryDeviceBinaryEXT", ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                         ctypes.c_void_p, ctypes.POINTER(ctypes.c_int))
    context = egl_context.EGLGLContext(32, 32, device_id=index)
    try:
        context.make_current()
        display = ctypes.cast(egl_context.EGL_DISPLAY, ctypes.c_void_p)
        device = ctypes.c_ssize_t()
        if not query_display(display, 0x322C, ctypes.byref(device)) or not device.value:
            raise RuntimeError("active EGL display did not resolve to a device")
        configured = egl_context.EGL.eglQueryDevicesEXT()[index]
        if ctypes.cast(configured, ctypes.c_void_p).value != device.value:
            raise RuntimeError(f"active EGL display is not the configured EGL index {index}")
        extensions = query_string(device.value, 0x3055)
        required = {b"EGL_EXT_device_persistent_id", b"EGL_NV_device_cuda"}
        if extensions is None or not required <= set(extensions.split()):
            raise RuntimeError(f"active EGL device lacks NVIDIA UUID/ordinal evidence: {extensions!r}")
        binary = ctypes.create_string_buffer(16)
        length = ctypes.c_int()
        if not query_binary(device.value, 0x335C, len(binary), binary, ctypes.byref(length)) or length.value != 16:
            raise RuntimeError("active EGL device did not return a 16-byte physical UUID")
        identifier = f"GPU-{uuid.UUID(bytes=binary.raw)}"
        ordinal = ctypes.c_ssize_t(-1)
        if not query_device(device.value, 0x323A, ctypes.byref(ordinal)) or ordinal.value != 0:
            raise RuntimeError(f"active EGL device does not identify visible CUDA ordinal 0: {ordinal.value}")
        if identifier != selected["uuid"]:
            raise RuntimeError(f"EGL UUID {identifier} differs from selected physical GPU {selected['uuid']}")
        return {"egl_index": index, "visible_cuda_ordinal": ordinal.value, "uuid": identifier,
                "pci": pci(selected["pci.bus_id"]), "pci_source": "nvidia-smi joined by verified binary EGL UUID",
                "uuid_source": "active robosuite EGL display / EGL_DEVICE_UUID_EXT",
                "extensions": extensions.decode("ascii").split()}
    finally:
        context.free()
