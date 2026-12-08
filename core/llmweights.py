"""Lectura de safetensors sin torch: BF16, memory-mapping, y modelos fragmentados.
Cero dependencias fuera de numpy."""
import json, mmap, os, struct
import numpy as np

_DT = {"F32": np.float32, "F16": np.float16, "F64": np.float64,
       "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8,
       "U8": np.uint8, "BOOL": np.bool_}

class _File:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.header = json.loads(self.f.read(n))
        self.data_start = 8 + n
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)

    def get(self, name):
        h = self.header[name]
        b, e = h["data_offsets"]
        raw = self.mm[self.data_start + b: self.data_start + e]
        dt = h["dtype"]
        if dt == "BF16":
            a = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif dt == "F16":
            a = np.frombuffer(raw, np.float16).astype(np.float32)
        elif dt == "F32":
            a = np.frombuffer(raw, np.float32)
        else:
            a = np.frombuffer(raw, _DT[dt])
        return a.reshape(h["shape"])

    def raw(self, name):
        b, e = self.header[name]["data_offsets"]
        return memoryview(self.mm)[self.data_start + b: self.data_start + e]


class Model:
    """Acepta un .safetensors suelto o un directorio con index.json."""
    def __init__(self, path):
        if os.path.isdir(path):
            idx = os.path.join(path, "model.safetensors.index.json")
            if os.path.exists(idx):
                self.map = json.load(open(idx))["weight_map"]
            else:
                maps = [f for f in os.listdir(path) if f.endswith(".safetensors")]
                assert len(maps) == 1, f"varios safetensors sin index en {path}"
                f = _File(os.path.join(path, maps[0]))
                self.map = {k: maps[0] for k in f.header if k != "__metadata__"}
            self.files = {fn: _File(os.path.join(path, fn)) for fn in set(self.map.values())}
        else:
            f = _File(path)
            self.map = {k: os.path.basename(path) for k in f.header if k != "__metadata__"}
            self.files = {os.path.basename(path): f}

    def names(self):
        return list(self.map)

    def _h(self, name):
        return self.files[self.map[name]].header[name]

    def shape(self, name): return tuple(self._h(name)["shape"])
    def dtype(self, name): return self._h(name)["dtype"]

    def bytes(self, name):
        b, e = self._h(name)["data_offsets"]; return e - b

    def get(self, name):
        return self.files[self.map[name]].get(name)

    def raw(self, name):
        return self.files[self.map[name]].raw(name)
