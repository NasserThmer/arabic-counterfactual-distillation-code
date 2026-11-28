"""Read this project's CPU float32 teacher caches on a machine without PyTorch."""
import io
import pickle
import struct
import zipfile
from collections import OrderedDict


class ArchiveReader(pickle.Unpickler):
    def __init__(self, archive, prefix):
        super().__init__(io.BytesIO(archive.read(prefix + "data.pkl")))
        self.archive = archive
        self.prefix = prefix

    def find_class(self, module, name):
        supported = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch", "FloatStorage"): "float32",
            ("torch._utils", "_rebuild_tensor_v2"): self.rows,
        }
        return supported[(module, name)]

    def persistent_load(self, reference):
        kind, dtype, key, device, size = reference
        if (kind, dtype, device) != ("storage", "float32", "cpu") or not key.isdigit():
            raise ValueError("Unexpected storage descriptor")
        raw = self.archive.read(self.prefix + "data/" + key)
        if len(raw) != 4 * size:
            raise ValueError("Unexpected float32 storage size")
        return raw

    @staticmethod
    def rows(raw, offset, shape, stride, requires_grad, hooks):
        if (offset, shape[1:], stride) != (0, (2,), (2, 1)) or len(raw) != 8 * shape[0]:
            raise ValueError("Expected a contiguous two-column float32 matrix")
        return list(struct.iter_unpack("<ff", raw))


def read_cache(path):
    """Only accepts the little-endian tensor layout used by the verified source files."""
    with zipfile.ZipFile(path) as archive:
        headers = [name for name in archive.namelist() if name.endswith("/data.pkl")]
        if len(headers) != 1:
            raise ValueError("Expected exactly one tensor archive")
        prefix = headers[0][:-len("data.pkl")]
        if archive.read(prefix + "byteorder") != b"little":
            raise ValueError("Unexpected byte order")
        return ArchiveReader(archive, prefix).load()
