"""Minimal reader for R XDR serialization (RDX2/RDX3 .RData / RDS), pure numpy.

Returns Python objects:
  numeric/int/logical vectors -> RVec (numpy array + attrs)
  character vectors           -> RVec(list[str|None])
  lists (VECSXP)              -> RList (list + attrs)
  pairlists                   -> list of (tag, value)
"""
import struct
import numpy as np


class RVec:
    __slots__ = ("data", "attrs", "rtype")

    def __init__(self, data, attrs=None, rtype=None):
        self.data = data
        self.attrs = attrs or {}
        self.rtype = rtype

    def __repr__(self):
        n = len(self.data) if hasattr(self.data, "__len__") else "?"
        return f"RVec(type={self.rtype}, n={n}, attrs={list(self.attrs)})"


class RList:
    __slots__ = ("items", "attrs")

    def __init__(self, items, attrs=None):
        self.items = items
        self.attrs = attrs or {}

    def names(self):
        nm = self.attrs.get("names")
        return nm.data if nm is not None else None

    def __getitem__(self, k):
        if isinstance(k, str):
            return self.items[self.names().index(k)]
        return self.items[k]

    def __len__(self):
        return len(self.items)

    def __repr__(self):
        return f"RList(n={len(self.items)}, attrs={list(self.attrs)})"


class RSym:
    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"RSym({self.name})"


class Reader:
    def __init__(self, buf):
        self.b = memoryview(buf)
        self.p = 0
        self.refs = []

    def i(self):
        v = struct.unpack_from(">i", self.b, self.p)[0]
        self.p += 4
        return v

    def length(self):
        n = self.i()
        if n == -1:
            hi = self.i()
            lo = self.i()
            n = (hi << 32) + (lo & 0xFFFFFFFF)
        return n

    def header(self):
        magic = bytes(self.b[self.p:self.p + 5])
        if magic[:4] in (b"RDX2", b"RDX3"):
            self.p += 5
        fmt = bytes(self.b[self.p:self.p + 2])
        assert fmt == b"X\n", fmt
        self.p += 2
        ver = self.i()
        self.i()
        self.i()
        if ver == 3:
            n = self.i()
            self.p += n

    def charsxp(self):
        n = self.i()
        if n == -1:
            return None
        s = bytes(self.b[self.p:self.p + n]).decode("utf-8", "replace")
        self.p += n
        return s

    def attrs_to_dict(self, pl):
        d = {}
        if pl is None:
            return d
        for tag, val in pl:
            d[tag.name if isinstance(tag, RSym) else str(tag)] = val
        return d

    def item(self):
        flags = self.i()
        t = flags & 0xFF
        has_attr = bool(flags & (1 << 9))
        has_tag = bool(flags & (1 << 10))

        if t == 254:  # NILVALUE
            return None
        if t in (253, 252, 251, 250, 242, 241):
            return f"<special {t}>"
        if t == 255:  # REFSXP
            idx = flags >> 8
            if idx == 0:
                idx = self.i()
            return self.refs[idx - 1]
        if t in (247, 249, 248):  # PERSIST / NAMESPACE / PACKAGE
            # stored as STRSXP-like: int 0, length, then charsxps
            self.i()
            n = self.i()
            vals = [self.item() for _ in range(n)]
            obj = ("<ns>", vals)
            self.refs.append(obj)
            return obj
        if t == 1:  # SYMSXP
            nm = self.item()
            s = RSym(nm if isinstance(nm, str) else str(nm))
            self.refs.append(s)
            return s
        if t == 9:  # CHARSXP
            return self.charsxp()
        if t in (2, 6, 3, 5, 17, 239, 240):  # pairlist-like
            out = []
            while True:
                attr = self.item() if has_attr else None
                tag = self.item() if has_tag else None
                car = self.item()
                out.append((tag, car))
                # CDR: peek flags
                nf = struct.unpack_from(">i", self.b, self.p)[0]
                nt = nf & 0xFF
                if nt in (2, 6, 3, 5, 17, 239, 240):
                    self.p += 4
                    flags = nf
                    has_attr = bool(flags & (1 << 9))
                    has_tag = bool(flags & (1 << 10))
                    continue
                cdr = self.item()
                if cdr is not None:
                    out.append((None, cdr))
                break
            return out
        if t == 4:  # ENVSXP
            locked = self.i()
            env = {"<env>": True}
            self.refs.append(env)
            env["enclos"] = self.item()
            env["frame"] = self.item()
            env["hashtab"] = self.item()
            env["attrib"] = self.item()
            return env
        if t in (10, 13):  # LGL / INT
            n = self.length()
            a = np.frombuffer(self.b, dtype=">i4", count=n, offset=self.p)
            self.p += 4 * n
            v = RVec(a, None, "lgl" if t == 10 else "int")
            if has_attr:
                v.attrs = self.attrs_to_dict(self.item())
            return v
        if t == 14:  # REAL
            n = self.length()
            a = np.frombuffer(self.b, dtype=">f8", count=n, offset=self.p)
            self.p += 8 * n
            v = RVec(a, None, "real")
            if has_attr:
                v.attrs = self.attrs_to_dict(self.item())
            return v
        if t == 15:  # CPLX
            n = self.length()
            a = np.frombuffer(self.b, dtype=">f8", count=2 * n, offset=self.p)
            self.p += 16 * n
            v = RVec(a, None, "cplx")
            if has_attr:
                v.attrs = self.attrs_to_dict(self.item())
            return v
        if t == 16:  # STRSXP
            n = self.length()
            vals = [self.item() for _ in range(n)]
            v = RVec(vals, None, "str")
            if has_attr:
                v.attrs = self.attrs_to_dict(self.item())
            return v
        if t in (19, 20):  # VECSXP / EXPRSXP
            n = self.length()
            vals = [self.item() for _ in range(n)]
            v = RList(vals)
            if has_attr:
                v.attrs = self.attrs_to_dict(self.item())
            return v
        if t == 24:  # RAW
            n = self.length()
            a = bytes(self.b[self.p:self.p + n])
            self.p += n
            v = RVec(a, None, "raw")
            if has_attr:
                v.attrs = self.attrs_to_dict(self.item())
            return v
        if t == 25:  # S4
            v = RList([])
            if has_attr:
                v.attrs = self.attrs_to_dict(self.item())
            return v
        if t == 238:  # ALTREP
            info = self.item()
            state = self.item()
            attr = self.item()
            cls = info[0][1].name if isinstance(info, list) else str(info)
            return self.altrep(cls, state, attr)
        raise ValueError(f"unsupported SEXP type {t} at {self.p}")

    def altrep(self, cls, state, attr):
        attrs = self.attrs_to_dict(attr) if isinstance(attr, list) else {}
        if cls == "compact_intseq":
            n, start, step = [float(x) for x in state.data]
            a = (start + step * np.arange(int(n))).astype(np.int64)
            return RVec(a, attrs, "int")
        if cls == "compact_realseq":
            n, start, step = [float(x) for x in state.data]
            return RVec(start + step * np.arange(int(n)), attrs, "real")
        if cls == "deferred_string":
            base = state[0][1] if isinstance(state, list) else state
            if isinstance(base, RVec):
                return RVec([str(x) for x in base.data], attrs, "str")
            return RVec([], attrs, "str")
        if cls.startswith("wrap_"):
            x = state.items[0] if isinstance(state, RList) else state
            if isinstance(x, RVec) and attrs:
                x.attrs.update(attrs)
            return x
        return RVec(state, attrs, f"altrep:{cls}")


def read_rdata(path):
    buf = np.memmap(path, dtype=np.uint8, mode="r")
    r = Reader(buf)
    r.header()
    obj = r.item()
    return obj, r
