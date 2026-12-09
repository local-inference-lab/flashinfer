"""Static storage contracts for packed weight-only codecs.

These properties are consumed while preparing weights and constructing CuTe
kernels. Codec selection is never a device runtime argument.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class BlockCodec:
    name: str
    block_weights: int
    payload_bytes: int
    base_bytes: int
    subscale_bytes: int
    grid_entries: int = 0

    @property
    def block_bytes(self) -> int:
        return self.payload_bytes + self.base_bytes + self.subscale_bytes

    @property
    def metadata_bytes(self) -> int:
        return self.base_bytes + self.subscale_bytes

    @property
    def pack_factor(self) -> int:
        if self.block_weights % self.payload_bytes != 0:
            raise ValueError(
                f"codec {self.name!r} has non-integer pack factor "
                f"{self.block_weights}/{self.payload_bytes}"
            )
        return self.block_weights // self.payload_bytes

    @property
    def storage_bits(self) -> int:
        if (self.payload_bytes * 8) % self.block_weights != 0:
            raise ValueError(
                f"codec {self.name!r} has non-integer storage width "
                f"{self.payload_bytes * 8}/{self.block_weights} bits"
            )
        return (self.payload_bytes * 8) // self.block_weights

    def storage_bytes(self, logical_k: int) -> int:
        k = int(logical_k)
        if k < 0 or (k * self.payload_bytes) % self.block_weights != 0:
            raise ValueError(
                f"logical K={k} is incompatible with codec {self.name!r} "
                f"({self.payload_bytes} payload bytes per {self.block_weights} weights)"
            )
        return (k * self.payload_bytes) // self.block_weights

    def logical_weights(self, storage_bytes: int) -> int:
        nbytes = int(storage_bytes)
        if nbytes < 0 or (nbytes * self.block_weights) % self.payload_bytes != 0:
            raise ValueError(
                f"storage width {nbytes} bytes is incompatible with codec {self.name!r}"
            )
        return (nbytes * self.block_weights) // self.payload_bytes

    def lut_bytes(self, *, selectors: bool = False) -> int:
        return self.grid_entries * (8 if selectors else 16)


IQ2_CODECS = ("iq2_xs", "iq2_xxs")
BLOCK_CODECS = (*IQ2_CODECS, "q8_0")
NRV2_DENSE_CODECS = ("nrv2", "nrv2_g64", "nrv2_g32", "nrv2_g16")
NRV3_DENSE_CODECS = ("nrv3_g128", "nrv3_g64", "nrv3_g32", "nrv3_g16")
PRQ_DENSE_CODECS = (*NRV2_DENSE_CODECS, *NRV3_DENSE_CODECS)
# PRQ2/PRQ3 codecs use packed seed tiles and signed E4M3 scales without LUTs.
DENSE_BLOCK_CODECS = (*BLOCK_CODECS, *PRQ_DENSE_CODECS)
_CODECS = {
    "iq2_xs": BlockCodec("iq2_xs", 256, 64, 2, 8, 512),
    "iq2_xxs": BlockCodec("iq2_xxs", 256, 64, 2, 0, 256),
    "q8_0": BlockCodec("q8_0", 32, 32, 2, 0),
}

_PRQ_DENSE_CODECS = {
    "nrv2": BlockCodec("nrv2", 256, 64, 2, 0),
    "nrv2_g64": BlockCodec("nrv2_g64", 256, 64, 4, 0),
    "nrv2_g32": BlockCodec("nrv2_g32", 256, 64, 8, 0),
    "nrv2_g16": BlockCodec("nrv2_g16", 256, 64, 16, 0),
    "nrv3_g128": BlockCodec("nrv3_g128", 256, 96, 2, 0),
    "nrv3_g64": BlockCodec("nrv3_g64", 256, 96, 4, 0),
    "nrv3_g32": BlockCodec("nrv3_g32", 256, 96, 8, 0),
    "nrv3_g16": BlockCodec("nrv3_g16", 256, 96, 16, 0),
}


def prq_group_size(name: str) -> int:
    """Return the signed E4M3 scale group size (16, 32, 64, or 128) for a PRQ codec."""
    try:
        spec = _PRQ_DENSE_CODECS[name]
    except KeyError as exc:
        raise ValueError(f"unsupported PRQ dense codec {name!r}") from exc
    return spec.block_weights // spec.base_bytes


def block_codec(name: str) -> BlockCodec:
    try:
        return _CODECS[name]
    except KeyError as exc:
        raise ValueError(f"unsupported packed block codec {name!r}") from exc


def dense_block_codec(name: str) -> BlockCodec:
    """Include PRQ storage only where the dense decoder is implemented."""
    if name in _PRQ_DENSE_CODECS:
        return _PRQ_DENSE_CODECS[name]
    return block_codec(name)
