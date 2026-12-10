"""Internal raster image format ``xfc/raster`` (version 1). Standard library only.

A ``Raster`` is one image (or the frames of an animation / the pages of a multi-page file) as
uncompressed pixels plus metadata:

- ``width`` × ``height`` pixels, ``mode`` = channel layout (see ``MODES``), ``bit_depth`` = bits
  per channel (8 or 16; 16-bit samples are little-endian);
- ``frames``: one or more pixel buffers, rows top to bottom, channels interleaved, no padding;
- optional ``icc_profile``, ``exif``, ``xmp`` (raw bytes), ``dpi``, animation ``loop`` count and a
  ``duration_ms`` per frame;
- ``extra``: other JSON-compatible metadata a decoder wants to pass on.

Decoders return one from ``convert()`` (``Result(object=raster)``); encoders receive it as
``job.input``. Between modules it travels as JSON metadata + named buffers
(``__xfc_dump__`` / ``__xfc_load__``), see xfc-core's DESIGN.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["FORMAT", "MODES", "VERSION", "Frame", "Raster"]

FORMAT = "xfc/raster"
VERSION = 1

MODES: dict[str, int] = {"L": 1, "LA": 2, "RGB": 3, "RGBA": 4, "CMYK": 4}
"""Channel layouts and their channel counts (names as in Pillow)."""

BIT_DEPTHS = (8, 16)


@dataclass
class Frame:
    data: bytes | bytearray | memoryview
    duration_ms: int | None = None  # display time, for animations


@dataclass
class Raster:
    width: int
    height: int
    mode: str
    frames: list[Frame]
    bit_depth: int = 8
    icc_profile: bytes | None = None
    exif: bytes | None = None
    xmp: bytes | None = None
    dpi: tuple[float, float] | None = None
    loop: int | None = None  # animation loop count (0 = forever)
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    # ---- shape --------------------------------------------------------------------------

    @property
    def channels(self) -> int:
        return MODES[self.mode]

    @property
    def has_alpha(self) -> bool:
        return self.mode in ("LA", "RGBA")

    @property
    def frame_size(self) -> int:
        """Bytes per frame."""
        return self.width * self.height * self.channels * (self.bit_depth // 8)

    @property
    def is_animated(self) -> bool:
        return len(self.frames) > 1

    def validate(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode!r} (use {', '.join(MODES)})")
        if self.bit_depth not in BIT_DEPTHS:
            raise ValueError(f"bit_depth must be 8 or 16, not {self.bit_depth}")
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"invalid size {self.width}x{self.height}")
        if not self.frames:
            raise ValueError("a raster needs at least one frame")
        for i, f in enumerate(self.frames):
            n = memoryview(f.data).nbytes
            if n != self.frame_size:
                raise ValueError(f"frame {i} has {n} bytes, expected {self.frame_size}")

    @classmethod
    def single(cls, width: int, height: int, mode: str, data: bytes, **kw: Any) -> Raster:
        """A one-frame raster."""
        return cls(width, height, mode, [Frame(data)], **kw)

    # ---- transport ----------------------------------------------------------------------

    def __xfc_dump__(self) -> tuple[dict[str, Any], dict[str, bytes | memoryview]]:
        meta: dict[str, Any] = {
            "version": VERSION,
            "width": self.width,
            "height": self.height,
            "mode": self.mode,
            "bit_depth": self.bit_depth,
            "frames": [{"duration_ms": f.duration_ms} for f in self.frames],
            "dpi": list(self.dpi) if self.dpi else None,
            "loop": self.loop,
            "extra": self.extra,
        }
        buffers: dict[str, bytes | memoryview] = {
            f"frame-{i}": memoryview(f.data) for i, f in enumerate(self.frames)
        }
        for name in ("icc_profile", "exif", "xmp"):
            value = getattr(self, name)
            if value is not None:
                buffers[name] = value
        return meta, buffers

    @classmethod
    def __xfc_load__(cls, meta: dict[str, Any], buffers: dict[str, memoryview]) -> Raster:
        if meta.get("version") != VERSION:
            raise ValueError(f"xfc/raster version {meta.get('version')} is not supported")

        def opt(name: str) -> bytes | None:
            return bytes(buffers[name]) if name in buffers else None

        dpi = meta.get("dpi")
        return cls(
            width=meta["width"],
            height=meta["height"],
            mode=meta["mode"],
            bit_depth=meta["bit_depth"],
            frames=[
                Frame(buffers[f"frame-{i}"], f.get("duration_ms"))
                for i, f in enumerate(meta["frames"])
            ],
            icc_profile=opt("icc_profile"),
            exif=opt("exif"),
            xmp=opt("xmp"),
            dpi=(float(dpi[0]), float(dpi[1])) if dpi else None,
            loop=meta.get("loop"),
            extra=dict(meta.get("extra") or {}),
        )

    # ---- optional helpers ---------------------------------------------------------------

    def to_numpy(self, frame: int = 0) -> Any:
        """The frame as a numpy array (height, width, channels). Needs numpy."""
        import numpy as np  # optional dependency of the caller

        dtype = np.uint8 if self.bit_depth == 8 else np.dtype("<u2")
        arr = np.frombuffer(self.frames[frame].data, dtype=dtype)
        return arr.reshape(self.height, self.width, self.channels)
