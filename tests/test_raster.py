from __future__ import annotations

import pytest
from xfc_core.testing import format_conformance_tests

from xfc_format_raster import MODES, Frame, Raster


def samples() -> list[Raster]:
    return [
        Raster.single(2, 1, "RGB", bytes([255, 0, 0, 0, 255, 0])),
        Raster.single(1, 1, "LA", bytes([10, 20]), dpi=(72.0, 72.0), extra={"comment": "zażółć"}),
        Raster(
            1,
            2,
            "RGBA",
            [Frame(bytes(8), 100), Frame(bytes(range(8)), 50)],
            loop=0,
            icc_profile=b"icc",
            exif=b"Exif\0\0",
            xmp=b"<x/>",
        ),
        Raster.single(1, 1, "L", (65535).to_bytes(2, "little"), bit_depth=16),
    ]


globals().update(format_conformance_tests(samples))


def test_shape() -> None:
    r = samples()[2]
    assert r.channels == 4 and r.has_alpha and r.is_animated and r.frame_size == 8
    assert set(MODES) == {"L", "LA", "RGB", "RGBA", "CMYK"}


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"mode": "XYZ"}, "mode"),
        ({"bit_depth": 12}, "bit_depth"),
        ({"width": 0}, "size"),
        ({"frames": []}, "frame"),
        ({"frames": [Frame(b"\0")]}, "bytes"),
    ],
)
def test_invalid(kwargs: dict, match: str) -> None:
    args = {"width": 1, "height": 1, "mode": "RGB", "frames": [Frame(bytes(3))], **kwargs}
    with pytest.raises(ValueError, match=match):
        Raster(**args)


def test_dump_load_in_memory() -> None:
    r = samples()[1]
    meta, buffers = r.__xfc_dump__()
    back = Raster.__xfc_load__(meta, {k: memoryview(bytes(v)) for k, v in buffers.items()})
    assert (back.width, back.mode, back.dpi, back.extra) == (
        1,
        "LA",
        (72.0, 72.0),
        {"comment": "zażółć"},
    )
    assert bytes(back.frames[0].data) == bytes([10, 20])
    with pytest.raises(ValueError, match="version"):
        Raster.__xfc_load__({**meta, "version": 2}, {})


def test_to_numpy() -> None:
    np = pytest.importorskip("numpy")
    arr = samples()[0].to_numpy()
    assert arr.shape == (1, 2, 3) and arr.dtype == np.uint8 and arr[0, 1, 1] == 255
