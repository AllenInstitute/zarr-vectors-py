"""The packed links cell and the compressed presence list."""

import numpy as np
import pytest

from zarr_vectors.core.link_cells import (
    link_cell_spans,
    merge_link_cell,
    pack_link_cell,
    split_segment,
    unpack_link_cell,
)
from zarr_vectors.core.presence import LIST_MAX, encode_presence, presence_coords
from zarr_vectors.exceptions import ArrayError, MetadataError


def test_the_documented_bytes():
    cell = pack_link_cell({"0.0.+1": b"bbb", "0.0.0": b"aa"})
    assert cell == (
        b"aabbb"
        b"\x00\x00\x00" b"\x00\x00\x01"            # offsets, int8
        b"\x02\x00\x00\x00" b"\x03\x00\x00\x00"    # lengths, uint32
        b"\x02\x00\x00\x00" b"\x01\x03\x41\x01"    # n, L-1, D, widths, version
    )


@pytest.mark.parametrize("segments", [
    {"self": b"x"},
    {"0.0.0_0.0.0": b"i", "0.0.0_0.0.+1": b"abc", "-1.0.0_+1.0.0": b"z" * 300},
    {"0.0.0": b"a", "+200.0.0": b"b"},
    {"+40000.-1.0": b"b"},
    {"0.0.0": b"a", "+1.0.0": b"same depth", "+1.0.0^1": b"coarser", "0.0.+1^3": b"q"},
])
def test_round_trip(segments):
    assert unpack_link_cell(pack_link_cell(segments)) == segments


def test_intra_rows_start_at_byte_zero_and_empty_segments_are_dropped():
    cell = pack_link_cell({"+1.0.0": b"n", "0.0.0": b"intra", "-1.0.0": b""})
    spans = link_cell_spans(cell)
    assert spans["0.0.0"] == (0, 5)
    assert set(spans) == {"0.0.0", "+1.0.0"}
    assert pack_link_cell({"0.0.0": b""}) == b""
    assert unpack_link_cell(b"") == {}


def test_merge_replaces_and_removes():
    cell = pack_link_cell({"0.0.0": b"a", "0.0.+1": b"b"})
    assert unpack_link_cell(merge_link_cell(cell, {"0.0.0": b"", "0.+1.0": b"c"})) == {
        "0.0.+1": b"b", "0.+1.0": b"c",
    }


def test_damaged_cells_raise():
    cell = pack_link_cell({"0.0.0": b"abcd", "0.0.+1": b"b"})
    for bad in (cell[1:], cell[:-1], cell[-6:], cell[:-1] + b"\x07",
                cell[:-8] + b"\xff\xff\xff\xff" + cell[-4:]):
        with pytest.raises(ArrayError):
            link_cell_spans(bad)
    with pytest.raises(ArrayError, match="arity"):
        pack_link_cell({"0.0.0": b"a", "0.0.0_0.0.0": b"b"})


def test_segment_paths():
    assert split_segment("links/0/0.0.+1") == ("links/0", "0.0.+1")
    assert split_segment("3/link_attributes/a/b/-1/0.0.0") == (
        "3/link_attributes/a/b/-1", "0.0.0")
    assert split_segment("links/0") is None
    assert split_segment("vertex_attributes/links/x") is None


@pytest.mark.parametrize("coords", [
    np.argwhere(np.ones((7, 7, 7))) - 3,
    np.random.default_rng(0).integers(-10**5, 10**5, (500, 3)),
    np.argwhere(np.ones((2, 9, 5, 5))),
], ids=["filled", "scattered", "four axes"])
def test_long_presence_lists_round_trip(coords):
    keys = [".".join(map(str, c)) for c in coords.tolist()]
    stored = encode_presence(keys)
    assert stored["encoding"] == "ravel_delta_zlib"
    assert {".".join(map(str, c)) for c in presence_coords(stored).tolist()} == set(keys)


def test_presence_stays_a_list_while_short():
    keys = [f"{i}.0.0" for i in range(LIST_MAX)]
    assert encode_presence(keys) == sorted(keys)
    assert isinstance(encode_presence([*keys, "0.1.0"]), dict)
    # A bounding box whose cells cannot be numbered in 64 bits.
    far = [f"{i * 10**7}.{i * 10**7}.{i * 10**7}" for i in range(LIST_MAX + 1)]
    assert encode_presence(far) == sorted(far)


def test_damaged_presence_raises():
    stored = encode_presence(f"{i}.{j}.0" for i in range(20) for j in range(20))
    for change in ({"count": 7}, {"data": "AAAA"}, {"encoding": "other"}, {"dtype": "float32"}):
        with pytest.raises(MetadataError):
            presence_coords({**stored, **change})
