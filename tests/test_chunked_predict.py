import numpy as np

from wood_seg.data.split_volumes import get_split_ranges
from wood_seg.inference.chunked_predict import get_core_ranges


def test_core_ranges_cover_without_gap_or_overlap():
    total, n_splits = 100, 4
    core_ranges = get_core_ranges(total, n_splits)
    assert core_ranges[0][0] == 0
    assert core_ranges[-1][1] == total
    for (_, end_prev), (start_next, _) in zip(core_ranges, core_ranges[1:]):
        assert end_prev == start_next


def test_split_and_core_ranges_reconstruct_original_even():
    _assert_roundtrip(total=120, n_splits=3, overlap=10)


def test_split_and_core_ranges_reconstruct_original_uneven():
    # total not evenly divisible by n_splits, and overlap larger than some remainders
    _assert_roundtrip(total=137, n_splits=4, overlap=15)


def test_split_and_core_ranges_reconstruct_original_two_way():
    _assert_roundtrip(total=601, n_splits=2, overlap=20)


def _assert_roundtrip(total: int, n_splits: int, overlap: int) -> None:
    split_ranges = get_split_ranges(total, n_splits, overlap)
    core_ranges = get_core_ranges(total, n_splits)
    assert len(split_ranges) == n_splits
    assert len(core_ranges) == n_splits

    ref = np.arange(total)
    # each "part" is what predict would see: the OVERLAPPING slice of the reference
    parts = [ref[s:e] for s, e in split_ranges]

    stitched = []
    for (start, _), (core_start, core_end), part in zip(split_ranges, core_ranges, parts):
        local_start, local_end = core_start - start, core_end - start
        assert 0 <= local_start <= local_end <= len(part)
        stitched.append(part[local_start:local_end])
    stitched = np.concatenate(stitched)

    assert stitched.shape == ref.shape
    np.testing.assert_array_equal(stitched, ref)
