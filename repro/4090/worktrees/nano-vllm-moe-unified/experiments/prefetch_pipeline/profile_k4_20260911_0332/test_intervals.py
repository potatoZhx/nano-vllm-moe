"""Timing arithmetic must union overlaps, preserve holes and clip boundaries."""
from analyze import merge, clip, duration, complement, overlap_duration


def test_overlapping_device_streams_are_not_double_counted():
    intervals=[(3,7),(1,4),(2,3),(7,8),(10,12)]
    assert merge(intervals)==[[1,8],[10,12]]
    assert duration(intervals)==9
    assert clip(intervals,2,11)==[[2,8],[10,11]]


def test_empty_and_boundary_gaps():
    assert complement([],0,10)==[[0,10]]
    assert complement([(-1,2),(5,8),(8,15)],0,10)==[[2,5]]
    assert complement([(0,10)],0,10)==[]


def test_busy_plus_idle_and_cross_resource_overlap():
    busy=[(1,4),(3,5),(8,12)]
    gaps=complement(busy,0,10)
    assert duration(clip(busy,0,10))+duration(gaps)==10
    assert overlap_duration(busy,[(0,2),(4,9)])==3
