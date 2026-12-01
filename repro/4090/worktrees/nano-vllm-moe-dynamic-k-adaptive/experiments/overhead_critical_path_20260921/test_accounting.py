"""Regression cases for double counting and cross-stream attribution."""
import unittest
from accounting import exclusive,overlap


def row(i,name,parent,hs,he,gs,ge,stream=0):
    return dict(id=i,name=name,parent=parent,outer_start_ns=hs*1000000,start_ns=hs*1000000,
        end_ns=he*1000000,outer_end_ns=he*1000000,host_ms=he-hs,instrumented_host_ms=he-hs,
        gpu_start_ms=gs,gpu_end_ms=ge,gpu_span_ms=ge-gs,stream=stream)


class AccountingTest(unittest.TestCase):
    def test_nested_wait_owned_once(self):
        rows=[row(0,'publication',None,0,10,0,6),row(1,'weight_wait',0,2,3,1,4)]
        a=exclusive(rows)
        self.assertEqual([x['host_exclusive_ms'] for x in a],[9,1])
        self.assertEqual([x['exposed_raw_ms'] for x in a],[3,3])

    def test_async_transfer_keeps_enqueue_but_not_dma_in_caller(self):
        rows=[row(0,'draft_submit',None,0,10,0,2),row(1,'transfer_stream_span',0,2,3,20,25,1)]
        a=exclusive(rows)
        self.assertEqual(len(a),1)
        self.assertEqual(a[0]['host_exclusive_ms'],10)
        self.assertEqual(a[0]['exposed_raw_ms'],2)

    def test_invalid_nesting_rejected(self):
        with self.assertRaises(AssertionError):
            exclusive([row(0,'publication',None,0,2,0,2),row(1,'weight_wait',0,1,3,1,2)])

    def test_overlap_uses_union(self):
        self.assertEqual(overlap([(0,5),(3,8)],[(1,3),(2,6)]),5)


if __name__=='__main__':unittest.main()
