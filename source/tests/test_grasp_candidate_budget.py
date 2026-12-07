from threading import Barrier, Lock, get_ident
import unittest
import numpy as np

from isaaclab_pipeline.grasp_candidate_budget import (raw_top_candidate_indices,
    parallel_candidate_checks, highest_package_top_indices)


class CandidateBudgetTest(unittest.TestCase):
    def test_highest_package_selected_before_score_truncation(self):
        contexts={'low':dict(visible=dict(height_q95_m=.1)),
                  'high':dict(visible=dict(height_q95_m=.2))}
        scores=np.r_[np.ones(20),np.linspace(.7,.1,65)]
        masks=np.r_[np.zeros(20,dtype=int),np.ones(65,dtype=int)]
        name,ids=highest_package_top_indices(scores,masks,contexts,{0:'low',1:'high'})
        self.assertEqual(name,'high')
        self.assertEqual(ids.tolist(),list(range(20,70)))

    def test_no_switch_to_lower_package_when_highest_scores_are_invalid(self):
        contexts={'low':dict(visible=dict(height_q95_m=.1)),
                  'high':dict(visible=dict(height_q95_m=.2))}
        name,ids=highest_package_top_indices([.9,np.nan],[0,1],contexts,{0:'low',1:'high'})
        self.assertEqual(name,'high');self.assertEqual(ids.tolist(),[])

    def test_observed_height_ties_are_deterministic(self):
        contexts={name:dict(visible=dict(height_q95_m=.2)) for name in ('z','a')}
        name,ids=highest_package_top_indices([.8,.7],[0,1],contexts,{0:'z',1:'a'})
        self.assertEqual(name,'a');self.assertEqual(ids.tolist(),[1])

    def test_raw_top_fifty_stable_order_and_no_refill(self):
        scores=np.array([.9]*60+[.1,np.nan,np.inf])
        indices=raw_top_candidate_indices(scores)
        self.assertEqual(indices.tolist(),list(range(50)))
        checked=parallel_candidate_checks(indices,lambda index: None if index<49 else index)
        self.assertEqual([value for value in checked if value is not None],[49])

    def test_ten_checks_are_concurrent_and_preserve_order(self):
        barrier=Barrier(10,timeout=10)
        lock=Lock();threads=set()
        def check(index):
            with lock:threads.add(get_ident())
            barrier.wait()
            return index
        self.assertEqual(parallel_candidate_checks(range(10),check),list(range(10)))
        self.assertEqual(len(threads),10)

    def test_empty_and_small_inputs(self):
        self.assertEqual(parallel_candidate_checks([],lambda _:self.fail()),[])
        self.assertEqual(raw_top_candidate_indices([.2,.8]).tolist(),[1,0])

    def test_worker_errors_are_not_silenced(self):
        def check(_):raise RuntimeError('bad geometry')
        with self.assertRaisesRegex(RuntimeError,'bad geometry'):
            parallel_candidate_checks([0],check)
