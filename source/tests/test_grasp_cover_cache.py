import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from isaaclab_pipeline.grasp_collision_cover import cached_oriented_box_cover,oriented_box_cover
from isaaclab_pipeline.grasp_progress import TaskProgress


class CoverCacheTests(unittest.TestCase):
    def points(self):
        return np.asarray([[x,y,z] for x in (-.1,.1) for y in (-.03,.03) for z in (-.04,.04)])

    def test_hit_is_identical_and_does_not_fit_again(self):
        with tempfile.TemporaryDirectory() as directory:
            expected=oriented_box_cover(self.points())
            actual=cached_oriented_box_cover(self.points(),directory)
            self.assertEqual(actual,expected)
            with patch('isaaclab_pipeline.grasp_collision_cover.oriented_box_cover',side_effect=AssertionError('refit')):
                self.assertEqual(cached_oriented_box_cover(self.points(),directory),actual)

    def test_changed_source_or_padding_refits(self):
        with tempfile.TemporaryDirectory() as directory:
            cached_oriented_box_cover(self.points(),directory)
            with patch('isaaclab_pipeline.grasp_collision_cover.oriented_box_cover',wraps=oriented_box_cover) as fit:
                cached_oriented_box_cover(self.points()*1.1,directory)
                cached_oriented_box_cover(self.points(),directory,padding_m=.002)
                self.assertEqual(fit.call_count,2)

    def test_corrupted_cover_is_not_used(self):
        with tempfile.TemporaryDirectory() as directory:
            expected=cached_oriented_box_cover(self.points(),directory)
            path=next(Path(directory).glob('*.json'))
            entry=json.loads(path.read_text());entry['cover']['dimensions']=[.001]*3
            path.write_text(json.dumps(entry))
            self.assertEqual(cached_oriented_box_cover(self.points(),directory),expected)

    def test_phase_record_and_render_without_physics_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            renders=[]
            progress=TaskProgress(directory,render=lambda:renders.append(True))
            progress.emit('loading');progress.emit('loading');progress.emit('planning',candidate=3)
            report=json.loads((Path(directory)/'task_progress.json').read_text())
            self.assertEqual(report['stage'],'planning');self.assertEqual(report['candidate'],3)
            self.assertEqual(len(renders),2)
            self.assertEqual(len((Path(directory)/'task_progress.jsonl').read_text().splitlines()),2)


if __name__=='__main__':
    unittest.main()
