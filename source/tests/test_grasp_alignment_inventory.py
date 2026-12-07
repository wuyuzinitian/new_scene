import ast
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.audit_grasp_piper_alignment import (
    audit_all_shared_functions,normalize_reviewed_retiming,qualified_functions)


class CompleteInventoryTests(unittest.TestCase):
    def test_analytic_mount_adapter_adds_only_inverse_and_forward_rigid_transforms(self):
        root=Path(__file__).resolve().parents[1]
        original=ast.parse(Path('/data1/Diffusion_Suction_piper/isaaclab_pipeline/piper_analytic_ik.py').read_text())
        actual=ast.parse((root/'isaaclab_pipeline/piper_analytic_ik.py').read_text())
        expected=ast.parse('''
positions=(positions-_BASE_DELTA[:3,3])@_BASE_DELTA[:3,:3]
rotations=_BASE_DELTA[:3,:3].T@rotations
''').body
        owner=self
        class RemoveReviewedMount(ast.NodeTransformer):
            def visit_If(self,node):
                if isinstance(node.test,ast.Name) and node.test.id=='_BASE_ROTATED':
                    owner.assertFalse(node.orelse)
                    owner.assertEqual([ast.dump(x) for x in node.body],[ast.dump(x) for x in expected])
                    return None
                return self.generic_visit(node)
            def visit_Return(self,node):
                if isinstance(node.value,ast.IfExp) and isinstance(node.value.test,ast.Name) and node.value.test.id=='_BASE_ROTATED':
                    owner.assertEqual(ast.dump(node.value),ast.dump(ast.parse(
                        '_BASE_DELTA@transform if _BASE_ROTATED else transform',mode='eval').body))
                    node.value=node.value.orelse
                return node
        for name in ('forward_suction','inverse_suction_batch'):
            source=next(n for n in original.body if isinstance(n,ast.FunctionDef) and n.name==name)
            migrated=next(n for n in actual.body if isinstance(n,ast.FunctionDef) and n.name==name)
            self.assertEqual(ast.dump(source),ast.dump(RemoveReviewedMount().visit(migrated)))

    def test_every_shared_function_is_identical_or_has_a_reviewed_tool_adapter(self):
        root=Path(__file__).resolve().parents[1]
        report=audit_all_shared_functions(Path('/data1/Diffusion_Suction_piper'),root)
        self.assertGreaterEqual(sum(row['shared_functions'] for row in report.values()),218)
        self.assertFalse({name:row['unreviewed_differences'] for name,row in report.items()
            if row['unreviewed_differences']})

    def test_deleting_an_allowed_adapter_still_fails_the_inventory(self):
        root=Path(__file__).resolve().parents[1]
        original=qualified_functions
        calls=[0]
        def erased(source):
            calls[0]+=1;values=original(source)
            if calls[0]==2:values.pop('Ur10CuroboPlanner.attach_object')
            return values
        with patch('scripts.audit_grasp_piper_alignment.qualified_functions',side_effect=erased):
            report=audit_all_shared_functions(Path('/data1/Diffusion_Suction_piper'),root)
        self.assertIn('Ur10CuroboPlanner.attach_object',report['curobo_planner']['unreviewed_differences'])

    def test_release_dispatch_review_rejects_changed_contact_proof(self):
        from scripts.audit_grasp_piper_alignment import reviewed_release_dispatch_matches
        root=Path(__file__).resolve().parents[1]
        source=(root/'isaaclab_pipeline/curobo_planner.py').read_text()
        upstream=Path('/data1/Diffusion_Suction_piper/isaaclab_pipeline/curobo_planner.py').read_text()
        original=qualified_functions(upstream)['Ur10CuroboPlanner.check_release_departures']
        self.assertTrue(reviewed_release_dispatch_matches(original,source))
        changed=source.replace("if first_valid_only and report['passed']:","if first_valid_only:")
        self.assertNotEqual(changed,source)
        self.assertFalse(reviewed_release_dispatch_matches(original,changed))

    def test_torque_time_scaling_has_only_exact_reviewed_fail_closed_and_knot_changes(self):
        root=Path(__file__).resolve().parents[1]
        def function(path):
            tree=ast.parse(path.read_text())
            return next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='retime')
        source=function(Path('/data1/Diffusion_Suction_piper/isaaclab_pipeline/dynamic_retiming.py'))
        migrated=function(root/'isaaclab_pipeline/dynamic_retiming.py')
        migrated=normalize_reviewed_retiming(migrated)
        self.assertEqual(ast.dump(source,include_attributes=False),ast.dump(migrated,include_attributes=False))


if __name__=='__main__':unittest.main()
