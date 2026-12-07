import ast
import textwrap
from pathlib import Path


def adapter():
    path = Path(__file__).resolve().parents[1]/'litearm_migration/planner.py'
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef))
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == '_native_constraint_state')
    class Source:
        def _native_constraint_state(self, *args):
            self.arguments = args
            return 'borrowed_native_state'
    namespace = {'Source': Source}
    exec('class Adapter(Source):\n'+textwrap.indent(ast.unparse(method), '    '), namespace)
    return namespace['Adapter']()


def test_refiner_uses_full_source_fallback_without_borrowing_buffers():
    planner = adapter()
    planner.grasp_pad_refiner = object()
    assert planner._native_constraint_state(['q'], [[0.]]) is None
    assert not hasattr(planner, 'arguments')


def test_without_refiner_keeps_shared_native_optimization():
    planner = adapter()
    args = (['q'], [[0.]])
    assert planner._native_constraint_state(*args) == 'borrowed_native_state'
    assert planner.arguments == args
