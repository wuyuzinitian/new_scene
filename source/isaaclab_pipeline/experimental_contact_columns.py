"""Build an unpromoted active-column variant from an explicit serial source."""
import ast
from pathlib import Path

from isaaclab_pipeline import contact_escape


def active_column_checker(path=None, *, contiguous_take=False):
    path=Path(contact_escape.__file__) if path is None else Path(path)
    tree=ast.parse(path.read_text())
    function=next(node for node in tree.body if isinstance(node,ast.FunctionDef)
                  and node.name=='validate_contact_escape')
    anchor=next(i for i,node in enumerate(function.body) if isinstance(node,ast.Assign)
                and any(isinstance(t,ast.Name) and t.id=='spheres' for t in node.targets))
    assert any(isinstance(node,ast.If) and 'invalid_sphere_sequence' in ast.unparse(node)
               for node in function.body[:anchor]), 'Keep original finite validation before pruning'
    additions=ast.parse('''
active_columns=np.flatnonzero(np.any(np.asarray(spheres)[...,3]>0.,axis=0))
spheres=np.asarray(spheres)[:,active_columns]
link_indices=np.asarray(link_indices)[active_columns]
''').body
    if contiguous_take:
        additions[1]=ast.parse('''
if len(active_columns)!=np.asarray(spheres).shape[1]:
    spheres=np.take(np.asarray(spheres),active_columns,axis=1)
''').body[0]
    function.body[anchor:anchor]=additions
    scope=dict(vars(contact_escape))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),str(path),'exec'),scope)
    return scope['validate_contact_escape']
