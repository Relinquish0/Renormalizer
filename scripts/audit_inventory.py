"""Emit a static inventory of every Python module without importing the package."""
import ast
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
rows = []
for path in sorted((root / 'renormalizer').rglob('*.py')):
    source = path.read_text(encoding='utf-8-sig')
    tree = ast.parse(source)
    rows.append({'path': path.relative_to(root).as_posix(), 'lines': len(source.splitlines()),
                 'test': 'tests' in path.parts,
                 'definitions': [{'name': n.name, 'line': n.lineno, 'kind': type(n).__name__}
                                 for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))],
                 'imports': sorted(set(n.module or '' for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)) |
                                   set(a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names))})
print(json.dumps(rows, indent=2))
