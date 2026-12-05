"""Defer a metadata-only annotation that is evaluated eagerly on Python 3.8."""
import ast,sys
from pathlib import Path
root=Path(sys.argv[1])/'src/pyttn'
for p in root.rglob('*.py'):
    s=p.read_text()
    if 'from __future__ import annotations' in s:continue
    tree=ast.parse(s);line=0
    if tree.body and isinstance(tree.body[0],ast.Expr) and isinstance(getattr(tree.body[0].value,'s',None),str):
        line=tree.body[0].end_lineno
    lines=s.splitlines(keepends=True);lines.insert(line,'\nfrom __future__ import annotations\n')
    p.write_text(''.join(lines))
p=root/'__init__.py';s=p.read_text()
marker='from pyttn.ttnpp import set_logging_level, set_logger, get_logger, init_logger  # noqa: E402'
if marker in s:
    s=s.replace(marker,'''# Optional C++ logging can be disabled independently of the numerical backend.
try:
    from pyttn.ttnpp import set_logging_level, set_logger, get_logger, init_logger
except ImportError:
    import logging as _logging
    def set_logging_level(*args, **kwargs): pass
    def set_logger(*args, **kwargs): pass
    def get_logger(*args, **kwargs): return _logging.getLogger("pyttn")
    def init_logger(*args, **kwargs): return get_logger()
''')
    p.write_text(s)
