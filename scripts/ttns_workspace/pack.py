"""Archive only the sealed, compact benchmark evidence; final states stay remote."""
import hashlib,json,sys,tarfile
from pathlib import Path
root=Path(sys.argv[1]).resolve()
manifest=json.loads((root/'manifest.json').read_text())
with tarfile.open(root/'summary.tgz','w:gz') as archive:
    for name,digest in manifest.items():
        source=root/name
        source.resolve().relative_to(root)  # Reject any archive path outside this result root.
        assert hashlib.sha256(source.read_bytes()).hexdigest()==digest,name
        archive.add(source,arcname=name,recursive=False)
    archive.add(root/'manifest.json',arcname='manifest.json',recursive=False)
print('Verified and archived %d files'%len(manifest))
