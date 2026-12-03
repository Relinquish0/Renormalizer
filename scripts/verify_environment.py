"""Check this checkout's editable installation before running calculations."""

import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
from urllib.parse import urlparse
from urllib.request import url2pathname


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-prefix", type=Path, required=True)
    args = parser.parse_args()
    checkout = Path(__file__).resolve().parents[1]
    expected_module = checkout / "renormalizer" / "__init__.py"

    if Path(sys.prefix).resolve() != args.expected_prefix.resolve():
        parser.error("Wrong Python environment: {}".format(sys.prefix))

    # Check the resolution before importing potentially incorrect source code.
    spec = importlib.util.find_spec("renormalizer")
    if spec is None or spec.origin is None:
        parser.error("renormalizer is not installed")
    if Path(spec.origin).resolve() != expected_module:
        parser.error("Import resolves to another checkout: {}".format(spec.origin))

    dist = importlib.metadata.distribution("renormalizer")
    direct_url = json.loads(dist.read_text("direct_url.json") or "{}")
    url = urlparse(direct_url.get("url", ""))
    if not direct_url.get("dir_info", {}).get("editable") or url.scheme != "file":
        parser.error("renormalizer must be installed in editable mode")
    installed_source = Path(url2pathname(url.path)).resolve()
    if installed_source != checkout:
        parser.error("Editable metadata points to {}".format(installed_source))

    import renormalizer

    if Path(renormalizer.__file__).resolve() != expected_module:
        parser.error("Imported module is outside this checkout")
    print(json.dumps({
        "python": sys.executable,
        "prefix": sys.prefix,
        "module": renormalizer.__file__,
        "editable_source": str(installed_source),
        "versions": {name: importlib.metadata.version(name)
                     for name in ("renormalizer", "numpy", "scipy", "setuptools", "pip")},
    }, indent=2))


if __name__ == "__main__":
    main()
