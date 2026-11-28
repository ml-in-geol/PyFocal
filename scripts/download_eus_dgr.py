#!/usr/bin/env python3
"""Download the optional, checksum-pinned EarthScope EUS-DGR-2022 release."""
import argparse
import hashlib
from pathlib import Path
import urllib.request

from pyfocal.paths import default_cache_root
from pyfocal.services.tomography_models import EUS_DGR_FILENAME, EUS_DGR_URL, EusDgrDataset

SHA256 = 'b4b3789e6b0e911a717064253fe8e919b7a8310433cd024b517e6fb44bc0bae7'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=default_cache_root()/'eus_dgr_2022')
    args = parser.parse_args()
    directory = args.directory.expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/EUS_DGR_FILENAME
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(EUS_DGR_URL, timeout=120) as response:
            data = response.read(2_000_001)
    if len(data) > 2_000_000 or hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit('Checksum mismatch. Existing files were not overwritten; inspect the official model revision.')
    if not path.exists():
        temporary = path.with_suffix('.download')
        try:
            temporary.write_bytes(data)
            EusDgrDataset(temporary)._load()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    EusDgrDataset(path)._load()
    print(path)
    print('Verified SHA256:', SHA256)


if __name__ == '__main__':
    main()
