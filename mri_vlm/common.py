"""Small helpers shared by every stage: repository paths, hashing, CSV reading and exact comparison."""
import csv
import hashlib
import json
import math
import re
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PREPARED = REPO / 'data/prepared-v3-conservative-patients'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':')) + '\n').encode()


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def assert_matches(actual, expected, path='metrics'):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f'{path}: keys differ')
        for key in expected:
            assert_matches(actual[key], expected[key], f'{path}/{key}')
    elif isinstance(expected, float):
        if not isinstance(actual, (int, float)) or not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f'{path}: {actual} != {expected}')
    elif actual != expected:
        raise ValueError(f'{path}: values differ')


def passed_tests(log_path):
    """Unit-test count from a run's tests.txt, or None for runs launched without a test step.

    Archived runs all include tests.txt. The CPU tests are kept out of the published
    repository, so launchers no longer run them; a log that is present must still show a pass.
    """
    if not log_path.exists():
        return None
    log = log_path.read_text()
    count = re.search(r'Ran (\d+) tests', log)
    if not count or not log.rstrip().endswith('OK'):
        raise ValueError(f'Unit tests did not pass: {log_path}')
    return int(count.group(1))


def verify_run_artifact(remote, root, name):
    """Compare the published files with the hashes saved by the GPU job."""
    artifacts = [a for a in remote.logged_artifacts()
                 if a.type == 'runtime-evidence' and a.name.split(':')[0] == name]
    if len(artifacts) != 1:
        raise ValueError(f'Expected one {name} artifact, found {len(artifacts)}')
    artifact = artifacts[0]
    manifest = (root / 'artifact-files.json').read_bytes()
    hashes = json.loads(manifest)
    hashes['artifact-files.json'] = sha(manifest)
    with tempfile.TemporaryDirectory() as tmp:
        restored = Path(artifact.download(root=tmp))
        actual = {str(p.relative_to(restored)): sha(p.read_bytes())
                  for p in restored.rglob('*') if p.is_file()}
        if actual != hashes:
            raise ValueError(f'File checksums differ for {artifact.name}')
    return artifact, len(hashes)
