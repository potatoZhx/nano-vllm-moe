"""Archive completed benchmark batches byte-for-byte with a SHA-256 manifest."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-incomplete', action='store_true',
                        help='Preserve a stopped/failed batch, recording every run status in the manifest')
    args = parser.parse_args()
    batch = args.batch.resolve()
    statuses = []
    for command in json.loads((batch / 'commands.json').read_text()):
        run = batch / Path(command['output']).name
        status_path = run / 'exit.json'
        status = json.loads(status_path.read_text()) if status_path.exists() else None
        statuses.append(dict(run=run.name, status=status))
        if not args.allow_incomplete and (status is None or not status['valid_performance_run']):
            raise ValueError(f'Batch contains an invalid run: {run}')
    if args.output.exists() or args.output.with_suffix('.manifest.json').exists():
        raise FileExistsError(args.output)
    paths = sorted(p for p in batch.rglob('*') if p.is_file())
    entries = [dict(path=str(p.relative_to(batch)), bytes=p.stat().st_size,
                    sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as file:
        with gzip.GzipFile(filename='', mode='wb', fileobj=file, compresslevel=3, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode='w') as archive:
                for path in paths:
                    archive.add(path, arcname=str(Path(batch.name) / path.relative_to(batch)), recursive=False)
    # Verify archive payloads against the original bytes before publishing the manifest.
    with tarfile.open(args.output, 'r:gz') as archive:
        assert len(archive.getmembers()) == len(entries)
        for entry in entries:
            payload = archive.extractfile(str(Path(batch.name) / entry['path'])).read()
            assert len(payload) == entry['bytes']
            assert hashlib.sha256(payload).hexdigest() == entry['sha256']
    manifest = dict(batch=batch.name, files=entries, archive=args.output.name,
                    allow_incomplete=args.allow_incomplete, run_statuses=statuses,
                    archive_bytes=args.output.stat().st_size,
                    archive_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest())
    args.output.with_suffix('.manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Verified {len(entries)} files; archive {args.output.stat().st_size} bytes')


if __name__ == '__main__':
    main()
