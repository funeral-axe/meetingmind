import argparse
from pathlib import Path
from .config import ROOT, Settings
from .dataset import load_meeting, embedding_text
from .models import OllamaClient
from .db import init_db, save_meeting


def ingest_paths(settings, paths):
    meetings = [load_meeting(p) for p in paths]
    if len({m['id'] for m in meetings}) != len(meetings):
        raise ValueError('Duplicate meeting ids in input files')
    init_db(settings)
    client = OllamaClient(settings)
    total = 0
    for meeting in meetings:
        texts = [embedding_text(meeting, c) for c in meeting['chunks']]
        vectors = []
        for start in range(0, len(texts), 8):
            vectors.extend(client.embed(texts[start:start + 8]))
        save_meeting(settings, meeting, vectors)
        total += len(vectors)
        print(f"Indexed {meeting['id']}: {len(vectors)} chunks")
    return total


def main():
    parser = argparse.ArgumentParser(description='Index annotated meeting JSON files')
    parser.add_argument('path', nargs='?', type=Path, default=ROOT / 'data')
    args = parser.parse_args()
    paths = sorted(args.path.glob('*.json')) if args.path.is_dir() else [args.path]
    if not paths:
        parser.error('No JSON files found')
    count = ingest_paths(Settings.load(), paths)
    print(f'Complete: {count} chunks from {len(paths)} meetings')

if __name__ == '__main__':
    main()
