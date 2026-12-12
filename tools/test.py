#!/usr/bin/env python3
"""Discover native test files; DRIFT bridge tests run separately via tools/drift/run-drift.sh."""
import argparse
import os
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {'vendor','drift_tests','dist','build','profiles','governance','verifier','tools','__pycache__'}

def eligible(path):
    return not any(
        p.startswith('.') or p in EXCLUDED
        for p in path.relative_to(ROOT).parts
    )

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--list', action='store_true')
    p.add_argument('--format', action='store_true')
    p.add_argument('--vet', action='store_true')
    args=p.parse_args()
    tests=sorted(p for p in ROOT.rglob('*_test.v') if eligible(p))
    if not tests:
        raise SystemExit('No native tests discovered')
    if args.list:
        print('\n'.join(str(p.relative_to(ROOT)) for p in tests)); return
    v = os.environ.get('V') or 'v'
    env = dict(os.environ, V_C_ERROR_BUG_REPORT_DISABLED='1')
    if args.format or args.vet:
        sources=sorted(p.relative_to(ROOT) for p in ROOT.rglob('*.v') if eligible(p))
        for path in sources:
            if args.format:
                subprocess.run([v,'fmt','-verify',str(path)],cwd=ROOT,env=env,check=True)
            result = subprocess.run([v,'vet',str(path)],cwd=ROOT,env=env,capture_output=True)
            if result.returncode or result.stdout or result.stderr:
                sys.stdout.buffer.write(result.stdout)
                sys.stderr.buffer.write(result.stderr)
                raise SystemExit(f'v vet failed for {path} (status {result.returncode})')
    # Use v test per file to avoid vendor/DRIFT discovery and run every native test.
    for path in tests:
        subprocess.run([v,'test',str(path.relative_to(ROOT))],cwd=ROOT,env=env,check=True)
    examples=sorted({p.parent for p in (ROOT/'examples').rglob('main.v') if eligible(p)})
    if not examples:
        raise SystemExit('No examples discovered')
    for directory in examples:
        subprocess.run([v,'run',str(directory.relative_to(ROOT))],cwd=ROOT,env=env,check=True)
if __name__=='__main__': main()
