#!/usr/bin/env python3
"""Optional curated search mutation probe. Not an AST mutation engine or release gate."""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MODULE = 'search'
MUTANTS = {
    'reject_exact_bound': ('n > c.limit - c.count', 'n >= c.limit - c.count'),
    'allow_negative': ('n < 0 || n > c.limit - c.count', 'n > c.limit - c.count'),
    'ignore_increment': ('c.count += n', 'c.count += 0'),
}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', action='store_true', help='execute baseline and mutants with installed V')
    a = p.parse_args()
    if not a.run:
        print(json.dumps(MUTANTS, indent=2)); return
    if not shutil.which('v'):
        raise SystemExit('V is required')
    source = ROOT / MODULE / 'counter.v'
    code = source.read_text()
    for old, _ in MUTANTS.values():
        if code.count(old) != 1:
            raise SystemExit('Starter changed: review the curated mutations')
    env = dict(os.environ, V_C_ERROR_BUG_REPORT_DISABLED='1')
    baseline = subprocess.run(['v','test',MODULE],cwd=ROOT,env=env)
    if baseline.returncode:
        raise SystemExit('Baseline failed; no mutation result')
    result_dir=Path(tempfile.mkdtemp(prefix='mutation.',dir=ROOT / '.drift-work')) if (ROOT/'.drift-work').is_dir() else None
    if result_dir is None:
        (ROOT/'.drift-work').mkdir(exist_ok=True)
        result_dir=Path(tempfile.mkdtemp(prefix='mutation.',dir=ROOT/'.drift-work'))
    results=[]
    with tempfile.TemporaryDirectory() as tmp:
        target=Path(tmp)
        shutil.copytree(ROOT/MODULE,target/MODULE)
        shutil.copyfile(ROOT/'v.mod',target/'v.mod')
        for name,(old,new) in MUTANTS.items():
            (target/MODULE/'counter.v').write_text(code.replace(old,new,1))
            try:
                proc=subprocess.run(['v','test',MODULE],cwd=target,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
                (result_dir/(name+'.log')).write_bytes(proc.stdout)
                # Nonzero may be a compiler error, test failure or infrastructure error.
                status='survived' if proc.returncode==0 else 'nonzero_unclassified'
                results.append({'mutant':name,'status':status,'exit_code':proc.returncode})
            except subprocess.TimeoutExpired:
                results.append({'mutant':name,'status':'timeout_unclassified'})
    (result_dir/'results.json').write_text(json.dumps(results,indent=2))
    print(result_dir)
    print('Review nonzero outcomes manually; do not infer a mutation score.')
    if any(x['status']=='survived' for x in results):
        raise SystemExit(1)
    raise SystemExit('Manual classification required; no release verdict')

if __name__=='__main__': main()
