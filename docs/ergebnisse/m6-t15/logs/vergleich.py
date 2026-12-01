"""Bitgleichheit ohne M6-T15-Optionen: synth mit der Binärdatei vor M6-T15 (t14b, main b64985c
gleich im synth-Pfad) und mit der neuen, Protokoll ohne Laufzeiten und Ergebnisdatei vergleichen."""
import json
import os
import subprocess

ROOT = r'C:\Users\frenn\Documents\Mikroptim\.claude\worktrees\agent-a7f7a02a6dec5ede6'
START = os.path.join(ROOT, 'data', 'systems', 'einzellinse_homotopie_start.json')
if not os.path.exists(START):
    for d, _, fs in os.walk(os.path.join(ROOT, 'tests')):
        if 'einzellinse_homotopie_start.json' in fs:
            START = os.path.join(d, 'einzellinse_homotopie_start.json')
EXES = {'alt': r'C:\mko\t14b\bin\mikroptim.exe', 'neu': r'C:\mko\t15\bin\mikroptim.exe'}
BASE = ['synth', START, '--target-na', '0.4', '--merit-factor', '10', '--max-iterations', '10',
        '--element-stages', '2', '--insertion-improve', '2', '--color-rule', '--json']
VARIANTS = {'a': [], 'b': ['--prune', '--element-budget', '2', '--prune-factor', '0.5']}
os.chdir(r'C:\mko\t15')


def norm(text):
    j = json.loads(text)
    j.pop('seconds', None)
    j.pop('output', None)
    j['result'].pop('seconds', None)
    for s in j['result']['steps']:
        s.pop('seconds', None)
    return json.dumps(j, sort_keys=True)


for v, extra in VARIANTS.items():
    out = {}
    for k, exe in EXES.items():
        f = f'cmp_{k}_{v}.json'
        p = subprocess.run([exe] + BASE + extra + ['-o', f], capture_output=True, text=True,
                           encoding='utf-8')
        out[k] = (norm(p.stdout), open(f, 'rb').read())
    print(v, 'Protokoll gleich' if out['alt'][0] == out['neu'][0] else 'Protokoll VERSCHIEDEN',
          'Datei gleich' if out['alt'][1] == out['neu'][1] else 'Datei VERSCHIEDEN')
