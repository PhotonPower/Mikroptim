"""Stand der M6-T15-Läufe: je synth-Protokoll Status, NA, Elemente, Einfügungen, Rückbauten,
Aperturschritte (angenommen, wegen Aperturgrenze abgelehnt, größtes rms_main der angenommenen)."""
import glob
import json
import os
import sys

BASE = r'C:\Users\frenn\Documents\Mikroptim\.claude\worktrees\agent-a7f7a02a6dec5ede6\docs\ergebnisse\m6-t15'
runs = sys.argv[1:] or ['Z1S', 'F3ZS']
for run in runs:
    print('==', run)
    for p in sorted(glob.glob(os.path.join(BASE, run, '*_log.json')), key=os.path.getmtime):
        try:
            r = json.load(open(p, encoding='utf-8'))['result']
        except Exception as e:  # noqa
            print(os.path.basename(p), 'nicht lesbar', e)
            continue
        ap = [s for s in r['steps'] if s['kind'] in ('aperture', 'aperture_field')]
        acc = [s for s in ap if s['accepted']]
        rmsm = [s['lm'].get('rms_main_waves') for s in acc if s.get('lm')]
        rmsm = [x for x in rmsm if x is not None]
        lim = sum(1 for s in ap if 'Aperturgrenze' in s['operation'])
        rem = [s['operation'][:140] for s in r['steps'] if s['kind'] == 'removal' and s['accepted']]
        print(f"{os.path.basename(p):32s} {r['status']:16s} NA {r['point']['aperture']:.4f} "
              f"Feld {r['point']['field']:.3f} El {r['start_elements']}->{r['elements']} "
              f"ins {r['insertions']} rem {r.get('removals', '-')}/{r.get('removal_attempts', '-')} "
              f"ap {len(acc)}/{len(ap)} limit {lim} rms_main_max {max(rmsm) if rmsm else '-'}")
        msg = r['message']
        if 'Sperre' in msg or 'Aperturgrenze' in msg:
            print('    ', msg[:300])
        for t in rem:
            print('     entfernt:', t)
