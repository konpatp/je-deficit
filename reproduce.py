"""Recompute every registered paper result and compare it with the printed value.

    python reproduce.py            # all results
    python reproduce.py ID [ID...] # selected results
Exits nonzero when any printed value is not reproduced at its printed precision."""
import json
import sys
from pathlib import Path

from jepaper import results


def main(selected):
    registry = json.loads((Path(__file__).parent/'registry.json').read_text())['results']
    names = {entry['id'] for entry in registry}
    if not names or len(names) != len(registry) or any(not r['expected'] for r in registry):
        raise ValueError('Empty or duplicate result registration')
    unknown = set(selected) - names
    if unknown:
        raise ValueError(f"Unknown result IDs: {sorted(unknown)}")
    cache, failed, checked = {}, 0, 0
    for entry in registry:
        if selected and entry['id'] not in selected:
            continue
        name = entry['compute']
        if name not in cache:
            cache[name] = getattr(results, name)()
        got = cache[name]
        for key, want in entry['expected'].items():
            checked += 1
            value = got[key]
            ok = round(value, entry['decimals']) == round(want, entry['decimals'])
            failed += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {entry['id']:28s} {key:26s} paper {want:<8} reproduced {value:.6g}")
    print(f'{checked} values reproduced' if not failed else f'{failed} values not reproduced')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
