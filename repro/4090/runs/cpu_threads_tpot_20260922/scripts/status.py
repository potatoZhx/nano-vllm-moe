"""Read progress without importing either inference engine."""
from common import *

def main():
    result={}
    for name in ('status','progress','launcher'):
        if (ROOT/f'{name}.json').exists():result[name]=read(ROOT/f'{name}.json')
    for phase in ('smoke','formal'):
        records=[read(p) for p in (ROOT/phase).glob('*/*/*/complete.json')]
        result[phase]=dict(complete=sum(bool(r['ok']) for r in records),failed=sum(not r['ok'] for r in records),expected=30,
                          recorded_requests=len(list((ROOT/phase).glob('*/*/*/*/result.json'))))
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
