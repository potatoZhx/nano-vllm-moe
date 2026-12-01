"""Standalone canvas timeline; full phase windows, exact widths, batch navigation."""
import json
from pathlib import Path


def write_viewer(output,data,lanes,colors,segment_colors):
    payload={}
    for key,d in data.items():
        names=list(dict.fromkeys(e['name'] for e in d['events']))
        lookup={n:i for i,n in enumerate(names)}
        payload[key]=dict(label=d['label'],names=names,
            events=[[round(e['a'],6),round(e['b'],6),lanes.index(e['lane']),lookup[e['name']],e.get('target'),e.get('batch')]
                    for e in d['events']],
            segments=d['segment_rows'],phases=d['phases'],rounds=d['rounds'],batches=d['batches'])
    template=(Path(__file__).with_name('viewer.html')).read_text()
    payload=dict(data=payload,lanes=lanes,colors=colors,segmentColors=segment_colors)
    (output/'timeline_corrected.html').write_text(template.replace('PAYLOAD',json.dumps(payload,separators=(',',':')).replace('<','\\u003c')))
