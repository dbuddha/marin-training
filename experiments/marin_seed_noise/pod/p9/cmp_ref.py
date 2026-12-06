import json, gzip, sys, collections, numpy as np
ref = json.load(gzip.open(sys.argv[1], 'rt')); new = json.load(gzip.open(sys.argv[2], 'rt'))
rmap = {}
for k, rows in ref['instances'].items():
    spec = next(t['task'] for t in ref['metrics']['tasks'] if k.startswith(t['task'].replace(':', '_')) )
    rmap[spec] = rows
def am(r):
    im = r.get('instance_metrics', {})
    for m in ('accuracy', 'greedy_accuracy'):
        if m in im: return list(im[m].values())[0]
tot = collections.Counter(); bad = []; dl = []; per = {}
for spec, rows in new['instances'].items():
    R = collections.defaultdict(list)
    for r in rmap.get(spec, []): R[(r['native_id'], r.get('label'))].append(r)
    a = b = 0
    for r in rows:
        c = R.get((r['native_id'], r.get('label')), [])
        if len(c) != 1: tot['unmatched'] += 1; continue
        c = c[0]; tot['matched'] += 1
        for o, p in zip(r['model_output'], c['model_output']):
            tot['conts'] += 1
            if (o['num_tokens'], o['num_tokens_all']) != (p['num_tokens'], p['num_tokens_all']):
                tot['tokmismatch'] += 1; bad.append((spec, r['native_id'], o['num_tokens'], p['num_tokens'], o['num_tokens_all'], p['num_tokens_all']))
            dl.append(o['sum_logits'] - p['sum_logits'])
            if o.get('is_greedy') != p.get('is_greedy'): tot['greedy_diff'] += 1
        x, y = am(r), am(c)
        if x is not None:
            a += 1; b += (x == y)
    per[spec] = (a, b)
dl = np.abs(np.array(dl))
print(dict(tot)); print('abs sum_logits diff: median %.4f p99 %.4f max %.4f' % (np.median(dl), np.quantile(dl, .99), dl.max()))
agree = sum(v[1] for v in per.values()) / max(1, sum(v[0] for v in per.values()))
print('instance metric agreement %.4f over %d' % (agree, sum(v[0] for v in per.values())))
print('worst tasks', sorted(((v[1]/v[0], k, v) for k, v in per.items() if v[0]), key=lambda z: z[0])[:6])
print('token mismatches sample', bad[:8])
