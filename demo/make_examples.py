"""Find example reviews the demo model really classifies as genuine or fake -> examples.json.

Hand-written texts in a fake style (short, generic, extreme) and a genuine style (specific, mixed), each
scored for three kinds of reviewer: a new account, an established reviewer with a clean record, and a
reviewer whose earlier (training) reviews were filtered. Only combinations the model labels as intended
are kept, so every example shows the verdict it is named after.
"""
import json

import numpy as np

import core
from predict import Predictor

FAKE = [
    (5, 'restaurant', 'Best restaurant in Chicago!!! Amazing food, amazing service, amazing everything. You HAVE to try it!'),
    (5, 'restaurant', 'Absolutely perfect. Five stars. The staff are wonderful and the food is the best I have ever had. Highly recommend!!'),
    (5, 'restaurant', 'I love this place so much! Everything was delicious and the owner is so nice. Will definitely come back again and again!'),
    (1, 'restaurant', 'Worst place ever. Rude staff, terrible food, dirty tables. Never going back. AVOID!!!'),
    (5, 'hotel', 'Perfect hotel!!! Perfect location, perfect rooms, perfect staff. Best hotel in Chicago, book it now!'),
    (1, 'hotel', 'Horrible hotel. Dirty, rude, overpriced. Worst stay of my life. Do not stay here!!!'),
    (5, 'restaurant', 'Great food great service great price. Best pizza ever!!! 5 stars!!!'),
    (5, 'restaurant', 'Wow just wow. Amazing!!! My new favorite place, I tell all my friends about it.'),
]
GENUINE = [
    (4, 'restaurant', 'We came on a Tuesday around 7pm and waited about twenty minutes for a table for four. The deep dish was '
     'good, the crust a little dry at the edges, the sauce bright and not too sweet. Service was friendly but slow once it got '
     'busy. Prices are fair for the neighborhood. I would come back for lunch rather than dinner.'),
    (3, 'restaurant', 'Decent but not special. The short rib was tender, but the risotto was underseasoned and a bit gummy. '
     'Cocktails are creative and strong, and our server recommended a nice Malbec. It gets loud on Friday nights, so not '
     'great for conversation.'),
    (4, 'hotel', 'Stayed three nights for a conference. The room on the 12th floor was clean and quiet, though the bathroom '
     'was small and the shower pressure weak. The front desk let us check in early. Breakfast is overpriced at $24; there are '
     'better cafes a block away. The location is the main selling point.'),
    (2, 'restaurant', 'Disappointing second visit. The tacos al pastor that I liked last spring were dry this time, and the '
     'salsa bar was half empty. Our waiter apologized and took the drinks off the bill, which was kind. Still, for $15 a '
     'plate I expect better.'),
    (3, 'hotel', 'Mixed feelings. The lobby and bar are beautiful and the bed was comfortable, but our room faced the el '
     'tracks and the trains woke us up at 5am. Ask for a room on the lake side. Parking was $55 a night, which nobody '
     'mentioned when we booked.'),
    (4, 'restaurant', 'Good neighborhood spot. I usually get the pho with brisket and tendon; the broth is clear and '
     'fragrant, though I add a little hoisin. Spring rolls are fresh but small. Cash only, and they close at 9 on '
     'weeknights, so plan ahead.'),
    (2, 'restaurant', 'The burger was cooked medium well although I asked for medium rare, and the fries were lukewarm. The '
     'milkshake was very good. Service was quick at lunch. Probably fine if you are in a hurry, but there are better burgers '
     'on this street.'),
    (4, 'hotel', 'Small boutique hotel with friendly staff. Our room was tiny but stylish, and the free evening wine hour was '
     'a nice touch. Walls are thin, we could hear the neighbors. Ten minutes on foot to the Art Institute.'),
]

P = Predictor()
df, tm, y = P.df, P.train_mask, P.y
names = json.load(open(core.CACHE / 'names.json', encoding='utf-8'))      # from build.py
cnt = df['reviewer_id'].value_counts()
lab = df[tm].groupby('reviewer_id')['label'].agg(['sum', 'count'])
clean = [u for u in lab[(lab['sum'] == 0) & (lab['count'] >= 4)].index if cnt[u] >= 6][:12]
flagged = [u for u in lab[(lab['sum'] >= 2) & (lab['sum'] == lab['count'])].index][:12]
prods = P.products()
pick = {d: prods[prods.domain == d].index[[0, 3, 8, 20]].tolist() for d in ('restaurant', 'hotel')}
date = '2012-08-20'

rows = []
for style, texts in (('fake', FAKE), ('genuine', GENUINE)):
    for ti, (stars, dom, text) in enumerate(texts):
        for kind, users in (('new', ['new-example']), ('clean', clean), ('flagged', flagged)):
            for u in users:
                for pid in pick[dom]:
                    o = P.predict(u, pid, stars, date, text)
                    rows.append(dict(style=style, ti=ti, kind=kind, user=u, product=pid, stars=stars, text=text,
                                     score=o['score'], fake=bool(o['fake'])))
thr = P.state['thresholds'][P.demo_model]
import pandas as pd
R = pd.DataFrame(rows)
print('threshold', round(thr, 3))
print(R.groupby(['style', 'kind'])['fake'].mean().round(2).unstack())
print(R.groupby(['style', 'kind'])['score'].mean().round(3).unstack())

examples = []
for style, want in (('genuine', False), ('fake', True)):
    for kind in ('new', 'clean', 'flagged'):
        ok = R[(R['style'] == style) & (R['kind'] == kind) & (R['fake'] == want)]
        if ok.empty:
            continue
        ok = ok.sort_values('score', ascending=not want).drop_duplicates('ti')
        for _, r in ok.head(2).iterrows():
            examples.append({'title': '', 'expected': 'fake' if want else 'genuine', 'reviewer_kind': kind,
                             'user': None if kind == 'new' else r.user, 'product': r['product'], 'stars': int(r.stars),
                             'date': date, 'text': r.text, 'score': round(float(r.score), 3)})
for e in examples:
    e['user_name'] = 'New reviewer' if e['user'] is None else names[e['user']]
    who = 'a new reviewer' if e['user'] is None else e['user_name'] + (
        ', whose past reviews were filtered' if e['reviewer_kind'] == 'flagged' else ', regular reviewer')
    e['title'] = f"{e['expected'].title()} · {e['stars']}★ {names[e['product']]} · {who} · “{' '.join(e['text'].split()[:6])}…”"
json.dump({'threshold': thr, 'examples': examples}, open(core.HERE / 'examples.json', 'w', encoding='utf-8'),
          ensure_ascii=False, indent=1)
for e in examples:
    print(e['score'], e['title'])
