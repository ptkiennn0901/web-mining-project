"""Made-up display names for the anonymised YelpChi ids (products and reviewers). Deterministic: the same id
always gets the same name. Written to demo/cache/names.json by build.py (or `python names.py`); read by the app."""
import json
import random

import core

R_ADJ = ['Rusty', 'Golden', 'Copper', 'Blue', 'Little', 'Smoky', 'Crimson', 'Silver', 'Hungry', 'Lucky', 'Velvet', 'Wild',
         'Olive', 'Salty', 'Honey', 'Iron', 'Juniper', 'Maple', 'Saffron', 'Ember', 'Wicker', 'Brass', 'Cedar', 'Sunny']
R_NOUN = ['Spoon', 'Fork', 'Kettle', 'Lantern', 'Table', 'Oven', 'Pig', 'Goat', 'Anchor', 'Barrel', 'Plate', 'Fig', 'Crane',
          'Hearth', 'Skillet', 'Pepper', 'Ladle', 'Rooster', 'Pearl', 'Thistle', 'Bramble']
R_KIND = ['Kitchen', 'Bistro', 'Tavern', 'Grill', 'Trattoria', 'Café', 'Diner', 'Eatery', 'Taqueria', 'Brasserie',
          'Noodle Bar', 'Pizzeria', 'Smokehouse', 'Supper Club']
H_PLACE = ['Lakeshore', 'Wabash', 'Michigan Avenue', 'River North', 'Gold Coast', 'Lincoln Park', 'Wicker Park', 'Loop',
           'Streeterville', 'Navy Pier', 'Millennium', 'Wrigley', 'Union Station', 'Magnificent Mile', 'Bucktown',
           'Old Town', 'Grant Park', 'State Street', 'Fulton Market', 'West Loop']
H_KIND = ['Hotel', 'Grand Hotel', 'Inn', 'Suites', 'Plaza', 'Tower Hotel', 'Lodge', 'Residences', 'Boutique Hotel']
FIRST = ['Maria', 'James', 'Linh', 'David', 'Sofia', 'Michael', 'Emma', 'Daniel', 'Olivia', 'Chris', 'Ava', 'Ryan', 'Mia',
         'Kevin', 'Grace', 'Jason', 'Chloe', 'Brian', 'Hannah', 'Eric', 'Zoe', 'Mark', 'Leah', 'Adam', 'Nora', 'Paul',
         'Julia', 'Sam', 'Ella', 'Ben', 'Lucy', 'Tom', 'Anna', 'Nick', 'Ivy', 'Alex', 'Ruby', 'Luis', 'Maya', 'Omar',
         'Priya', 'Hiro', 'Mei', 'Jamal', 'Fatima', 'Diego', 'Elena', 'Noah', 'Aisha', 'Lucas', 'Sara', 'Ethan', 'Nina',
         'Owen', 'Clara', 'Leo', 'Rosa', 'Jack', 'Iris', 'Henry', 'Vera', 'Max', 'Tara', 'Felix', 'Dana', 'Ian', 'Kim',
         'Raj', 'Ana', 'Marco', 'Yuki', 'Tariq', 'Lena', 'Victor', 'Jade', 'Andre', 'Bea', 'Carl', 'Dina', 'Ezra', 'Gwen',
         'Hugo', 'Isla', 'Joel', 'Kara', 'Liam', 'Mila', 'Nate', 'Opal', 'Pete', 'Quinn', 'Rhea', 'Seth', 'Tess', 'Uma',
         'Wade', 'Xena', 'Yara', 'Zack', 'Minh', 'Duc', 'Huong', 'Thao', 'Bao', 'Khanh']
LAST = ['Lopez', 'Nguyen', 'Smith', 'Kowalski', 'Patel', 'Johnson', 'Garcia', 'Kim', 'Brown', 'Rossi', 'Chen', 'Miller',
        "O'Brien", 'Novak', 'Davis', 'Tran', 'Wilson', 'Silva', 'Moore', 'Khan', 'Taylor', 'Murphy', 'Anderson', 'Park',
        'Thomas', 'Sato', 'Jackson', 'Costa', 'White', 'Weber', 'Harris', 'Ivanova', 'Martin', 'Dubois', 'Clark', 'Lee',
        'Lewis', 'Ali', 'Walker', 'Hall', 'Young', 'Allen', 'King', 'Wright', 'Scott', 'Green', 'Baker', 'Adams', 'Nelson',
        'Hill', 'Campbell', 'Mitchell', 'Roberts', 'Carter', 'Phillips', 'Evans', 'Turner', 'Torres', 'Parker', 'Collins',
        'Edwards', 'Stewart', 'Morris', 'Rogers', 'Reed', 'Cook', 'Morgan', 'Bell', 'Cooper', 'Ward', 'Cox', 'Diaz',
        'Richardson', 'Wood', 'Watson', 'Brooks', 'Bennett', 'Gray', 'James', 'Reyes', 'Cruz', 'Hughes', 'Price', 'Myers',
        'Long', 'Foster', 'Sanders', 'Ross', 'Morales', 'Powell', 'Sullivan', 'Russell', 'Ortiz', 'Jenkins', 'Gutierrez',
        'Perry', 'Butler', 'Barnes', 'Fisher', 'Henderson', 'Coleman', 'Simmons', 'Pham', 'Le', 'Hoang', 'Vu', 'Dang']


def build(df):
    rnd = random.Random(717)
    prods = df.groupby('product_id')['domain'].first().sort_index()
    rest = [f'The {a} {n}' for a in R_ADJ for n in R_NOUN] + [f'{a} {n} {k}' for a in R_ADJ for n in R_NOUN for k in R_KIND]
    hotel = [f'{p} {k}' for p in H_PLACE for k in H_KIND]
    rnd.shuffle(rest); rnd.shuffle(hotel)
    names = {}
    for pid, dom in prods.items():
        names[pid] = (hotel if dom == 'hotel' else rest).pop()
    users = sorted(df['reviewer_id'].unique())
    pairs = [f'{f} {l}' for f in FIRST for l in LAST]
    rnd.shuffle(pairs)
    triples = [f'{f} {m}. {l}' for f in FIRST for m in 'ABCDEFGHJKLMNPRSTW' for l in LAST]
    rnd.shuffle(triples)
    pool = pairs + triples
    for i, u in enumerate(users):
        names[u] = pool[i]
    return names


if __name__ == '__main__':
    df = core.load_corpus()
    n = build(df)
    assert len(set(n.values())) == len(n), 'names must be unique'
    json.dump(n, open(core.CACHE / 'names.json', 'w', encoding='utf-8'), ensure_ascii=False)
    print(len(n), 'names; e.g.', list(n.values())[:3], list(n.values())[-3:])
