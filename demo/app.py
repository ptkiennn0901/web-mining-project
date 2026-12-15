"""Fake-review detector demo (YelpChi). Run:  streamlit run app.py"""
import json
import uuid
from datetime import date as Date

import pandas as pd
import streamlit as st

import core
from predict import Predictor

st.set_page_config(page_title='Fake review detector', page_icon=':mag:', layout='centered')


@st.cache_resource(show_spinner='Loading the review graph and the models...')
def load():
    return Predictor()


P = load()
results = json.load(open(core.MODELS / 'results.json'))
NAMES = json.load(open(core.CACHE / 'names.json', encoding='utf-8'))      # made-up names for the anonymised ids
EX_FILE = core.HERE / 'examples.json'
EXAMPLES = json.load(open(EX_FILE, encoding='utf-8'))['examples'] if EX_FILE.exists() else []
S = st.session_state
counts = P.df['reviewer_id'].value_counts()
prods = P.products()
lo, hi = P.date_range()


def name(i):
    return NAMES.get(i, i)


def user_name():
    return S.get('name') or name(S.user)


def load_example(i):
    """Log in as the example's reviewer and fill the review form."""
    e = EXAMPLES[i]
    if e['user'] is None:
        S.user, S.new, S.name = f'new-{uuid.uuid4().hex[:12]}', True, 'Jordan Blake (new)'
    else:
        S.user, S.new = e['user'], False
        S.pop('name', None)
    S.biz, S.stars, S.when, S.text = e['product'], e['stars'], Date.fromisoformat(e['date']), e['text']
    S.example = i
    S.pop('last', None)


def example_picker(where):
    if not EXAMPLES:
        return
    with st.expander('Not sure what to write? Try an example', expanded=(where == 'login')):
        st.caption('Each example was checked with the demo model: loading it logs you in as that reviewer and fills the '
                   'form. Press **Submit review** to see the verdict.')
        i = st.selectbox('Example', range(len(EXAMPLES)), format_func=lambda i: EXAMPLES[i]['title'], key=f'pick_{where}')
        st.button('Load example', on_click=load_example, args=(i,), key=f'load_{where}')


# ------------------------------------------------------------------ login
if 'user' not in S:
    st.title('Fake review detector')
    st.caption('YelpChi: 67,395 Chicago hotel and restaurant reviews. Your review becomes a new node of the '
               'review graph, and the model predicts whether Yelp\'s filter would flag it. '
               'Names of reviewers and businesses are made up: the data set only has anonymous ids.')
    kind = st.radio('Log in as', ['Existing reviewer', 'New reviewer'], horizontal=True)
    if kind == 'Existing reviewer':
        top = counts[counts >= 2].index[:3000].tolist()
        st.write(f'{len(counts):,} reviewers in the data. Pick one of the {len(top):,} most active (type to search).')
        pick = st.selectbox('Reviewer', top, format_func=lambda u: f'{name(u)}  ({counts[u]} reviews)')
        if st.button('Log in', type='primary'):
            S.user, S.new = pick, False
            st.rerun()
    else:
        nm = st.text_input('Your name')
        if st.button('Create account and log in', type='primary', disabled=not nm.strip()):
            S.user, S.new, S.name = f'new-{uuid.uuid4().hex[:12]}', True, nm.strip()
            st.rerun()
    st.divider()
    example_picker('login')
    st.stop()

# ------------------------------------------------------------------ logged in
with st.sidebar:
    st.subheader(user_name())
    st.caption('New reviewer: no review history' if S.new else f'Existing reviewer, {counts[S.user]} earlier review(s)')
    if st.button('Log out'):
        for k in ('user', 'new', 'name', 'last', 'example', 'biz', 'stars', 'when', 'text'):
            S.pop(k, None)
        st.rerun()
    m = results['demo_model']
    st.divider()
    st.markdown(f'**Model: {m}**  \nchosen for the highest validation AP')
    st.dataframe(pd.DataFrame(results['summary']).T[['AP', 'AUC-ROC', 'Macro-F1']], use_container_width=True)
    st.caption(f'Test set, %, mean ± std over seeds {", ".join(map(str, results["seeds"]))}.')

st.title('Write a review')
if not S.new:
    hist = P.user_reviews(S.user)
    with st.expander(f'Your {len(hist)} earlier review(s)', expanded=False):
        show = pd.DataFrame({'date': hist['date'].dt.date, 'business': hist['product_id'].map(name),
                             'type': hist['domain'], 'stars': hist['rating'], 'text': hist['text'].str.slice(0, 120)})
        st.dataframe(show, hide_index=True, use_container_width=True)
example_picker('review')
if 'example' in S:
    e = EXAMPLES[S.example]
    st.info(f"Example loaded: expected verdict **{e['expected'].upper()}** (model score {e['score']:.3f}). "
            'Edit the text or rating to see how the score changes.')

S.setdefault('stars', 5); S.setdefault('when', hi); S.setdefault('text', '')
with st.form('review'):
    pid = st.selectbox('Business', prods.index, key='biz',
                       format_func=lambda p: f'{name(p)} · {prods.domain[p]} · {prods.n[p]} reviews · '
                                             f'average {prods.avg[p]:.1f}★')
    rating = st.select_slider('Rating', options=[1, 2, 3, 4, 5], key='stars', format_func=lambda r: '★' * r)
    when = st.date_input('Date of the review', key='when', min_value=lo, max_value=hi,
                         help='Limited to the period covered by the data (Oct 2004 – Oct 2012).')
    text = st.text_area('Your review', key='text', height=180, placeholder='Tell others about your experience...')
    go = st.form_submit_button('Submit review', type='primary')

if go:
    if len(text.split()) < 3:
        st.warning('Please write at least a few words.')
    else:
        with st.spinner('Adding the review to the graph and scoring it...'):
            S.last = P.predict(S.user, pid, rating, when, text)

if 'last' in S:
    r = S.last
    st.divider()
    if r['fake']:
        st.error('### Likely FAKE\nThe review would probably be filtered by Yelp.')
    else:
        st.success('### Likely GENUINE\nThe review would probably be shown by Yelp.')
    unit = 'rank score' if r['model'] == 'RLA-Ens' else 'probability of fake'
    st.markdown(f'**{r["model"]}** {unit}: **{r["score"]:.3f}** (flagged at ≥ {r["threshold"]:.3f}, the threshold that '
                f'maximizes Macro-F1 on validation).')
    if S.new:
        st.info('You have no earlier reviews, so the model sees no reviewer history: it relies on the text, the rating '
                'and the business context, and is much less accurate for new reviewers.')
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('**All models**')
        st.dataframe(pd.DataFrame({'score': r['scores'], 'flag at ≥': r['thresholds']}).round(3), use_container_width=True)
    with c2:
        st.markdown('**Where the review joined the graph**')
        st.dataframe(r['context'].set_index('relation'), use_container_width=True)
    with st.expander('Engineered features of your review'):
        st.dataframe(r['features'].rename('value').round(4).to_frame(), use_container_width=True, height=300)
    st.caption(f'Scored in {r["seconds"]:.1f} s. Each review is scored on its own: it is not added to your history.')
