from pathlib import Path
import json
import pandas as pd
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
TARGETS = ['pedestrian_injuries', 'cyclist_injuries', 'motorist_injuries']
OUTCOMES = TARGETS + ['injuries']
LABELS = dict(zip(OUTCOMES, ['Pedestrians', 'Cyclists', 'Motorists', 'All road users']))
COLORS = dict(zip(TARGETS, ['#356fa3', '#d48636', '#53865a']))
SECTIONS = {p.name[:2]: p for p in DATA.iterdir() if p.is_dir() and p.name[:2].isdigit()}

@st.cache_data(show_spinner=False, max_entries=18)
def read_table(section, name):
    return pd.read_csv(SECTIONS[section] / (name + '.csv'))

@st.cache_data(show_spinner=False, max_entries=3)
def read_panel(name):
    d = pd.read_parquet(DATA / 'panels' / (name + '.parquet'))
    d['period'] = d['period'].astype(str)
    return d

@st.cache_data(show_spinner=False)
def release():
    return json.loads((ROOT / 'release_manifest.json').read_text())

def human(s):
    return str(s).replace('_', ' ').strip().capitalize()

def choose_target(key, overall=True):
    return st.selectbox('Road-user outcome', OUTCOMES if overall else TARGETS, format_func=lambda x: LABELS[x], key=key)

def show_table(d, key, download=None, height=380):
    if d.empty:
        st.info('No records satisfy this selection in the exported research results.')
    else:
        st.dataframe(d, hide_index=True, use_container_width=True, height=min(height, 38+35*len(d)))
    if download:
        st.download_button('Download displayed table (CSV)', d.to_csv(index=False).encode(), download+'.csv', 'text/csv', key=key+'_download')

def original_file(path, key):
    if path.exists():
        st.download_button('Download original '+path.suffix.lstrip('.').upper(), path.read_bytes(), path.name, key=key)

def archive_browser(sections, key):
    paths = sorted(p for s in sections for p in SECTIONS[s].glob('*.csv'))
    with st.expander('Original research tables'):
        if paths:
            p = st.selectbox('Table', paths, format_func=lambda x: x.parent.name[3:].replace('_',' ')+' / '+human(x.stem), key=key+'_table')
            d = read_table(p.parent.name[:2],p.stem)
            st.caption(f'{len(d):,} rows. Preview of the original file; download retains every original row and column.')
            show_table(d.head(1000),key+'_preview')
            original_file(p,key+'_raw')
    with st.expander('Original research figures'):
        figs = sorted(p for s in sections for p in SECTIONS[s].glob('*.png'))
        if figs:
            p = st.selectbox('Figure', figs, format_func=lambda x: human(x.stem), key=key+'_figure')
            st.image(str(p),use_container_width=True)
            original_file(p,key+'_figure_raw')
        else:
            st.caption('No figures were exported in these sections.')

def chart(fig):
    fig.update_layout(margin=dict(l=15,r=15,t=65,b=15),legend_title_text='',height=450)
    st.plotly_chart(fig,use_container_width=True)

def map_points(d,lat,lon,color,hover, key):
    q=d.dropna(subset=[lat,lon]).head(1500)
    if q.empty:
        st.info('No mapped locations in the selection.');return
    # Map centers from the exported tables, not estimated geometry.
    fig=px.scatter_map(q,lat=lat,lon=lon,color=color,hover_name=hover,zoom=10,map_style='carto-positron',color_continuous_scale='Blues' if pd.api.types.is_numeric_dtype(q[color]) else None)
    fig.update_traces(marker={'size':8});fig.update_layout(height=510,margin=dict(l=0,r=0,t=0,b=0))
    st.plotly_chart(fig,use_container_width=True,key=key)
    st.caption(f'{len(q):,} displayed points (maximum 1,500); segment markers are centers, not segment boundaries. Basemap requires connectivity.')

def heading(title,question):
    st.title(title);st.markdown(question)

def foot(text):
    st.markdown('**Community application.** '+text)
