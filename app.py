import streamlit as st
from views import (overview, methodology, descriptive, geographic, locations, temporal, diagnostic,
                   predictive, neural, interventions, actions, allocation, conclusions)

st.set_page_config(page_title='NYC Traffic Safety Decision Support',page_icon='🚦',layout='wide')

pages={
    'Research introduction': [('Research Overview',overview),('Data Sources & Preparation',methodology)],
    'Understanding traffic safety': [('Descriptive Analytics',descriptive),('Geographic Prioritization',geographic),('Intersection & Street Explorer',locations),('Seasonal & Hourly Analysis',temporal)],
    'Statistical and predictive research': [('Diagnostic Analytics',diagnostic),('Predictive Analytics',predictive),('Neural Network Research',neural)],
    'Community solutions': [('Real-World Intervention Outcomes',interventions),('Community Safety Action Plans',actions),('Resource Allocation & Scheduling',allocation)],
    'Research conclusions': [('Conclusions, Validation & Downloads',conclusions)]
}
with st.sidebar:
    st.markdown('## NYC traffic safety')
    st.caption('Research study | NYPD collision records')
    category=st.selectbox('Research section',list(pages))
    label=st.radio('Page',[n for n,_ in pages[category]])
    st.divider()
    st.caption('Data snapshot: November 24, 2026. Research run: December 8, 2026. Results are retrospective.')
    st.caption('Recorded injuries are not estimates of injuries prevented.')
    st.markdown('[Research repository](https://github.com/biophysds/nyc-traffic-safety-dashboard)')
for name, page in pages[category]:
    if name==label:
        page();break
