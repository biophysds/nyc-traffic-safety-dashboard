import streamlit as st

from views import (
    overview, methodology, descriptive, geographic,
    locations, temporal, diagnostic, predictive,
    neural, interventions, actions, allocation,
    conclusions
)

st.set_page_config(
    page_title="NYC Traffic Safety Decision Support",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

with st.sidebar:
    st.markdown("## NYC Traffic Safety")
    st.caption("Research study | NYPD collision records")

pages = {
    "Research introduction": [
        st.Page(overview, title="Research Overview", default=True),
        st.Page(methodology, title="Data Sources & Preparation"),
    ],
    "Understanding traffic safety": [
        st.Page(descriptive, title="Descriptive Analytics"),
        st.Page(geographic, title="Geographic Prioritization"),
        st.Page(locations, title="Intersection & Street Explorer"),
        st.Page(temporal, title="Seasonal & Hourly Analysis"),
    ],
    "Statistical and predictive research": [
        st.Page(diagnostic, title="Diagnostic Analytics"),
        st.Page(predictive, title="Predictive Analytics"),
        st.Page(neural, title="Neural Network Research"),
    ],
    "Community solutions": [
        st.Page(interventions, title="Real-World Intervention Outcomes"),
        st.Page(actions, title="Community Safety Action Plans"),
        st.Page(allocation, title="Resource Allocation & Scheduling"),
    ],
    "Research conclusions": [
        st.Page(conclusions, title="Conclusions, Validation & Downloads"),
    ],
}

navigation = st.navigation(pages, position="sidebar", expanded=True)

with st.sidebar:
    st.divider()
    st.caption("Data snapshot: November 24, 2026.")
    st.caption("Research run: December 8, 2026.")
    st.caption("Results are retrospective.")
    st.caption("Recorded injuries are not estimates of injuries prevented.")
    st.markdown(
        "[Research repository]"
        "(https://github.com/biophysds/nyc-traffic-safety-dashboard)"
    )

navigation.run()
