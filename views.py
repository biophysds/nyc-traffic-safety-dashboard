import calendar
import ast
import hashlib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from research import (ROOT, DATA, SECTIONS, TARGETS, OUTCOMES, LABELS, COLORS, read_table,
                      read_panel, release, human, choose_target, show_table, original_file,
                      archive_browser, chart, map_points, heading, foot)
from recurrent import load_weights, sequence, predict, COUNTS


def overview():
    heading('NYC Traffic Safety Decision Support', 'Where and when should NYC communities investigate traffic safety problems, and which measures warrant further review?')
    st.caption('Graduate analytics research · Fixed NYPD data snapshot, November 24, 2026 · Final research run, December 8, 2026')
    counts=read_table('01','analysis_eligibility'); a=read_table('19','intersection_and_street_recommendations'); r=read_table('04','replicated_associations'); i=read_table('18','intervention_outcomes')
    for col,(label,value) in zip(st.columns(3), [('Source collision records',f"{int(counts.loc[counts.analysis=='Raw','records'].iloc[0]):,}"),('Safety action profiles',f'{len(a):,}'),('Replicated adjusted associations',f'{len(r):,}')]): col.metric(label,value)
    for col,(label,value) in zip(st.columns(3), [('Ranked recent intersections',f"{len(read_table('12','intersection_priority_rankings')):,}"),('Ranked recent street segments',f"{len(read_table('13','street_priority_rankings')):,}"),('Evaluated intervention projects',i.project_id.nunique())]): col.metric(label,value)
    st.subheader('Research objective')
    st.markdown('Identify practical, geographically specific traffic safety investigation priorities for pedestrians, cyclists and motorists; compare the analytical methods at equal resource capacity; and establish how proposed safety changes can be evaluated over time. The objective is better evidence for public decisions, not merely higher model accuracy.')
    st.subheader('Research questions and principal findings')
    questions = {
        'RQ1': 'Which intersections and street segments should be prioritized for pedestrian, cyclist and motorist safety investigations, and during which seasons, days and hours?',
        'RQ2': 'Which geographic, temporal, vehicle and reported contributing characteristics are associated with injuries, and what location-specific safety measures warrant investigation?',
        'RQ3': 'Can historical collision patterns anticipate subsequent injury concentrations and improve geographic resource allocation, including at individual intersections?'
    }
    answers = {
        'RQ1': 'At 25 locations per month, historical injury ranking captured 9,647 versus 9,345 injuries on 1 km grids; collision-frequency ranking captured 558 versus 489 at intersections and 830 versus 719 on street segments. Twelve of 47 selected timing windows passed the recurrence rule; seven full-day motorist seasonal reviews were retained in the schedule.',
        'RQ2': 'Forty-four adjusted citywide associations replicated. No local factor association independently replicated. There are 82 location/road-user action profiles and four eligible documented improvement projects; only two projects showed favorable changes in total injuries relative to matched comparison locations.',
        'RQ3': 'None of the 15 selected conventional and recurrent forecast outcomes passed the full acceptance screen. Historical baselines and scale-appropriate historical prioritization remain the reference for planning.'
    }
    for _,row in read_table('10','research_question_answers').iterrows():
        st.markdown(f"**{row.question} — {questions[row.question]}**")
        st.write(answers[row.question])
        st.markdown('**Community application:** '+row.community_use)
        st.caption('Long-term value: '+row.long_term_value)
    st.caption('Eight project-outcome summary groups refer to geographic-level/road-user groupings; there are four distinct evaluated project records.')
    st.subheader('How to use this application')
    st.markdown("""
- **Where to investigate:** compare geographic scales, then search the intersection and street rankings.
- **When to investigate:** distinguish observed joint peaks from supported recurring windows before considering a seasonal schedule.
- **What to investigate:** use the local action profiles alongside the citywide diagnostic evidence; review actual site conditions before proposing a change.
- **How to allocate resources:** compare historical injury capture at equal capacity and choose a road-user objective explicitly.
- **How to evaluate a change:** examine the documented intervention cases and their matched comparisons; monitor equivalent pre/post periods and exposure where available.
- **How to reproduce the work:** inspect the original result tables, figures, model settings, saved artifacts and integrity checks on the final page.
""")
    st.subheader('How the research was conducted')
    st.markdown('The full police-reported collision snapshot was audited, cleaned and standardized. Geographic grids, geometry-supported intersection candidates and street segments were used to compare historical priorities. Count regression and machine learning evaluated injury characteristics; historical baselines and recurrent models evaluated monthly injury forecasting. Matched retrospective street-improvement comparisons and location-specific action profiles translate the results into investigation priorities.')
    st.markdown('**Primary outcomes:** pedestrian, cyclist and motorist injury counts. Fatalities and collision frequency are supporting measures. Explanatory variables include recorded contributing factors, vehicle categories, geographic location, calendar and clock time, interactions, and historical lagged counts.')
    st.info('Historical injury burden performed better at the grid level, but collision frequency performed better at the evaluated intersection and street scales. None of the 15 selected forecast outcomes passed every practical acceptance criterion. Historical methods remain the planning reference.')
    foot('Use the navigation to examine the evidence, select a location, review proposed safety actions and explore how limited investigation capacity changes injury coverage.')
    st.caption('This application does not predict individual collisions, establish causation, or estimate injuries prevented.')


def methodology():
    heading('Data sources and preparation','Why can the recorded collision data support safety investigation priorities, and where are its limits?')
    st.markdown('The primary source is the [NYPD Motor Vehicle Collisions – Crashes dataset](https://data.cityofnewyork.us/Public-Safety/Motor-Vehicle-Collisions-Crashes/h9gi-nx95). The preserved November 24 snapshot contains 2,307,963 records and 29 columns, from July 1, 2012 to November 21, 2026. Complete-year trends use 2013–2025; the main diagnostic and local priority period is 2021–2025.')
    st.subheader('Supplemental geographic and project sources')
    show_table(read_table('11','supplemental_source_availability'),'sources')
    st.markdown('Official source pages: [street centerlines](https://data.cityofnewyork.us/d/inkn-q76z), [intersection projects](https://data.cityofnewyork.us/d/shr7-eqdc), [corridor projects](https://data.cityofnewyork.us/d/if4c-w48d), and [bicycle infrastructure](https://data.cityofnewyork.us/d/mzxg-pwib). The published source manifest retains the source counts, checksums, retrieval dates and schemas.')
    st.subheader('Reproducible research design')
    st.markdown('The original CSV was read from scratch, with the SHA-256 checked before and after processing. The full snapshot was used for preparation and descriptive analysis; analysis-specific subsets and model caps are documented rather than treated as the full population. UTM Zone 18N (EPSG:32618) provides projected distances and 1 km grids. Named intersection candidates use a 50 m distance threshold and 15 m ambiguity rule; segment matching uses a 30 m threshold. These are geometric assignments, not field inspections.')
    with st.expander('Training population, feature sets and study configuration'):
        show_table(read_table('10','training_data_usage'),'training_usage')
        st.caption('Public configuration view derived from the original settings; the private input path is omitted. Research parameters are retained.')
        st.json(__import__('json').loads((ROOT/'study_settings.json').read_text(encoding='utf-8')))
        original_file(ROOT/'study_settings.json','study_settings_download')
    st.subheader('Data quality and historical comparability')
    st.write('15,287 reported injury totals and 146 fatality totals disagreed with their road-user component sums. Original values were preserved and discrepancy sensitivity was evaluated. Approximately 89.19% of all collision coordinates passed the geographic bounds screen; this is not proof of exact location.')
    r=read_table('01','reporting_regimes');chart(px.line(r,x='year',y=['crashes','injuries'],markers=True,title='Reported collisions fell sharply in 2020 while injury counts changed less',labels={'value':'Recorded count'}))
    st.write('The reporting-policy expansion in April 2020 coincided with the pandemic. These data cannot isolate their individual effects. Records without usable coordinates remain eligible for citywide analyses.')
    st.subheader('Street-field interpretation and geographic matching')
    show_table(read_table('01','street_field_audit'),'field')
    st.write('In this snapshot, the labeled OFF STREET NAME field supplied the second named street for candidate intersections, while ON + labeled CROSS was absent. The original field values were preserved. Candidate intersections were matched against an official street centerline network by name and distance, with ambiguity checks. Current geometry is not evidence of unchanged historical infrastructure.')
    d=read_table('12','location_matching_denominators');d=d[d.year.between(2021,2025)]
    show_table(d[['year','citywide_records','named_pair_candidates','intersection_matched','segment_matched']],'match')
    st.caption('Intersection and street-segment assignments can overlap. The matched subsets are not a census of all locations.')
    st.subheader('Analysis eligibility and feature definitions')
    show_table(read_table('01','analysis_eligibility'),'eligibility')
    show_table(read_table('01','feature_dictionary'),'features',download='feature_dictionary')
    foot('Quality screening makes geographic evidence interpretable and avoids basing local decisions on misidentified or unlocated records.')
    archive_browser(['01','11','12'],'method')


def descriptive():
    heading('Descriptive analytics','How have recorded injuries, fatalities and reported collisions varied across NYC and over time?')
    a=read_table('02','annual_outcomes'); cols=['crashes','total_injuries','total_fatalities']+TARGETS
    y=st.selectbox('Annual measure',cols,index=1,format_func=human); years=st.slider('Calendar years',int(a.year.min()),int(a.year.max()),(2013,2025))
    d=a[a.year.between(*years)];chart(px.line(d,x='year',y=y,markers=True,title=f'{human(y)}: highest recorded annual count in {int(d.loc[d[y].idxmax(), "year"])}' if not d.empty else f'{human(y)} by year',labels={y:human(y)}))
    st.caption('This annual table contains complete calendar years only (2013–2025). Reported collision frequency is affected by changes in reporting practices.')
    target=choose_target('desc_target',False);m=read_table('02','monthly_daily_injuries').copy();m['month_name']=m.month.map(lambda x:calendar.month_abbr[int(x)])
    peak=m.loc[m[target].idxmax()];chart(px.bar(m,x='month_name',y=target,title=f'{LABELS[target]}: average daily injuries peak in {calendar.month_name[int(peak.month)]}',labels={target:'Mean daily recorded injuries','month_name':'Month'}))
    h=read_table('02',target+'_weekday_hour');z=h.drop(columns='weekday').to_numpy();chart(px.imshow(z,x=[str(x) for x in range(24)],y=[calendar.day_abbr[int(x)] for x in h.weekday],aspect='auto',color_continuous_scale='Blues',labels={'x':'Hour','y':'Weekday','color':'Injured people per day'},title=f'{LABELS[target]}: mean daily injuries by weekday and hour'))
    b=read_table('02','borough_outcomes');chart(px.bar(b.sort_values(target,ascending=False),x='borough',y=target,title='Recorded injury burden differs across boroughs'))
    f=read_table('02','recorded_characteristics');chart(px.bar(f.sort_values(target).tail(15),x=target,y='feature',orientation='h',title='Recorded vehicle and contributing characteristics',labels={target:'Recorded injuries'}));st.caption('Characteristics can overlap. Counts are not exposure-adjusted risks or causal effects.')
    foot('Use these citywide patterns to identify broader seasonal and road-user priorities, then examine specific locations before choosing an investigation.')
    archive_browser(['02'],'descriptive')


def geographic():
    heading('Geographic prioritization','RQ1: Does the most useful historical ranking strategy depend on the geographic resolution?')
    t=choose_target('geo_target');scale=st.radio('Geographic scale',['1 km grid','Intersection','Street segment'],horizontal=True)
    if scale=='1 km grid':
        d=read_table('03','historical_priority_comparison');q=d[(d.split=='test')&(d.target==t)].copy();chart(px.bar(q,x='strategy',y='captured',title='Historical ranking strategies at 25 grid areas per month',labels={'captured':'Subsequent recorded injuries'}));show_table(q,'grid_comparison')
        st.caption('Grid comparisons use the retrospective 2024–2025 period. The original composite strategy did not improve overall injury capture.')
        with st.expander('Capacity and uncertainty sensitivity'):
            u=read_table('06','priority_strategy_uncertainty');u=u[u.target==t].copy();show_table(u,'grid_capacity_uncertainty')
        p=read_table('06','community_priority_profiles').sort_values(t,ascending=False);map_points(p,'center_latitude','center_longitude',t,'grid','grid_map');show_table(p[['grid','review_rank',t,'crashes','fatalities','center_latitude','center_longitude']].head(50),'grid_rank','grid_top50')
    else:
        level='intersection' if scale=='Intersection' else 'street';k=st.select_slider('Locations reviewed per month',options=[5,10,25,50],value=25)
        d=read_table('16','local_historical_priority_comparison');q=d[(d.level==level)&(d.target==t)&(d.capacity==k)];show_table(q,'local_rank')
        if not q.empty:
            r=q.iloc[0];fig=px.bar(x=['Historical injury burden','Collision frequency'],y=[r.historical_injury_capture,r.collision_frequency_capture],labels={'x':'Ranking method','y':'Subsequent injuries captured'},title=f'{scale}: {k} locations per month');chart(fig)
            st.write(f'Mean monthly difference in citywide injury coverage: {100*r.mean_monthly_city_capture_gain:.3f} percentage points (block interval {100*r.lower:.3f} to {100*r.upper:.3f}).')
        st.caption('Local forecasting universe: at most 500 sites per level, selected using 2021–2022 observations. This is not the entire location catalog.')
    st.subheader('Overall finding at equal capacity')
    st.write('At 25 locations per month, injury ranking captured 9,647 injuries versus 9,345 for collision frequency on grids. At matched intersections it captured 489 versus 558, and at street segments 719 versus 830. The refined H1 is supported retrospectively at grid scale but contradicted at the evaluated finer scales. Road-user-specific results may differ.')
    foot('Use the ranking strategy appropriate to the geographic scale rather than transferring a grid-level conclusion to a particular intersection. Captured injuries are not injuries prevented.')
    archive_browser(['03','12','13','16'],'geo')


def location_data(kind):
    if kind=='Intersection':
        return read_table('12','intersection_priority_rankings'), 'site_id','12','intersection_catalog'
    return read_table('13','street_priority_rankings'),'segment_id','13','street_segment_catalog'


def name_locations(d,kind):
    if kind=='Intersection': return d.street_1.fillna('')+' & '+d.street_2.fillna('')
    return d.street.fillna('Unnamed segment')


def location_filters(d,kind,idcol,key,t):
    d=d.copy();d['location_name']=name_locations(d,kind)
    borough=st.selectbox('Borough',['All boroughs']+sorted(d.borough.dropna().unique().tolist()),key=key+'_borough');query=st.text_input('Search street, intersection or location ID',key=key+'_search').strip()
    if borough!='All boroughs':d=d[d.borough==borough]
    if query:d=d[d.location_name.str.contains(query,case=False,regex=False)|d[idcol].astype(str).str.contains(query,case=False,regex=False)]
    return d.sort_values([t,idcol],ascending=[False,True])


def profile(row):
    st.markdown(f"#### {row.location} · {row.borough.title()} · {row.road_user}")
    for c,(l,v) in zip(st.columns(3),[('Recorded injuries (2023–2025)',int(row.injuries_2023_2025)),('Years with injuries',int(row.years_with_injuries)),('All recorded fatalities',int(row.all_fatalities_2023_2025))]):c.metric(l,v)
    st.write(f'**Observed peak:** {row.observed_exact_season}, {row.observed_exact_weekday}, {row.observed_exact_time_window}. Recorded injuries: {row.observed_exact_recorded_injuries:g}; injury collisions: {row.observed_exact_injury_collisions:g}.' if pd.notna(row.observed_exact_recorded_injuries) else 'No observed exact-hour peak available.')
    st.caption(str(row.observed_exact_evidence) if pd.notna(row.observed_exact_evidence) else 'Descriptive observations do not establish future risk.')
    st.write(f'**Supported review window:** {row.season} · {row.weekday} · {row.time_window}')
    st.write('**Evidence:** '+str(row.evidence_level))
    if pd.notna(row.local_factor):st.write(f'Local recorded factor: {row.local_factor} ({row.factor_injury_collisions:g} of {row.local_injury_collision_denominator:g} injury collisions).')
    st.write(f'**Proposed investigation:** {row.recommended_investigation}')
    st.write(f'**Agency:** {row.agency}')
    st.write(f'**Success measure:** {row.success_measure}')
    st.write(f'**Long-term value:** {row.long_term_value}')
    st.caption(str(row.limitation))


def locations():
    heading('Intersection and street explorer','Explore the named locations supported by recorded collision coordinates and official centerline geometry.')
    kind=st.radio('Location type',['Intersection','Street segment'],horizontal=True,key='loc_kind');t=choose_target('loc_target');d,idcol,sec,catalog=location_data(kind);q=location_filters(d,kind,idcol,'loc',t)
    st.write(f'**{len(q):,} matching ranked locations** (2023–2025). Rankings cover matched collisions only.')
    if not q.empty:
        limit=st.select_slider('Map and ranking display limit',[25,50,100,250,500,1000,1500],value=100)
        map_points(q.head(limit),'latitude','longitude',t,'location_name','local_map')
        show_table(q[[idcol,'location_name','borough',t,'crashes','fatalities',t+'_rank','latitude','longitude']].head(limit),'loc_list','ranked_locations')
        choices=q.head(limit).set_index(idcol)['location_name'].to_dict();key=st.selectbox('Inspect a location',list(choices),format_func=lambda x:f'{choices[x]} ({x})');r=q[q[idcol]==key].iloc[0]
        st.subheader(r.location_name);st.caption(f'{key} · {r.borough} · {r.location_status}');st.write(f'Coordinates: {r.latitude:.6f}, {r.longitude:.6f}')
        st.write(f'Injuries: {r.injuries:g}; crashes: {r.crashes:g}; fatalities: {r.fatalities:g}.')
        cat=read_table(sec,catalog);c=cat[cat[idcol]==key];show_table(c,'location_attributes')
        a=read_table('19','intersection_and_street_recommendations');a=a[a.location_id==key]
        for _,rr in a.iterrows():profile(rr)
        if a.empty:st.caption('No separately exported action profile for this location. The absence of a profile does not imply safety.')
    else:st.info('No matching ranked locations. Try a different street or borough.')
    foot('Verify actual site conditions before implementing any traffic control or infrastructure change.')
    archive_browser(['12','13'],'locations')


def temporal():
    heading('Seasonal and hourly analysis','RQ1: Which joint season, weekday and hour patterns warrant local investigation?')
    summ=read_table('14','joint_window_summary');show_table(summ,'joint_summary');st.write('Of 47 development-selected location/road-user windows, 12 met the historical recurrence screen. The seven scheduled sites concern motorists and full-day seasonal reviews. Narrow peaks in individual hours are descriptive, not validated hourly risk periods.')
    kind=st.radio('Location type',['Intersection','Street segment'],horizontal=True,key='time_kind');t=choose_target('time_target',False);idcol='site_id' if kind=='Intersection' else 'segment_id';prefix='intersection' if kind=='Intersection' else 'street';seasonfile='intersection_seasonal_hourly' if kind=='Intersection' else 'segment_seasonal_hourly'
    d=read_table('14',prefix+'_exact_hour_counts');rank,_,_,_=location_data(kind);n=rank[[idcol,'borough']].copy();n['name']=name_locations(rank,kind);avail=n[n[idcol].isin(d[idcol].unique())];q=st.text_input('Search locations with exported exact-hour counts',key='time_search');
    if q:avail=avail[avail.name.str.contains(q,case=False,regex=False)|avail[idcol].str.contains(q,case=False,regex=False)]
    if not avail.empty:
        lookup=avail.set_index(idcol).name.to_dict();site=st.selectbox('Location',list(lookup),format_func=lambda x:f'{lookup[x]} ({x})');season=st.selectbox('Season',['Winter','Spring','Summer','Fall']);h=d[(d[idcol]==site)&(d.season==season)]
        if h.empty:st.info('No exported exact-hour observations in this selection.')
        else:
            mat=h.pivot_table(index='weekday',columns='hour',values=t,aggfunc='sum').reindex(index=range(7),columns=range(24));chart(px.imshow(mat.to_numpy(),x=list(range(24)),y=list(calendar.day_abbr),aspect='auto',color_continuous_scale='Blues',labels={'color':'Recorded injuries','x':'Hour','y':'Weekday'},title=f'{lookup[site]}: {season.lower()} {LABELS[t].lower()} injury observations'));st.caption('Blank cells are absent from the exported table; no missing counts are imputed.')
        g=read_table('14',seasonfile);g=g[(g[idcol]==site)&(g.target==t)&(g.season==season)];st.subheader('Development and retrospective time windows');show_table(g,'local_time','local_time_windows')
        r=read_table('14',prefix+'_replicated_windows');show_table(r[(r[idcol]==site)&(r.target==t)],'local_recurrence')
        peaks=read_table('14','local_observed_peak_windows');show_table(peaks[(peaks.location_id==site)&(peaks.target==t)],'local_peaks')
    else:st.info('No location with exact-hour data matches the search.')
    foot('Use supported broad seasonal windows for scheduling and descriptive narrow peaks to guide further review, not to claim reliable future crash timing.')
    archive_browser(['14'],'temporal')


def diagnostic():
    heading('Diagnostic analytics','RQ2: Which recorded characteristics are associated with road-user injury counts, conditional on reported collisions?')
    st.write('Count outcomes contain many zeros and are overdispersed. The study compared linear and count regression, random forests, histogram gradient boosting and supplementary injury-occurrence classifiers. Training (2021–2022), validation (2023), refitting through 2023 and retrospective testing (2024–2025) preserved chronological order.')
    t=choose_target('diag_target',False);d=read_table('04','diagnostic_model_comparison');q=d[d.target==t];metric=st.selectbox('Diagnostic metric',['MAE','RMSE','R2','Poisson_deviance','WAPE','bias']);chart(px.bar(q,x='model',y=metric,color='stable',title=f'{LABELS[t]} diagnostic model comparison'));show_table(q,'diag_table')
    st.subheader('Adjusted associations replicated across periods');r=read_table('04','replicated_associations');q=r[r.target==t].sort_values('ratio_test');
    if not q.empty:
        fig=go.Figure(go.Scatter(x=q.ratio_test,y=q.term,mode='markers',error_x={'type':'data','array':q.upper_test-q.ratio_test,'arrayminus':q.ratio_test-q.lower_test}));fig.add_vline(x=1,line_dash='dash');fig.update_layout(title='Adjusted expected injury-count ratios (retrospective period)',xaxis_title='Count ratio');chart(fig)
    show_table(q,'rep_assocs','replicated_associations');st.caption('44 adjusted target-term associations passed the citywide replication rule. Count ratios are conditional associations, not causal effects or per-trip injury risks.')
    st.subheader('Local evidence');loc=read_table('15','local_contributing_factors');rep=read_table('15','replicated_local_factors');st.write(f'{len(rep)} local factor rows passed replication. Local factors are unadjusted and are not substitutes for citywide adjusted associations.');show_table(loc[loc.target==t],'local_factors')
    st.subheader('Model and feature selection');u=read_table('04','diagnostic_training_size_sensitivity');chart(px.line(u[u.target==t],x='training_records',y='MAE',color='model',markers=True,title='Training-size sensitivity on development data'));show_table(read_table('04','involvement_ablation').query('target == @t'),'ablation');st.caption('Vehicle identity can proxy road-user involvement. Removing involvement variables tests whether apparent classification performance depends on those proxies.')
    foot('Investigate failure-to-yield, crossing operations, speed and vehicle interactions where local observations justify a review. Do not interpret associations as proven intervention effects.')
    archive_browser(['04','15'],'diag')


def predictive():
    heading('Predictive analytics','RQ3: Can historical features forecast subsequent location-month injury counts better than historical baselines?')
    st.markdown('Forecast inputs are restricted to known calendar variables and preceding collision history. The study compares historical means, rolling means and seasonal baselines with linear/count regression, random forest, boosting, SVR and feedforward networks where applicable. The local universe is selected from 2021–2022; 2023 supports validation, and 2024–2025 is retrospective evaluation.')
    level=st.radio('Scale',['Grid','Intersection','Street segment'],horizontal=True,key='pred_level');t=choose_target('pred_target',False)
    if level=='Grid':
        d=read_table('05','forecast_model_comparison');a=read_table('06','forecast_acceptance');q=d[d.target==t];accept=a[a.target==t];m=read_table('05','monthly_forecasts');chart(px.line(m,x='period',y=[t,t+'_prediction',t+'_baseline'],title='Retrospective monthly totals: observed, model and historical baseline',labels={'value':'Recorded/predicted injuries'}))
        with st.expander('Explore saved grid-month predictions'):
            p=read_table('05','grid_month_test_predictions');show_table(p.head(250),'grid_predictions');original_file(SECTIONS['05']/'grid_month_test_predictions.csv','gridpred_download')
    else:
        v='intersection' if level=='Intersection' else 'street';d=read_table('16','local_forecast_model_comparison');a=read_table('16','local_forecast_acceptance');q=d[(d.level==v)&(d.target==t)];accept=a[(a.level==v)&(a.target==t)]
    chart(px.bar(q,x='model',y='MAE',color='selected',title='Selected and comparison forecasting models: lower MAE is better'));show_table(q,'forecast_models')
    st.subheader('Practical acceptance criteria');show_table(accept,'forecast_acceptance');st.markdown('The acceptance screen considers MAE improvement of at least 5%, paired gain uncertainty, consistency across months, aggregate bias within ±10%, injury capture, reporting-delay robustness and empirical uncertainty coverage (as applicable to each evaluated model). None of the nine conventional forecast outcomes passed every criterion.')
    st.caption('No untouched prospective holdout remains; results are retrospective. Forecasts estimate injury counts for a location-month, not individual collisions.')
    foot('Keep the historical planning reference where model improvements are not established. Use the experimental model laboratory to inspect the saved recurrent models separately.')
    archive_browser(['05','06','16'],'predictive')


def model_lab():
    st.subheader('Experimental inference with the saved recurrent weights')
    st.warning('These two checkpoints failed the full forecasting acceptance screen. Inference is a research demonstration, not a recommended operational forecast. No model is retrained.')
    level=st.radio('Saved checkpoint',['grid','intersection'],format_func=lambda x:'Grid LSTM' if x=='grid' else 'Intersection SimpleRNN',horizontal=True,key='lab_level');meta,w=load_weights(level)
    st.write(f"{meta['architecture']} · {meta['hidden']} hidden units · {meta['sequence_months']} input months · {meta['loss']} loss · trained through {meta['training_end']}. Output scaling and calibration are reproduced from the checkpoint.")
    mode=st.radio('Input source',['Original historical panel','Upload monthly history CSV'],key='lab_mode');history=None;target=None;site=None
    ids=meta['eligible_locations']
    if mode=='Original historical panel':
        try:
            d=read_panel('geographic_monthly' if level=='grid' else 'intersection_monthly');key='grid' if level=='grid' else 'location';d=d[d[key].astype(str).isin(ids)].copy();d[key]=d[key].astype(str)
            options=sorted(d[key].unique());site=st.selectbox('Eligible location',options,key='lab_site');h=d[d[key]==site].sort_values('period');eligible=h.period[(h.period>meta['training_end']) & (h.period<='2025-12')].tolist();target=st.selectbox('Retrospective forecast month',eligible,key='lab_month');history=h[h.period<target][['period']+COUNTS]
            st.caption('Only months preceding the selected target are supplied to the model. The target observation is shown separately for comparison.')
        except Exception as exc:
            st.error('The historical panel could not be loaded in this environment. Use the CSV mode or inspect the original model files.');st.caption(type(exc).__name__)
    else:
        site=st.selectbox('Location represented by the uploaded counts',ids,key='lab_upload_site');st.caption('CSV columns: period (YYYY-MM), pedestrian_injuries, cyclist_injuries, motorist_injuries, crashes. Supply consecutive months for this eligible location, ending immediately before the forecast month. Counts must be already aggregated using the original study definitions. The app does not geocode raw collisions.')
        target=st.text_input('Forecast month (YYYY-MM)',value='2026-11',key='lab_upload_month');f=st.file_uploader('Monthly history CSV',type=['csv'],key='lab_file');st.caption('Uploaded data are processed on the application server in memory and are not added to the repository. Do not upload personal or sensitive information.')
        if f:
            try:
                if f.size>5*1024**2:raise ValueError('Upload must be at most 5 MiB.')
                history=pd.read_csv(f,nrows=10001)
                if len(history)>10000:raise ValueError('Too many rows.')
            except Exception as exc:st.error(str(exc));history=None
    if history is not None:
        st.dataframe(history.tail(meta['sequence_months']),hide_index=True,use_container_width=True)
        if st.button('Run saved model',key='lab_run'):
            try:
                x=sequence(history,target,meta);p=predict(x,meta,w);out=pd.DataFrame({'road_user':[LABELS[y] for y in TARGETS],'experimental_expected_injuries':p})
                if mode=='Original historical panel':
                    actual=h[h.period==target];out['recorded_injuries']=actual[TARGETS].iloc[0].to_numpy() if len(actual) else np.nan
                show_table(out,'lab_result','experimental_inference');st.caption('Fractional values are expected counts, not numbers of known future collisions. No operational prediction interval is supplied by this demonstration.')
            except Exception as exc:st.error(f'Input validation: {exc}')
    with st.expander('Original fitted models and reproducibility'):
        models=sorted((ROOT/'models').rglob('*.joblib'))+sorted((ROOT/'models').rglob('*.pt'))+sorted((ROOT/'models').rglob('*.json'))
        st.write('All 14 original fitted models are included. Conventional joblib files are available for reproducibility but are not executed by this application: their original scikit-learn version (1.9.1) was not verified on the deployment runtime. Load only trusted joblib files in the original compatible environment.')
        p=st.selectbox('Original model or calibration file',models,format_func=lambda x:x.relative_to(ROOT/'models').as_posix());original_file(p,'model_file')
        st.caption('The lightweight recurrent inference adapter uses an exact tensor copy from the original PyTorch checkpoint, without training or modifying the checkpoint.')


def neural():
    heading('Neural network research','Do ordered historical sequences improve monthly injury forecasting?')
    st.markdown('The study first compared three feedforward MLP architectures (32; 64–32; 128–64–32 hidden units), then compared SimpleRNN, LSTM and GRU models using 6, 12 and 24 months where supported. Recurrent experiments evaluated MAE and Poisson losses, validation-based calibration, early stopping and reporting-delay sensitivity. The selected grid model is an LSTM; the intersection model is a SimpleRNN.')
    level=st.radio('Recurrent comparison',['grid','intersection'],horizontal=True,key='nn_level');t=choose_target('nn_target',False);d=read_table('17','neural_network_comparison');q=d[(d.level==level)&(d.target==t)&(d.split=='validation')].copy();q['configuration']=q.architecture+' / '+q.sequence_months.astype(str)+' months';chart(px.bar(q,x='configuration',y='MAE',color='loss',barmode='group',title='Validation MAE across recurrent architectures and loss functions'));show_table(q,'rnn_experiments')
    h=read_table('17','recurrent_training_history');h=h[(h.level==level)&(h.fit=='development')];arch=st.selectbox('Learning curves',sorted(h.architecture.unique()));h=h[h.architecture==arch].copy();h['configuration']=h.sequence_months.astype(str)+' months / '+h.loss;chart(px.line(h,x='epoch',y='validation_loss',color='configuration',markers=True,title=f'{arch}: normalized validation MAE across epochs'));st.caption('Training loss differs by objective; validation loss is normalized MAE. Poisson training loss and MAE should not be directly compared as identical quantities.')
    a=read_table('17','recurrent_acceptance');show_table(a[a.level==level],'rnn_acceptance');st.write('All six recurrent outcome evaluations failed at least one acceptance criterion. In particular the intersection cyclist model reduced MAE by 17.25% but underestimated aggregate injuries by 42.18%.')
    st.subheader('Feedforward MLP training')
    mlp=read_table('07','neural_network_convergence');mlp=mlp[mlp.target==t].reset_index(drop=True)
    if not mlp.empty:
        which=st.selectbox('MLP run',mlp.index.tolist(),format_func=lambda i:f"{mlp.loc[i,'phase']} | {mlp.loc[i,'architecture']} | {mlp.loc[i,'iterations']} iterations")
        row=mlp.loc[which];curve=ast.literal_eval(row.loss_curve);chart(px.line(x=list(range(1,len(curve)+1)),y=curve,labels={'x':'Iteration','y':'Training loss'},title='Original recorded MLP loss curve'))
        show_table(mlp.drop(columns='loss_curve'),'mlp_convergence')
    model_lab();foot('Compare models using the full acceptance screen, not MAE alone. Improved prediction of sparse counts may still underestimate the aggregate burden.')
    archive_browser(['05','07','17'],'nn')


def interventions():
    heading('Real-world intervention outcomes','Were documented NYC street improvements followed by favorable changes relative to matched comparison locations?')
    d=read_table('18','intervention_outcomes');st.markdown('The study screened documented street-improvement locations and dates, used historical pre-intervention counts to match comparison locations, and compared annualized pre-period injury counts with the first eligible post-year. Four distinct project records contributed to the matched comparisons. This is an exploratory observational design, not a causal effectiveness estimate.')
    t=choose_target('intervention_target');q=d[d.target==t].copy();q['project']=q.project_name;fig=px.bar(q,x='project',y=['treated_before_per_year','treated_after','comparison_before_per_year','comparison_after'],barmode='group',title='Annualized before and post-year injury counts at treated and comparison sites',labels={'value':'Recorded injuries'});chart(fig)
    chart(px.bar(q,x='project',y='difference_in_changes',title='Observed change relative to matched comparison locations',labels={'difference_in_changes':'Difference in changes'}));show_table(q,'intervention_out','intervention_comparisons')
    st.write('For total injuries, all four treated locations had fewer injuries afterward, but only two had more favorable changes than their matched comparison locations. The eligible project sample is too small for the prescribed project-level bootstrap intervals. Unavailable intervals are not zero uncertainty.')
    show_table(read_table('18','intervention_effectiveness'),'intervention_effects')
    st.subheader('Documented project catalog');p=read_table('18','documented_project_catalog');search=st.text_input('Search documented project names');p=p[p.project_name.fillna('').str.contains(search,case=False,regex=False)] if search else p;show_table(p,'project_catalog')
    foot('Evaluate new improvements by monitoring recorded injuries at treated and comparable locations over equivalent seasons, accounting for exposure when available and checking for other interventions.')
    archive_browser(['18'],'interventions')


def actions():
    heading('Community safety action plans','RQ2: What specific locations and measures warrant investigation?')
    a=read_table('19','intersection_and_street_recommendations');kind=st.selectbox('Location type',['All','Intersection','Street segment']);road=st.selectbox('Road user',['All']+sorted(a.road_user.unique()));borough=st.selectbox('Borough',['All']+sorted(a.borough.unique()),key='action_borough');evidence=st.selectbox('Evidence',['All']+sorted(a.evidence_level.unique()));search=st.text_input('Search location or proposed action',key='action_search');q=a.copy()
    if kind!='All':q=q[q.location_type==('site_id' if kind=='Intersection' else 'segment_id')]
    if road!='All':q=q[q.road_user==road]
    if borough!='All':q=q[q.borough==borough]
    if evidence!='All':q=q[q.evidence_level==evidence]
    if search:q=q[q.location.str.contains(search,case=False,regex=False)|q.recommended_investigation.str.contains(search,case=False,regex=False)]
    q=q.sort_values('injuries_2023_2025',ascending=False);st.write(f'{len(q)} of {len(a)} exported profiles meet the filters.');show_table(q[['location','borough','road_user','injuries_2023_2025','season','time_window','evidence_level','recommended_investigation']],'action_list');st.download_button('Download filtered complete profiles',q.to_csv(index=False),'safety_profiles.csv','text/csv')
    if not q.empty:
        map_points(q,'latitude','longitude','injuries_2023_2025','location','action_map');k=st.selectbox('Inspect action profile',q.index.tolist(),format_func=lambda x:f'{q.loc[x,"location"]} | {q.loc[x,"road_user"]}');profile(q.loc[k])
    foot('Use the proposed action, named agency and measurable outcome as a starting point for field review. No local contributing-factor association passed replication; local action recommendations are descriptive, not proven solutions.')
    archive_browser(['19'],'actions')


def allocation():
    heading('Resource allocation and scheduling','How should limited safety investigation capacity be distributed across road-user groups?')
    d=read_table('06','allocation_tradeoffs');strategy=st.selectbox('Grid resource allocation strategy',d.strategy.tolist(),index=d.strategy.tolist().index('Vulnerable road users'));q=d[d.strategy==strategy].iloc[0];c=st.columns(4)
    for col,t in zip(c,OUTCOMES):col.metric(LABELS[t],f'{100*q[t]:.2f}%')
    a=d.melt(id_vars=['strategy'],value_vars=OUTCOMES,var_name='target',value_name='coverage');a['coverage']*=100;chart(px.bar(a,x='strategy',y='coverage',color='target',barmode='group',title='Nine grid allocation strategies trade off road-user injury coverage',labels={'coverage':'Citywide historical injury coverage (%)'}));st.caption('Retrospective results at 25 grid areas/month. The vulnerable-road-user strategy captured 17.01% of cyclist injuries versus 13.49% for overall injury prioritization, with lower overall coverage.')
    files={'Overall':'overall_priorities','Balanced':'balanced_priorities','Vulnerable road users':'vulnerable_road_users_priorities','Pedestrian only':'pedestrian_only_priorities','Cyclist only':'cyclist_only_priorities','Motorist only':'motorist_only_priorities','Pedestrian emphasis':'pedestrian_emphasis_priorities','Cyclist emphasis':'cyclist_emphasis_priorities','Motorist emphasis':'motorist_emphasis_priorities'}
    p=read_table('06',files[strategy]);map_points(p,'center_latitude','center_longitude','injuries','grid','allocation_map');show_table(p,'planning_grid','planning_grids');st.caption('Planning profiles use the January 2026 scenario (history through December 2025).')
    st.subheader('Grid safety review profiles')
    grid_profiles=read_table('06','community_safety_profiles');grid_id=st.selectbox('Grid safety review location',grid_profiles.grid.tolist(),key='grid_review_id');show_table(grid_profiles[grid_profiles.grid==grid_id],'grid_profile');rec=read_table('06','safety_review_recommendations');show_table(rec[rec.grid==grid_id],'grid_recommendation','grid_safety_recommendations')
    st.subheader('Local capacity comparison');t=choose_target('capacity_target',False);v=st.radio('Local level',['intersection','street'],horizontal=True,key='capacity_level');z=read_table('16','local_resource_capture');z=z[(z.level==v)&(z.target==t)];chart(px.line(z,x='capacity',y='captured',color='strategy',markers=True,title='Recorded injury capture by monthly investigation capacity'))
    st.subheader('Supported seasonal schedule');s=read_table('19','annual_safety_schedule');season=st.selectbox('Season',['All','Winter','Spring','Summer','Fall'],key='schedule');show_table(s if season=='All' else s[s.season==season],'schedule','seasonal_investigation_schedule');st.caption('Seven supported entries; all concern motorists and full-day seasonal review periods. No additional narrow schedules are inferred.')
    foot('Choose the allocation objective transparently. Use the schedule as investigation guidance, not as a forecast of individual events or an estimate of injuries prevented.')
    archive_browser(['06','16','19'],'allocation')


def conclusions():
    heading('Conclusions, validation and downloads','What is supported by the research, and how can the analysis be reproduced and evaluated?')
    st.markdown((SECTIONS['10']/'results_interpretation.md').read_text(encoding='utf-8'))
    st.subheader('Refined hypothesis decisions');show_table(read_table('10','refined_hypothesis_results'),'hypotheses');st.caption('The original grid-composite hypothesis and refined scale-specific hypothesis are distinct. Original decisions remain available in the research tables.')
    st.subheader('Verification and analytical decisions');d=read_table('07','verification_checks');st.metric('Recorded checks passed',f'{int(d.passed.sum())}/{len(d)}');show_table(d,'checks');show_table(read_table('10','adaptive_feedback'),'feedback');show_table(read_table('10','justification_analysis'),'justification')
    st.subheader('Limitations');st.markdown('Police-reported collisions omit unreported events; reporting practices changed over time. Intersection and segment matching covers 36.3% and 13.4% of 2021–2025 records respectively and can overlap. Exposure, historical geometry and complete intervention histories are unavailable. Recorded peaks are not necessarily recurring risk. Observational comparisons and adjusted associations do not prove causation. No untouched prospective evaluation remains. Captured injuries are not injuries prevented.')
    st.subheader('Research artifacts');m=release();st.write(f"Research run {m['run_id']}. The release manifest records the SHA-256 hashes and source paths for {len(m['source_files'])} copied original artifacts.");original_file(ROOT/'release_manifest.json','release_manifest');original_file(DATA/'manifest.json','original_manifest')
    if st.button('Verify copied artifact checksums',key='integrity'):
        with st.spinner('Verifying original research artifacts'):
            bad=[x['file'] for x in m['source_files'] if not (ROOT/x['file']).is_file() or hashlib.sha256((ROOT/x['file']).read_bytes()).hexdigest()!=x['sha256']]
        if bad:st.error('Missing or changed artifacts: '+', '.join(bad))
        else:st.success(f"All {len(m['source_files'])} original artifacts match the release manifest.")
    st.subheader('Original aggregate panels and saved models');files=sorted((DATA/'panels').glob('*.parquet'))+sorted((ROOT/'models').rglob('*.joblib'))+sorted((ROOT/'models').rglob('*.pt'))+sorted((ROOT/'models').rglob('*.json'));p=st.selectbox('File',files,format_func=lambda x:x.relative_to(ROOT).as_posix());original_file(p,'conclusions_download');st.caption('The raw collision CSV, collision-level assignments and local machine metadata are not distributed by this application. See the original public dataset and source descriptions on the Data Sources page.')
    archive_browser(['07','09','10'],'conclusion')
    artifact_library()


def artifact_library():
    st.subheader('Complete public research artifact library')
    st.markdown('Browse the original aggregate research outputs, publication figures, monthly panels, model files and provenance records from this single research run. The table includes every original artifact distributed with the application. The files themselves remain unchanged; previews are for inspection only.')
    manifest=release()
    entries=pd.DataFrame(manifest['source_files'])
    entries['category']=entries.file.map(lambda f: f.split('/')[1].replace('_',' ') if f.startswith('data/') and len(f.split('/'))>2 else f.split('/')[0])
    entries['format']=entries.file.map(lambda f: f.rsplit('.',1)[-1].upper())
    categories=['All']+sorted(entries.category.unique().tolist())
    category=st.selectbox('Research artifact category',categories,key='artifact_category')
    formats=['All']+sorted(entries.format.unique().tolist())
    fmt=st.selectbox('File format',formats,key='artifact_format')
    query=st.text_input('Search original file names or source paths',key='artifact_query').strip()
    q=entries
    if category!='All':q=q[q.category==category]
    if fmt!='All':q=q[q.format==fmt]
    if query:q=q[q.file.str.contains(query,case=False,regex=False)|q.source.str.contains(query,case=False,regex=False)]
    st.caption(f'{len(q):,} of {len(entries):,} original artifacts')
    show_table(q[['file','format','bytes','sha256']],'artifact_index',download='artifact_inventory')
    if not q.empty:
        selected=st.selectbox('Inspect or download an original artifact',q.file.tolist(),key='artifact_selected')
        path=ROOT/selected
        st.caption('Original source: '+str(q.loc[q.file==selected,'source'].iloc[0]))
        suffix=path.suffix.lower()
        if suffix=='.csv':
            show_table(pd.read_csv(path,nrows=200),'artifact_preview')
            st.caption('First 200 rows at most; the download below contains the complete original file.')
        elif suffix=='.png':
            st.image(str(path),use_container_width=True)
        elif suffix=='.md':
            st.markdown(path.read_text(encoding='utf-8'))
        elif suffix=='.json':
            st.code(path.read_text(encoding='utf-8'),language='json')
        elif suffix=='.pdf':
            st.caption('Original report-quality PDF figure. Download to view or print.')
        elif suffix=='.parquet':
            st.caption('Original aggregate analytical panel. Download for reproducibility; it is not a raw collision-level export.')
        else:
            st.caption('Original fitted model artifact. Only load trusted files in a compatible environment. Forecasts are experimental.')
        original_file(path,'artifact_original')
    st.markdown('**Public scope:** The library excludes the raw source CSV, cleaned collision-level records, collision assignments, individual discrepancy and unstable-prediction examples, free-text vehicle category audit and original machine-specific configuration files. The complete research archives remain separate. The public settings view preserves the analytical parameters without publishing the local input path.')
