import calendar
import json
import streamlit as st
import pandas as pd
import plotly.express as px
from dashboard import (load, metadata, priorities, chart, time_chart, heatmap, map_figure,
                       association_chart, forecast_chart, allocation_chart, neural_curve,
                       TARGETS, OUTCOMES, LABELS, DATA)

st.set_page_config(page_title='NYC Traffic Safety | Decision Support',page_icon='🚦',layout='wide')
load=st.cache_data(show_spinner=False)(load)
meta=metadata()


def plot(fig):
    st.plotly_chart(fig,use_container_width=True)


def table(d):
    st.dataframe(d,hide_index=True,use_container_width=True)


def download(d,key):
    st.download_button('Download this table (CSV)',d.to_csv(index=False).encode('utf-8'),file_name=f'{key}.csv',mime='text/csv',key=key)


def pct(v): return f'{v:.2%}'


def outcome(key,all_users=False):
    options=OUTCOMES if all_users else TARGETS
    return options[st.selectbox('Road-user outcome',list(options),key=key)]


def finding(message): st.info(message)


def original_figures(*names):
    with st.expander('Original notebook figures (unchanged)'):
        for name in names:
            path=DATA / (name+'.png')
            st.image(str(path),caption=name.replace('_',' ').capitalize())


def community(message):
    st.markdown('**How this can help the community:** '+message)



def overview():
    st.title('NYC Traffic Safety Decision Support')
    st.markdown('**Where should limited safety investigation resources go, and what should those investigations examine?**')
    st.write('This dashboard translates an analysis of official NYPD collision reports into geographic priorities, road-user-specific findings and evidence-based resource-allocation alternatives. Use the navigation on the left to explore the three research questions.')
    cols=st.columns(4)
    for c,(label,value) in zip(cols,[('Original collision records',f"{meta['rows']:,}"),('Eligible 1 km grids',f"{len(load('community_priority_profiles')):,}"),('Replicated associations',len(load('replicated_associations'))),('Safety review recommendations',len(load('safety_review_recommendations')))]): c.metric(label,value)
    st.subheader('Start here: what are we trying to solve?')
    st.write('A city cannot investigate every road at once. A high number of reported crashes is not necessarily the same as a high number of people harmed. We ask whether the same limited investigation budget can be directed toward locations with more recorded injuries, and whether the evidence can guide the type and timing of those investigations.')
    st.markdown('**Data → patterns → geographic priorities → associated factors → forecasts → resource decisions.** The research notebook audited the raw data, compared alternative methods on later observations, and retained the approaches that performed best against the stated criteria. This app presents the existing results; it does not recalculate or retrain the study.')
    st.subheader('Three research questions — three answers')
    a=load('matched_priority_comparison').query("target == 'injuries' and split == 'test'").set_index('strategy')
    st.markdown(f"**1. Where?** Prioritize high historical injury burdens. With 25 areas per month, injury ranking captured {a.loc['Injury burden','captured']:,.0f} subsequent injuries versus {a.loc['Collision frequency','captured']:,.0f} for collision frequency. The composite hypothesis was not supported.\n\n**2. What factors?** 44 adjusted associations replicated. Failure to yield, time of day, unsafe speed and truck/yield interactions provide directions for road-user-specific investigations. H2 received support.\n\n**3. Can ML improve forecasts?** None of the three selected models passed every acceptance criterion. Historical methods remain the preferred planning foundation. H3 was not supported.")
    finding('Coverage means recorded injuries occurring in selected locations, not injuries prevented. This is retrospective research, not a live risk or emergency monitoring service.')
    st.subheader('What is in the data?')
    st.write('Each original row is a police-reported collision, with date, time, location, up to five vehicle types and reported contributing factors, and counts of people injured or killed. The three primary outcomes are pedestrian, cyclist and motorist injuries. Fatalities are retained as supporting information, not optimized separately.')
    st.subheader('Historical trends')
    d=load('annual_outcomes'); plot(time_chart(d,'year',list(TARGETS.values()),'Recorded injuries'))
    plot(time_chart(d,'year',['total_fatalities'],'Recorded fatalities'))
    st.caption('Complete calendar years, 2013–2025. Fatalities are supporting outcomes; they are not the primary prediction or allocation targets.')
    community('Use the geographic and diagnostic findings to guide investigations, then compare allocation options to match local priorities. Start with the descriptive page and continue through the research questions, or go directly to Resource allocation.')
    st.markdown('[Official NYPD collision dataset]('+meta['url']+') · Snapshot: November 24, 2026 · Records through November 21, 2026.')


def descriptive():
    st.title('Descriptive analytics')
    st.write('Explore when reported injuries occur and why the analysis separates pedestrians, cyclists and motorists. Counts do not measure risk per trip.')
    st.markdown('**How we got these results.** Group the original eligible records by calendar month, weekday and hour; count recorded injuries separately for each road-user group. The monthly daily average accounts for the number of calendar days. Complete years are used to avoid comparing partial years with full years.')
    target=outcome('desc')
    d=load('monthly_daily_injuries'); d['Month']=d.month.map(lambda n:calendar.month_abbr[n]); peak=d.loc[d[target].idxmax()]
    finding(f'For {LABELS[target].lower()}, {calendar.month_name[int(peak.month)]} has the highest average daily recorded injury count ({peak[target]:.2f}) in 2021–2025.')
    plot(chart(px.bar(d,x='Month',y=target,labels={target:'Average daily injuries'})))
    st.subheader('Weekday and hour')
    plot(heatmap(target));st.caption('Recent-period recorded injuries by day and hour; not exposure-adjusted rates.')
    st.subheader('Injury count distribution')
    table(load('target_distributions'));st.write('Many recorded collisions have zero injuries for a particular road user. Count regression and supplementary binary classification address different aspects of these distributions.')
    community('Use the observed peak periods to plan field assessments of crossing conditions, cycling facilities and vehicle operations. These are recorded counts, not proof that a particular hour is more dangerous for an individual trip.')
    original_figures('seasonal_injuries',target+'_weekday_hour',target+'_distribution')
    with st.expander('Borough summaries and street-pair candidates'):
        table(load('borough_outcomes')); pairs=load('recorded_street_pair_candidates'); st.write('No street-pair candidates met the notebook’s screening criteria.' if pairs.empty else 'Screened street-pair candidates'); table(pairs) if not pairs.empty else None; st.caption('Reported street pairs are proxies, not verified intersections.')


def geography():
    st.title('RQ1 · Geographic priorities')
    st.write('Identify areas for safety investigation using historical recorded injuries rather than raw collision frequency. Grid centers are approximate locations, not verified crash sites or official neighborhoods.')
    st.markdown('**How we got these results.** Convert coordinates to a metric projection, assign fixed 1 km × 1 km cells, and retain 721 eligible areas based on historical collision activity. Compare rankings based on historical injuries, recent injuries, crash frequency, growth and a composite score. Each month, select the same number of areas using only earlier records and count the injuries recorded there in the subsequent month.')
    target=outcome('geo',True)
    mode=st.radio('Map view',['All eligible areas','January 2026 priority list'],horizontal=True)
    d=load('community_priority_profiles') if mode=='All eligible areas' else priorities('Validated historical')
    basemap=st.toggle('Show street basemap (internet required)',value=True,key='geo_map')
    plot(map_figure(d,target,basemap));st.caption('Color and size show 2023–2025 recorded mapped burden. The January 2026 list was ranked using history through December 2025, not current conditions.')
    st.subheader('Historical prioritization performance')
    h=load('historical_priority_comparison').query("split=='test' and target==@target").sort_values('captured',ascending=False)
    plot(chart(px.bar(h,x='strategy',y='captured',text_auto=',.0f',labels={'captured':'Subsequent injuries captured','strategy':'Ranking strategy'})))
    st.caption('2024–2025 retrospective evaluation, 25 areas/month; historical strategy chosen on 2023 validation.')
    u=load('priority_strategy_uncertainty').query('target==@target and capacity==25').copy(); u[['mean_monthly_capture_gain','lower','upper']]*=100
    with st.expander('Uncertainty and robustness'):
        st.write('Monthly block-bootstrap estimates of coverage gain versus collision frequency (percentage points).')
        table(u);table(load('grid_sensitivity'));table(load('injury_discrepancy_sensitivity'))
    spatial=load('spatial_dependence').iloc[0];st.write(f"Moran's I = {spatial.Moran_I:.3f}, permutation p = {spatial.upper_tail_permutation_p:.3f}: recorded injuries cluster geographically.")
    finding('H1 was not supported: the composite trend/persistence approach did not improve on collision frequency. The simpler historical injury ranking performed better.')
    totals=load('historical_priority_comparison').query("split=='test' and target=='injuries'").set_index('strategy')
    st.write(f"At capacity 25, the historical injury ranking identified areas with {totals.loc['Injury burden','captured']:,.0f} subsequent injuries versus {totals.loc['Collision frequency','captured']:,.0f} for collision frequency — a difference of {totals.loc['Injury burden','captured']-totals.loc['Collision frequency','captured']:,.0f}. This is observed coverage, not an estimate of prevented injuries.")
    community('Prioritize locations with persistent injury burdens rather than simply targeting the busiest reported crash locations. Use the map and local profiles as starting points for site-specific review; uncertainty and incomplete mapping remain relevant.')
    original_figures('geographic_injury_burden','geographic_trend_map','historical_priority_capture')
    st.subheader('Priority areas')
    p=priorities('Validated historical'); cols=['rank','grid','most_recorded_borough','most_recorded_on_street','injuries','fatalities','years_in_top_k','persistent_high_burden']
    table(p[cols]);download(p,'historical_priority_list')


def diagnostic():
    st.title('RQ2 · Diagnostic analytics')
    st.write('These models explain differences in injury counts among recorded collisions, conditional on a collision occurring. They do not predict the occurrence of an accident or identify causal effects.')
    st.markdown('**How we got these results.** Fit count regressions and machine-learning models on earlier collisions. Compare groups of predictors — time, location, vehicle characteristics, reported factors and interactions — on matched validation rows. Check whether adjusted associations persist in later records, after controlling for the included variables and screening for multiple comparisons. Compare predictive errors and remove involvement proxies to understand what the models are learning.')
    target=outcome('diag');d=load('replicated_associations').query('target==@target')
    st.metric('Replicated adjusted associations for this outcome',len(d))
    st.subheader('Adjusted associations with uncertainty')
    plot(association_chart(target));st.caption('Point = replicated expected-count ratio in 2024–2025; bars = 95% confidence intervals. Ratio 1 is the reference. Ratios are conditional on other model variables; values are not risks per trip.')
    table(d[['term','ratio_dev','ratio_test','lower_test','upper_test','q_test']]);download(d,'replicated_associations')
    interpretations={
        'pedestrian_injuries':'Reported failure to yield is associated with about three times the expected pedestrian injury count; afternoon collisions have about twice the expected count relative to overnight collisions.',
        'cyclist_injuries':'Only two adjusted main-effect associations passed the replication screen. The truck/yield interaction is supported, but the cyclist count model remains weak.',
        'motorist_injuries':'Reported unsafe speed is associated with about 1.73 times the expected motorist injury count.'}
    finding(interpretations[target])
    st.subheader('Vehicle and contributing-factor interactions')
    table(load('supported_exploratory_interactions').query('target==@target'));st.caption('Ratio of count ratios tests whether the joint association differs from multiplicative main effects. Truck/yield interaction replicated for pedestrians and cyclists, not motorists.')
    st.subheader('Diagnostic model comparison')
    m=load('diagnostic_model_comparison').query('target==@target'); plot(chart(px.bar(m,x='model',y='MAE',color='stable',hover_data=['R2','selected_on_validation'],labels={'MAE':'Test MAE (injuries/collision)'})));table(m[['model','selected_on_validation','stable','MAE','R2']])
    st.caption('Initial training 2021–2022; validation 2023; refit through 2023; test 2024–2025. Random Forest was selected for all three count outcomes.')
    imp=load('diagnostic_group_importance').query('target==@target');plot(chart(px.bar(imp,x='deviance_increase',y='group',orientation='h',error_x='sd',labels={'deviance_increase':'Increase in deviance after permutation','group':'Feature group'})))
    st.caption('Permutation importance asks how much prediction error increases when a group of predictors is disrupted. It measures predictive reliance, not causal importance.')
    st.subheader('Road-user involvement ablation')
    ab=load('involvement_ablation').query("target==@target and task=='binary'");plot(chart(px.bar(ab,x='features',y='AUC',text_auto='.3f',labels={'AUC':'ROC-AUC','features':'Feature set'})))
    st.write('Removing direct involvement proxies tests whether apparent predictive performance depends on already knowing the type of road user involved.')
    with st.expander('Training size and feature selection'):
        s=load('diagnostic_training_size_sensitivity').query('target==@target');plot(chart(px.line(s,x='training_records',y='MAE',color='model',markers=True)));table(load('diagnostic_feature_comparison').query('target==@target'))
    finding('H2 received support: 44 main-effect associations replicated across periods. These provide evidence for targeted investigations, not proof of causality.')
    community({'pedestrian_injuries':'Review pedestrian crossings, signals, yielding and vehicle turning movements at locations with substantial pedestrian injury burdens.','cyclist_injuries':'Investigate cycling facilities and truck/vehicle turning conflicts at locations with recorded cyclist injuries.','motorist_injuries':'Investigate speed management and recurring collision circumstances at high-burden locations.'}[target])
    original_figures('adjusted_associations','diagnostic_comparison','diagnostic_importance','diagnostic_training_size_sensitivity')


def predictive():
    st.title('RQ3 · Predictive analytics')
    st.write('Forecasts estimate the next month’s mapped injury count in each eligible 1 km grid using preceding months only. They are not predictions of individual crashes or live forecasts.')
    st.markdown('**How we got these results.** Aggregate collisions by grid and month, construct lagged counts (1, 3, 6 and 12 months), rolling summaries, trends and neighboring-area history, then test models on later months. Train through 2022, select configurations on 2023 validation data, refit through 2023 and evaluate on 2024–2025. January–October 2026 is an additional retrospective evaluation. Historical baselines include the previous month, historical mean, rolling means and the same month last year.')
    target=outcome('forecast');r=load('forecast_acceptance').query('target==@target').iloc[0]
    cols=st.columns(4);cols[0].metric('Selected model',r.model);cols[1].metric('Model MAE',f'{r.model_MAE:.3f}');cols[2].metric('MAE skill',pct(r.skill));cols[3].metric('Aggregate bias',pct(r.aggregate_bias))
    st.warning('Not accepted for community prioritization. No selected model met all practical acceptance criteria.')
    st.subheader('Observed versus forecast injury counts');plot(forecast_chart(target));st.caption('Monthly totals across eligible grids, 2024–2025. Evaluation is retrospective; past actual counts are used as lagged inputs.')
    d=load('forecast_model_comparison').query('target==@target');plot(chart(px.bar(d,x='model',y='MAE',color='baseline',hover_data=['selected','stable'],labels={'MAE':'Test MAE (injuries/grid-month)','baseline':'Historical baseline'})));table(d[['model','selected','baseline','MAE','R2','bias','stable']])
    st.write(f"For {LABELS[target].lower()}, the selected model's average absolute error is {r.model_MAE:.4f} injuries per grid-month, versus {r.baseline_MAE:.4f} for the {r.baseline.lower()} baseline. {'It improves MAE, but fails the overall acceptance criteria.' if r.skill>0 else 'It does not improve MAE over the baseline.'}")
    st.subheader('Acceptance criteria and uncertainty')
    st.write('Required at least 5% MAE skill, positive paired improvement with uncertainty, consistency across months, aggregate bias within ±10%, adequate interval coverage, improved injury capture and reporting-delay robustness. The table reports the original notebook’s acceptance results.')
    table(pd.DataFrame({'Measure':r.index,'Value': [str(v) for v in r.values]}));st.caption('Skill = 1 − model MAE / historical baseline MAE. Negative skill is worse. Negative bias is underprediction.')
    with st.expander('Additional evaluation and delay sensitivity'):
        table(load('confirmation_2026').query('target==@target'));table(load('two_month_delay_sensitivity').query('target==@target'))
    st.subheader('Neural network experiments')
    st.write('Three feedforward MLP architectures: 32; 64 → 32; 128 → 64 → 32 hidden neurons. These are not recurrent neural networks. All 21 recorded MLP fits converged; none was selected as the preferred forecast.')
    n=load('neural_network_convergence').query('target==@target').reset_index(drop=True); i=st.selectbox('Recorded training run',list(range(len(n))),format_func=lambda j:f"{j+1}: {n.iloc[j].phase} · {n.iloc[j].architecture}");plot(neural_curve(target,i));st.caption('Actual recorded training loss, not a validation loss curve.')
    original_figures('neural_network_architectures','forecast_tuning_curves','forecast_model_comparison','monthly_actual_predicted','forecast_residuals')
    finding('H3 did not meet the acceptance criteria. The historical baselines remain preferable for this decision-support application.')
    community('Avoid allocating investigation resources using models that have not demonstrated a reliable advantage. Use historical injury priorities for planning while developing better forecasts.')
    st.subheader('Future research: recurrent neural networks')
    st.write('We want to investigate SimpleRNN, LSTM and GRU models. Collision histories are chronological; recurrent models can learn from ordered monthly sequences rather than relying solely on manually engineered lag and rolling summaries. LSTM and GRU gates may help retain longer-term information and seasonal patterns. This is a research hypothesis, not a demonstrated improvement: sparse injury counts, reporting changes and limited history per grid may still favor simpler baselines.')
    st.write('A future experiment would compare recurrent models with the existing feedforward models and historical baselines on matched geographic-month observations, using chronological development, validation and genuinely new evaluation periods where available. Compare MAE, aggregate bias, uncertainty, delayed reporting and injury capture before recommending a replacement. No RNN has been trained or evaluated in the present study.')
    with st.expander('Can the saved models make future predictions?'):
        st.write('Yes, the source archive contains the fitted SVR models for pedestrians and cyclists, the fitted boosting model for motorists, and calibration factors. Training is not required for every inference. With a compatible Python/scikit-learn environment and correctly constructed recent historical features, one-month-ahead inference can reuse the fitted models. Runtime has not been benchmarked here.')
        st.write('A forecast for a new month requires updated, validated collision history, the same grid and feature definitions, the original calibration and prediction-stability handling, and the reporting-delay assumptions. Multi-year forecasting without updated observations is a different, unvalidated task. Merely choosing a future year would not supply the required inputs.')
        st.write('This public dashboard deliberately does not load serialized models or generate new predictions because none passed all acceptance criteria. The fitted files remain in the original research archive under 08_Trained_Models; keep those files for later local experiments. Only their inventory and calibration factors are included here.')
        table(pd.DataFrame([m for m in meta['model_artifacts_in_source'] if m['file'].startswith('forecast_')])[['file','bytes']])
        st.json(json.loads((DATA/'forecast_calibration_factors.json').read_text()))
        st.caption('Original training software: scikit-learn '+meta['sklearn']+'. Loading joblib artifacts requires a trusted source and a compatible environment; do not load arbitrary uploaded model files.')


def allocation():
    st.title('Community resource allocation')
    st.write('Select among the nine evaluated strategies. Each allocates 25 distinct locations per month. The historical evaluation quantifies coverage trade-offs; the fixed January 2026 list shows how a chosen strategy would translate into specific investigations.')
    st.markdown('**How we got these results.** Rank areas by historical injury burden for each road-user group. Allocate the same 25 unique areas under each policy, deduplicating overlapping selections. Compare how many later recorded injuries fall in those locations during 2024–2025. The January 2026 planning list uses information through December 2025 and is distinct from the retrospective evaluation.')
    a=load('allocation_tradeoffs').set_index('strategy'); strategy=st.selectbox('Allocation objective',list(meta['allocation_scenarios']),index=5); r=a.loc[strategy]; base=a.loc['Overall']
    quotas=meta['allocation_scenarios'][strategy];st.caption('Overall injury ranking' if strategy=='Overall' else f'Nominal allocation: {quotas[0]} pedestrian / {quotas[1]} cyclist / {quotas[2]} motorist slots, deduplicated.')
    cols=st.columns(4)
    for c,(label,k) in zip(cols,OUTCOMES.items()): c.metric(label,pct(r[k]),f'{(r[k]-base[k])*100:+.2f} pp vs overall')
    st.write(f"Compared with the overall strategy, this strategy changes cyclist coverage by {(r['cyclist_injuries']-base['cyclist_injuries'])*100:+.2f} percentage points and overall coverage by {(r['injuries']-base['injuries'])*100:+.2f} percentage points. Select another objective to see the trade-off under the same capacity.")
    plot(allocation_chart(strategy));st.caption('Citywide denominator includes unmapped injuries. Coverage is the share of subsequent injuries occurring in selected grids, not intervention effects.')
    p=priorities(strategy);plot(map_figure(p,'injuries',st.toggle('Show street basemap',value=True,key='alloc_map')))
    st.caption('January 2026 planning list based on history through December 2025; circle size/color reflects 2023–2025 injury burden, not rank.')
    cols=['rank','grid','most_recorded_borough','most_recorded_on_street','injuries','fatalities'];table(p[cols]);download(p,'allocation_priorities')
    st.subheader('Local safety investigation profile')
    grid=st.selectbox('Select a priority grid',p.grid.tolist(),format_func=lambda g:f"{g} · {p.set_index('grid').loc[g,'most_recorded_on_street']}")
    row=p.set_index('grid').loc[grid]; cs=st.columns(4)
    for c,(label,k) in zip(cs,[*TARGETS.items(),('Fatalities (all groups)','fatalities')]): c.metric(label,f'{row[k]:,.0f}')
    st.caption('Recorded counts in the grid, 2023–2025. Street is the most frequently recorded on-street name, not the exact location of every collision.')
    rec=load('safety_review_recommendations').query('grid==@grid');table(rec[['road_user','peak_hour','local_evidence','review_priority','limitation']]);download(rec,'local_safety_recommendations')
    community('Choose a strategy that reflects local priorities, then use the listed streets, peak hours and recorded factors to plan site reviews. Recommendations are investigation prompts, not claims that an intervention will prevent a specified number of injuries.')
    st.subheader('Resource capacity sensitivity')
    target=outcome('capacity',True); u=load('priority_strategy_uncertainty').query('target==@target').copy();u.mean_monthly_capture_gain*=100
    plot(chart(px.line(u,x='capacity',y='mean_monthly_capture_gain',color='strategy',markers=True,labels={'capacity':'Areas per month','mean_monthly_capture_gain':'Mean gain vs collision ranking (percentage points)'})));st.caption('Historical ranking sensitivity at 5, 10, 25 and 50 areas. The nine road-user allocation scenarios above were evaluated at capacity 25 only.')
    original_figures('balanced_allocations','resource_capacity_comparison','community_priority_map')


def methodology():
    st.title('Methodology, data veracity and limitations')
    st.write('The original 29-column CSV was downloaded before notebook execution; all cleaning, preparation and model evaluation occurred within the research notebook. This application only reads its exported aggregate results.')
    st.markdown('**Dependent variables:** pedestrian, cyclist and motorist injuries per collision (diagnosis) or per grid-month (forecast). **Independent variables:** location, time, vehicle categories, reported factors and interactions; for forecasts, historical lags, rolling statistics, trends, neighboring areas and composition. **Supporting measures:** fatalities, total injuries and collision counts.')
    st.markdown('**Data preparation:** verify source identity and unique IDs; parse dates and coordinates; check nonnegative integer injury/fatality counts; standardize vehicle and factor categories; preserve discrepancies rather than silently repair them; retain original records and screen eligibility separately for each analysis.')
    st.subheader('Data quality and reporting changes')
    st.write(f"{meta['injury_discrepancies']:,} injury discrepancies and {meta['fatality_discrepancies']:,} fatality discrepancies; original values preserved. The 2020 reporting change coincided with the pandemic; comparisons cannot isolate their effects.")
    d=load('reporting_regimes');plot(time_chart(d,'year',['crashes'],'Reported crashes'));plot(time_chart(d,'year',['injuries'],'Reported injuries'))
    table(load('raw_schema_missingness'));table(load('analysis_eligibility'))
    st.subheader('Mapped share of recorded injuries'); q=load('geographic_missingness_by_outcome').query("outcome != 'total_injuries'"); plot(chart(px.line(q,x='year',y='mapped_injury_burden_pct',color='outcome',markers=True,labels={'mapped_injury_burden_pct':'Mapped injury burden (%)','outcome':'Road user'}))); st.caption('Missing coordinates limit spatial coverage even when injury outcomes are known.');
    st.write('Reported collisions fell much faster than reported injuries between 2019 and 2025. The study therefore emphasizes injury burden and recent comparable periods, rather than equating fewer reports with safer roads.')
    st.subheader('Verification and adaptive feedback');v=load('verification_checks');st.metric('Passed verification checks',f'{v.passed.sum()}/{len(v)}');table(v[['check','passed']]);table(load('hypothesis_results'));table(load('adaptive_feedback'));table(load('justification_analysis'))
    st.subheader('Limits of interpretation')
    st.write('Police-reported collisions only; incomplete geographic information; changing reporting practices; no travel-exposure denominator or intervention-effectiveness data. Grid centers are approximate. The 2024–2026 periods were previously inspected; evaluation is retrospective, not an untouched prospective test. Fatalities are retained as supporting measures, not modeled as primary outcomes. The application cannot establish causation or quantify injuries prevented.')
    with st.expander('How to read the statistics'):
        st.markdown('**MAE:** average absolute error, lower is better. **ROC-AUC:** ranking discrimination for binary outcomes; 0.5 is chance-level discrimination. **R²:** improvement relative to mean prediction. **Expected-count ratio:** multiplicative association holding included variables fixed. **Moran’s I:** spatial autocorrelation. **FDR-adjusted q-value:** multiple-testing adjustment. **Bootstrap interval:** uncertainty from resampling months. **Bias:** systematic over- or underprediction. **Percentage points (pp):** difference between percentages.')
    original_figures('reporting_changes','mapped_injury_coverage')
    with st.expander('Original exported research files'):
        st.write('Every listed file was copied directly from the latest supplied research archive, without editing or recomputing its contents. Interactive views may filter, label or format values; they do not replace the original files. The SHA-256 manifest records each original export path and checksum.')
        manifest=json.loads((DATA/'manifest.json').read_text())
        files={e['source']:e['file'] for e in manifest}
        chosen=st.selectbox('Choose an original output',list(files))
        path=DATA/files[chosen]
        st.download_button('Download original unchanged file',path.read_bytes(),file_name=path.name,key='original_export')
        st.download_button('Download source checksum manifest',(DATA/'manifest.json').read_bytes(),file_name='manifest.json',mime='application/json',key='source_manifest')
    with st.expander('Source and reproducibility'):
        st.json(meta);st.markdown('[NYC Open Data source]('+meta['url']+')')


PAGES={'Overview':overview,'Descriptive analytics':descriptive,'RQ1 · Geographic priorities':geography,'RQ2 · Diagnostic analytics':diagnostic,'RQ3 · Predictive analytics':predictive,'Resource allocation':allocation,'Methodology & limitations':methodology}
st.sidebar.title('Traffic safety research')
page=st.sidebar.radio('Explore the study',list(PAGES))
st.sidebar.caption('Start at Overview and follow the pages in order to understand the study.\n\nNYC Open Data · November 2026 snapshot\n\nRetrospective research • No live crash forecasts')
PAGES[page]()
st.divider();st.caption('NYC Traffic Safety Analysis | Archived research results · Planning scenario: January 2026 | Source: NYPD Motor Vehicle Collisions – Crashes')
