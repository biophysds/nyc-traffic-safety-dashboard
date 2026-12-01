"""Read-only data access and interactive figures for the archived research."""
from pathlib import Path
import json
import ast
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

DATA = Path(__file__).resolve().parent / 'data'
TARGETS = {'Pedestrians':'pedestrian_injuries','Cyclists':'cyclist_injuries','Motorists':'motorist_injuries'}
OUTCOMES = {'All road users':'injuries', **TARGETS}
COLORS = {'Pedestrians':'#3276A6','Cyclists':'#CE8838','Motorists':'#49845A','All road users':'#596477'}
LABELS = {v:k for k,v in OUTCOMES.items()}


def load(name):
    return pd.read_csv(DATA / f'{name}.csv')


def metadata():
    return json.loads((DATA/'metadata.json').read_text())


def priorities(strategy):
    name = strategy.lower().replace(' ','_') + '_priorities'
    return load(name).sort_values('rank')


def chart(fig):
    fig.update_layout(margin=dict(l=15,r=15,t=45,b=15), legend_title_text='', hoverlabel=dict(namelength=-1))
    return fig


def time_chart(df, x, columns, y_title):
    d = df[[x]+columns].melt(id_vars=x, var_name='Outcome',value_name='Count')
    d['Outcome'] = d.Outcome.map(lambda v: LABELS.get(v,v.replace('_',' ').capitalize()))
    return chart(px.line(d,x=x,y='Count',color='Outcome',markers=True,color_discrete_map=COLORS,labels={'Count':y_title}))


def heatmap(target):
    d = load(target+'_weekday_hour').sort_values('weekday')
    fig = go.Figure(go.Heatmap(z=d.drop(columns='weekday').to_numpy(),x=list(range(24)),y=['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],colorscale='Blues',colorbar=dict(title='Injuries'),hovertemplate='%{y}, hour %{x}:00<br>%{z:,.0f} injuries<extra></extra>'))
    fig.update_yaxes(autorange='reversed'); fig.update_xaxes(title='Hour of day',dtick=2)
    return chart(fig)


def map_figure(d, target, basemap=True):
    d=d.copy(); d['Burden']=d[target]; d['Marker size']=d[target].clip(lower=1)
    hover={'grid':True,'injuries':':,.0f','fatalities':':,.0f','crashes':':,.0f','Marker size':False,'Burden':':,.0f'}
    if 'most_recorded_on_street' in d: hover['most_recorded_on_street']=True
    if basemap:
        fig=px.scatter_map(d,lat='center_latitude',lon='center_longitude',color='Burden',size='Marker size',size_max=24,hover_name='grid',hover_data=hover,zoom=9.4,center={'lat':40.71,'lon':-73.94},map_style='open-street-map',color_continuous_scale='YlOrRd',height=540)
    else:
        fig=px.scatter(d,x='gx',y='gy',color='Burden',size='Marker size',size_max=18,hover_name='grid',hover_data=hover,color_continuous_scale='YlOrRd',height=540,labels={'gx':'UTM grid easting (km)','gy':'UTM grid northing (km)'})
        fig.update_yaxes(scaleanchor='x',scaleratio=1)
    return chart(fig)


def association_chart(target):
    d=load('replicated_associations').query('target == @target').copy().sort_values('ratio_test')
    d['term']=d.term.str.replace('fac_','Factor: ',regex=False).str.replace('veh_','Vehicle: ',regex=False)
    d['above']=d.upper_test-d.ratio_test; d['below']=d.ratio_test-d.lower_test
    fig=px.scatter(d,x='ratio_test',y='term',error_x='above',error_x_minus='below',hover_data=['ratio_dev','q_test'],labels={'ratio_test':'Adjusted expected-count ratio (2024–25)','term':'Predictor'},height=max(350,len(d)*28+100))
    fig.add_vline(x=1,line_dash='dash',line_color='gray');fig.update_xaxes(type='log');return chart(fig)


def forecast_chart(target):
    d=load('monthly_forecasts')
    fig=go.Figure()
    for col,label in [(target,'Observed'),(target+'_prediction','Selected ML'),(target+'_baseline','Historical baseline')]:
        fig.add_scatter(x=d.period,y=d[col],mode='lines+markers',name=label)
    fig.update_yaxes(title='Injuries across eligible grid areas');return chart(fig)


def allocation_chart(strategy):
    d=load('allocation_tradeoffs').set_index('strategy')
    choices=list(dict.fromkeys(['Overall',strategy])); rows=d.loc[choices,list(OUTCOMES.values())].reset_index().melt(id_vars='strategy',var_name='Outcome',value_name='Coverage')
    rows['Outcome']=rows.Outcome.map(LABELS);rows.Coverage*=100
    return chart(px.bar(rows,x='Outcome',y='Coverage',color='strategy',barmode='group',text_auto='.2f',labels={'Coverage':'Citywide injury coverage (%)'}))


def neural_curve(target, index):
    d=load('neural_network_convergence').query('target == @target').reset_index(drop=True)
    r=d.iloc[index]; loss=ast.literal_eval(r.loss_curve)
    fig=px.line(x=list(range(1,len(loss)+1)),y=loss,labels={'x':'Training iteration','y':'Training loss'},title=f'{r.phase} · {r.architecture}')
    return chart(fig)
