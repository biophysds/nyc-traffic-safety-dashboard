import hashlib
import json
import math
import pytest
from dashboard import (DATA, TARGETS, OUTCOMES, load, metadata, priorities,
                       map_figure, heatmap, association_chart, forecast_chart,
                       allocation_chart, neural_curve, time_chart)


def test_export_integrity():
    manifest = json.loads((DATA/'manifest.json').read_text())
    for entry in manifest:
        assert hashlib.sha256((DATA/entry['file']).read_bytes()).hexdigest() == entry['sha256']
    assert {p.name for p in DATA.iterdir() if p.is_file()} == {x['file'] for x in manifest} | {'metadata.json','manifest.json'}
    assert metadata()['rows']==2307963
    assert metadata()['run_id']=='20261201_121551_377040'


def test_core_research_results():
    assert len(load('community_priority_profiles'))==721
    assert len(load('community_safety_profiles'))==59
    assert len(load('safety_review_recommendations'))==173
    assert len(load('replicated_associations'))==44
    assert load('verification_checks').passed.all()
    assert len(load('verification_checks'))==44
    a=load('matched_priority_comparison').query("target=='injuries'").set_index('strategy')
    assert a.loc['Injury burden','captured']==9647
    assert a.loc['Collision frequency','captured']==9345
    assert a.loc['Forecast','captured']==9543
    assert a.loc['Forecast baseline','captured']==9767
    d=load('forecast_acceptance')
    assert not d.accepted.any()
    assert all(abs(1-r.model_MAE/r.baseline_MAE-r.skill)<1e-10 for r in d.itertuples())


@pytest.mark.parametrize('strategy',metadata()['allocation_scenarios'])
def test_allocation(strategy):
    p=priorities(strategy)
    assert len(p)==p.grid.nunique()==25
    assert list(p['rank'])==list(range(1,26))
    assert p.center_latitude.between(40.4,41).all()
    assert p.center_longitude.between(-74.4,-73.5).all()
    d=load('balanced_allocation_comparison').query("split=='retrospective' and strategy==@strategy")
    row=load('allocation_tradeoffs').set_index('strategy').loc[strategy]
    for r in d.itertuples():
        assert math.isclose(r.captured/r.city_total,row[r.target],abs_tol=1e-10)
    assert allocation_chart(strategy).to_json()
    assert map_figure(p,'injuries',True).to_json()
    assert map_figure(p,'injuries',False).to_json()
    assert set(p.grid)<=set(load('safety_review_recommendations').grid)


@pytest.mark.parametrize('target',TARGETS.values())
def test_outcome_figures(target):
    for fig in [heatmap(target),association_chart(target),forecast_chart(target)]:
        assert fig.to_json()
    d=load('neural_network_convergence').query('target==@target')
    assert d.converged.all()
    for i in range(len(d)):
        assert neural_curve(target,i).to_json()


@pytest.mark.parametrize('target',OUTCOMES.values())
def test_full_map(target):
    d=load('community_priority_profiles')
    assert map_figure(d,target,True).to_json()
    assert map_figure(d,target,False).to_json()


def test_annual_charts():
    d=load('annual_outcomes')
    assert time_chart(d,'year',list(TARGETS.values()),'Injuries').to_json()
    assert time_chart(d,'year',['total_fatalities'],'Fatalities').to_json()


def test_original_outputs_and_saved_model_inventory():
    manifest=json.loads((DATA/'manifest.json').read_text())
    assert len(manifest)==110
    assert sum(e['file'].endswith('.csv') for e in manifest)==83
    assert sum(e['file'].endswith('.png') for e in manifest)==26
    assert all((DATA/e['file']).stat().st_size==e['bytes'] for e in manifest)
    models=metadata()['model_artifacts_in_source']
    assert sum(m['file'].startswith('forecast_') for m in models)==3
    assert sum(m['file'].startswith('diagnostic_') for m in models)==3
    assert not list(DATA.glob('*.joblib'))
    calibration=json.loads((DATA/'forecast_calibration_factors.json').read_text())
    assert set(calibration)==set(TARGETS.values())
