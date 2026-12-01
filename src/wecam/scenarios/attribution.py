"""Attribute 2060 emissions differences using the saved paired draws.

Each draw is telescoped in the same order as the deterministic attribution.
All provincial sums are checked against the existing integrated MC kernel.
"""

from copy import copy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from wecam import __version__
from wecam.exceptions import DataContractError
from wecam.data_io.files import require_files
from .integrated import FUEL_FACTORS
from .integrated_mc import CARRIERS, PATHS, PreparedIntegrated, evaluate, wastewater_process_emissions
from .models import safe_child


def year2060(data):
    d=copy(data);mask=np.array([y==2060 for p,y in data.keys])
    for key in ('w','alt','transfer','grid','mw','progress','mix','direct_energy','old_cooling','terminal'):
        setattr(d,key,getattr(data,key)[...,mask])
    d.par={k:v[mask] for k,v in data.par.items()}
    d.policy=[{k:v[mask] for k,v in pol.items()} for pol in data.policy]
    d.keys=[k for k in data.keys if k[1]==2060];d.j=len(d.keys)
    d.years=[2060];d.year_index=np.zeros(d.j,dtype=int)
    d.index={k:i for i,k in enumerate(d.keys)}
    return d


def decompose(d,draws,index):
    truth=evaluate(d,draws,index);n=len(draws);j=d.j;p=d.par
    f=lambda name:draws[:,index[name],None]
    activity=np.stack([f('WU_AGR_WATER'),f('ACT_INDUSTRY'),f('ACT_INDUSTRY'),f('ACT_POWER'),f('WU_RES_URBAN_WATER'),f('WU_RES_RURAL_WATER'),f('ACT_SERVICE'),np.ones((n,1))],axis=1)
    water=d.w[None]*activity[:,None];water[:,1,1]-=truth['manufacturing_water']
    def service(w,source,loss):
        pol=d.policy[source];lp=d.policy[loss]
        q=p['fixed_sewage_inflow_m3']*f('ANCHOR_SEWAGE')+p['sewage_return_fraction']*(w[:,4]+w[:,6])
        rec=pol['recycled_fraction']*q;des,rain=d.alt[source,1],d.alt[source,2]
        proxy=p['unallocated_treatment_m3']*f('ANCHOR_PUBLIC')+p['industrial_treatment_derivative']*(w[:,1]+w[:,2])+w[:,4]+w[:,6]
        gross=(1-lp['anchor_leakage_fraction'])*proxy/(1-lp['leakage_fraction'])
        total=w.sum(axis=1)-proxy+gross;fresh=total-rec-des-rain
        sw=fresh*p['lambda_surface'];gw=fresh-sw
        wa_e=(sw*(p['storage_share']*p['ei_storage']+p['lifting_share']*p['ei_lifting'])+gw*p['ground_electric_share']*p['ei_ground_elc']+d.transfer*p['ei_transfer'])*f('WA_EI')
        wa_o=gw*(1-p['ground_electric_share'])*p['ei_ground_oil_GJ']*f('WA_EI')
        wtd_e=(gross*(p['ei_treatment']+p['ei_distribution'])+rec*p['ei_recycled']+des*p['ei_desalinated_elc']+rain*p['ei_rain'])*f('WTD_EI')
        wtd_c=des*p['ei_desalinated_coal_GJ']*f('WTD_EI')
        wct_e=q*(p['ei_collection']+p['ei_sewage_treatment'])*f('WCT_EI')
        process = wastewater_process_emissions(p, q, draws, index)
        stage=[]
        for a in range(3):
            grid=d.grid[a]*f('EF_ELC')
            stage.append(np.stack([wa_e*grid+wa_o*71.1*f('EF_OIL'),wtd_e*grid+wtd_c*87.3*f('EF_COA'),wct_e*grid+process],axis=1))
        return dict(stage=np.stack(stage,axis=1),q=q,rec=rec,gross=gross,total=total,fresh=fresh)
    ref=service(water[:,0],0,0);ws=service(water[:,1],1,1)
    direct=np.zeros((n,3,10,j));indirect=np.zeros_like(direct);volume=np.zeros((n,10,j))
    ta=np.stack([f('WU_AGR_WATER'),f('ACT_POWER'),f('WU_RES_URBAN_WATER'),f('WU_RES_RURAL_WATER'),f('ACT_SERVICE')],axis=1)
    te=np.stack([f('WU_AGR_EI'),f('POWER_ENDUSE_EI'),f('WU_RES_EI'),f('WU_RES_EI'),f('SERVICE_ENDUSE_EI')],axis=1)
    for a in range(3):
        ef=np.stack([d.grid[a]*f('EF_ELC')/.0036]+[np.broadcast_to(FUEL_FACTORS[c]*f('EF_'+c) if c in {'COA','GAS','OIL'} else np.zeros((n,1)),(n,j)) for c in CARRIERS[1:]],axis=1)
        td=np.einsum('scj,bsj,bcj->bsj',d.terminal[a,0]-d.terminal[a,1],ta*te,ef,optimize=True)
        for s,m in enumerate([0,2,3,4,5]):direct[:,a,m]=td[:,s]
        direct[:,a,1]=truth['manufacturing_onsite'][:,a]
    current=water[:,0].copy();prior=ref
    mapping={0:0,1:1,3:2,4:3,5:4,6:5}
    for sector in range(8):
        current[:,sector]=water[:,1,sector]
        after=service(current,0,0)
        if sector in mapping:
            m=mapping[sector];indirect[:,:,m]=prior['stage'].sum(axis=2)-after['stage'].sum(axis=2)
            volume[:,m]=water[:,0,sector]-water[:,1,sector]
        prior=after
    for m,key,ei,coal in [(6,'rec','ei_recycled',None),(7,'des','ei_desalinated_elc','ei_desalinated_coal_GJ'),(8,'rain','ei_rain',None)]:
        added=(d.policy[1]['recycled_fraction']-d.policy[0]['recycled_fraction'])*ws['q'] if key=='rec' else np.broadcast_to(d.alt[1,1 if key=='des' else 2]-d.alt[0,1 if key=='des' else 2],(n,j))
        volume[:,m]=added
        for a in range(3):
            grid=d.grid[a]*f('EF_ELC')
            natural=((p['lambda_surface']*(p['storage_share']*p['ei_storage']+p['lifting_share']*p['ei_lifting'])+(1-p['lambda_surface'])*p['ground_electric_share']*p['ei_ground_elc'])*grid+(1-p['lambda_surface'])*(1-p['ground_electric_share'])*p['ei_ground_oil_GJ']*71.1*f('EF_OIL'))*f('WA_EI')
            direct[:,a,m]=-added*(p[ei]*grid+(p[coal]*87.3*f('EF_COA') if coal else 0))*f('WTD_EI')
            indirect[:,a,m]=added*natural
    source=service(current,1,0)
    indirect[:,:,9]=source['stage'].sum(axis=2)-ws['stage'].sum(axis=2)
    volume[:,9]=source['gross']-ws['gross']
    net=direct+indirect
    error=float(np.max(np.abs(net.sum(axis=2)-truth['technical'])))
    if error>1e-3:raise AssertionError(f'Per-draw attribution closure failed: {error} kg')
    stage_ref=np.concatenate([ref['stage'],(truth['inventory'][:,:,0]-ref['stage'].sum(axis=2))[:,:,None]],axis=2)
    stage_ws=np.concatenate([ws['stage'],(truth['inventory'][:,:,1]-ws['stage'].sum(axis=2))[:,:,None]],axis=2)
    stage_technical = stage_ref - stage_ws
    return dict(direct=direct,indirect=indirect,net=net,water_activity=volume,
        water_external=ref['total']-ws['total'],water_fresh=ref['fresh']-ws['fresh'],
        stage_ref=stage_ref,stage_ws=stage_ws,stage_technical=stage_technical),error


def _write_summary_tables(output, point, arrays, provinces):
    """Aggregate each paired draw before calculating national percentiles."""
    quantiles = [0.025, 0.5, 0.975]
    carbon = ("direct", "indirect", "net")
    provincial = {key: np.quantile(arrays[key], quantiles, axis=0) for key in carbon}
    national = {key: np.quantile(arrays[key].sum(axis=-1), quantiles, axis=0) for key in carbon}
    water_provincial = np.quantile(arrays["water_activity"], quantiles, axis=0)
    water_national = np.quantile(arrays["water_activity"].sum(axis=-1), quantiles, axis=0)
    for scope in ("national", "provincial"):
        rows = []
        for a, path in enumerate(PATHS):
            for measure in range(10):
                locations = [None] if scope == "national" else range(len(provinces))
                for province in locations:
                    row = {"year": 2060, "energy_path": path, "measure": f"M{measure + 1}"}
                    if province is not None:
                        row["province"] = provinces[province]
                    for key in carbon:
                        if province is None:
                            value = point[key][0, a, measure].sum()
                            interval = national[key][:, a, measure]
                        else:
                            value = point[key][0, a, measure, province]
                            interval = provincial[key][:, a, measure, province]
                        row[f"{key}_MtCO2e"] = float(value) / 1e9
                        for label, estimate in zip(("p025", "p50", "p975"), interval):
                            row[f"{key}_{label}_MtCO2e"] = float(estimate) / 1e9
                    value = point["water_activity"][0, measure]
                    value = value.sum() if province is None else value[province]
                    interval = water_national[:, measure] if province is None else water_provincial[:, measure, province]
                    row["water_activity_change_m3"] = float(value)
                    for label, estimate in zip(("p025", "p50", "p975"), interval):
                        row[f"water_activity_change_{label}_m3"] = float(estimate)
                    rows.append(row)
        with (output / f"{scope}_attribution2060.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def run_attribution(source: Path, output: Path, *, project_root: Path) -> dict:
    source, output = source.resolve(), output.resolve()
    if not output.is_relative_to(project_root) or output == project_root:
        raise DataContractError("The attribution output must be inside the model project")
    if output.exists():
        raise DataContractError(f"Attribution output already exists: {output}")
    require_files(source, ("run_manifest.json", "source_draws.csv", "sample_national.npz"))
    manifest = json.loads((source/'run_manifest.json').read_text(encoding='utf-8'))
    config_path = safe_child(project_root, manifest["configuration"]["deterministic_config"])
    d = year2060(PreparedIntegrated(config_path))
    with (source/'source_draws.csv').open(encoding='utf-8-sig') as f:
        reader=csv.DictReader(f);names=[k for k in reader.fieldnames if k!='sample_id']
        draws=np.array([[float(r[k]) for k in names] for r in reader])
    index={k:i for i,k in enumerate(names)}
    point,pe=decompose(d,np.ones((1,len(names))),index)
    if len(draws) != manifest['iterations']:
        raise ValueError('Saved draw count differs from the paired simulation manifest')
    arrays = {k: np.empty((len(draws),) + v.shape[1:], dtype=v.dtype) for k, v in point.items()}
    maximum=pe
    for i in range(0,len(draws),64):
        result,error=decompose(d,draws[i:i+64],index);maximum=max(maximum,error)
        for k,v in result.items():arrays[k][i:i+len(v)]=v
    with np.load(source/'sample_national.npz') as paired:
        expected = paired['technical'][:, :, -1]
        for key in ('net', 'stage_technical'):
            if np.max(np.abs(arrays[key].sum(axis=(2, 3)) - expected)) > 1e-3:
                raise ValueError(f'Attribution {key} differs from the saved paired totals')
    output.mkdir(parents=True)
    np.savez_compressed(output/'paired_attribution2060.npz',**arrays,provinces=np.array(d.provinces),paths=np.array(PATHS),sample_id=np.arange(len(draws)))
    _write_summary_tables(output, point, arrays, d.provinces)
    report=dict(model_version=__version__,status='calculation_passed',iterations=len(draws),year=2060,
        ws_accounting=d.cfg.get('ws_accounting','legacy_separate'),
        cooling_scope=d.cfg['cooling_scope'], paired_configuration=manifest['configuration'],
        unit_carbon='kgCO2e',unit_water='m3',stage_axis=['WA','WTD','WCT','WU'],
        attribution_order='agriculture, manufacturing, excluded industry, power, urban, rural, service, other, source substitution, M10',
        interval_type='conditional_simulation_interval',new_probability_distributions=False,
        measures=[f'M{i}' for i in range(1,11)],method='ordered_incremental_decomposition',
        summary_tables=['national_attribution2060.csv','provincial_attribution2060.csv'],
        closure_max_absolute_kg=maximum,source_draws_sha256=hashlib.sha256((source/'source_draws.csv').read_bytes()).hexdigest(),
        source_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output/'run_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report
