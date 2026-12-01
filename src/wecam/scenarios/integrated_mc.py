"""Paired future uncertainty for the RC, reuse and physical-leakage account.

Future uncertainty is a separate job from historical inventory uncertainty.
One source draw is shared over time and across applicable REF/WS and energy
paths. Dependent water quantities are regenerated, never perturbed as separate
stage volumes. Policy endpoints and structural coverage are held fixed.

The probability laws below are inherited or explicit modelling assumptions,
not fitted population distributions. Their propagated intervals are conditional
simulation intervals and must not be presented as empirical confidence limits.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import replace
import csv, hashlib, json, math
from pathlib import Path
import numpy as np
import yaml

from wecam import __version__
from wecam.exceptions import ConfigurationError, DataContractError
from wecam.data_io.files import FUTURE_INPUTS, require_files, next_run_directory, find_result_directory, read_csv_rows
from wecam.uncertainty.registry import UncertaintyDefinition, load_registry, bind_boiler_efficiency_bounds
from wecam.uncertainty.sampling import sample_factors, sample_sha256
from .integrated import FUEL_FACTORS, account_ws
from .linked import manufacturing_rc
from .linked_pipeline import _rows, _write, _cooling_parameters, load_linked_config, manufacturing_water_rows
from .models import safe_child
from .policy import policy_arguments

PATHS=('BAU','NDC','CN')
POLICIES=('REF','WS')
SECTORS=('agriculture','manufacturing','excluded_industry','power','household_urban','household_rural','service','other')
TERMINAL=('agriculture','power','household_urban','household_rural','service')
CARRIERS=('ELC','COA','GAS','OIL','BIO','SOL')
DEFAULT_REGISTRY = 'parameters/future_uncertainty.csv'


def stream_rows(path):
    yield from read_csv_rows(path)


class PreparedIntegrated:
    """Compact immutable operands; carrier-expanded water is never summed."""
    def __init__(self, config_path):
        self.root,self.cfg,self.inputs,_=load_linked_config(config_path)
        if self.cfg['profile'] not in {'future'} or self.cfg['technical_parameters']['return_fraction_H'] is not None:
            raise ConfigurationError('This paired kernel uses the prescribed future profile and conditional return headroom')
        require_files(self.inputs, FUTURE_INPUTS)
        rows=_rows(self.inputs/'province_year.csv')
        self.keys=sorted((r['province'],int(r['year'])) for r in rows)
        self.index={k:i for i,k in enumerate(self.keys)}
        self.provinces=sorted({p for p,y in self.keys})
        self.years=sorted({y for p,y in self.keys})
        self.j=len(self.keys)
        self.year_index=np.array([self.years.index(y) for p,y in self.keys])
        self.w=np.zeros((2,8,self.j));self.alt=np.zeros((2,3,self.j));self.transfer=np.zeros(self.j)
        for r in rows:
            j=self.index[r['province'],int(r['year'])]
            self.transfer[j]=float(r['transfer_m3'])
            for q,policy in enumerate(POLICIES):
                for i,s in enumerate(SECTORS):
                    col=(policy+'_'+s+'_m3' if s in TERMINAL else 'manufacturing_ref_m3' if s=='manufacturing' else s+'_m3')
                    self.w[q,i,j]=float(r[col])
                for i,s in enumerate(('desalinated','rain'), start=1):self.alt[q,i,j]=float(r[policy+'_'+s+'_m3'])
        prows=_rows(self.inputs/'service_parameters.csv')
        names=[k for k in prows[0] if k not in {'province','year'}]
        self.par={k:np.zeros(self.j) for k in names}
        for r in prows:
            j=self.index[r['province'],int(r['year'])]
            for k in names:self.par[k][j]=float(r[k])
        self.par.setdefault('ground_electric_share',np.full(self.j,.76))
        anchors={r['province']:r for r in _rows(self.inputs/'policy_anchors.csv')}
        self.policy=[{k:np.array([policy_arguments(self.cfg['water_policies'],anchors[p],pol,y)[k] for p,y in self.keys])
                      for k in ('recycled_fraction','leakage_fraction','anchor_leakage_fraction')} for pol in POLICIES]
        self.grid=np.zeros((3,self.j))
        for r in _rows(self.inputs/'grid.csv'):
            if (r['province'],int(r['year'])) not in self.index:continue
            self.grid[PATHS.index(r['energy_path']),self.index[r['province'],int(r['year'])]]=float(r['grid_ef'])
        raw=json.loads((self.inputs/'manufacturing_parameters.json').read_text(encoding='utf-8'))
        self.cooling=_cooling_parameters(raw)
        self.industries=list(self.cooling)
        self.iindex={s:i for i,s in enumerate(self.industries)}
        self.mw=np.zeros((17,self.j));self.progress=np.zeros((17,self.j))
        for r in manufacturing_water_rows(self.inputs):
            i,j=self.iindex[r['industry']],self.index[r['province'],int(r['year'])]
            self.mw[i,j]=float(r['external_ref_m3']);self.progress[i,j]=float(r['progress'])
        self.mix=np.zeros((3,17,6,self.j))
        for r in _rows(self.inputs/'heat_mix.csv'):
            if int(r['year']) not in self.years:continue
            a,i,c=PATHS.index(r['energy_path']),self.iindex[r['industry']],CARRIERS.index(r['carrier'])
            self.mix[a,i,c,self.year_index==self.years.index(int(r['year']))]=float(r['share'])
        audit={(r['province'],r['industry']):r for r in _rows(self.root/'data/manufacturing/baseline.csv')}
        raw={r['industry']:r for r in raw}
        self.direct_energy=np.zeros((17,self.j));self.old_cooling=np.zeros((17,self.j))
        efficiencies=[]
        for i,s in enumerate(self.industries):
            for j,(p,y) in enumerate(self.keys):
                a=audit[p,s];c=self.cooling[s]
                efficiencies.append(float(a['boiler_efficiency']))
                self.direct_energy[i,j]=self.mw[i,j]*c['pF']*c['dF']*1000*(float(a['steam_enthalpy_kJ_kg'])-float(a['feedwater_enthalpy_kJ_kg']))/(1e6*float(a['boiler_efficiency']))
                if raw[s]['cooling_water_share'] is not None:
                    self.old_cooling[i,j]=self.mw[i,j]*raw[s]['cooling_water_share']*float(a['cooling_intensity_kWh_m3'])
        self.eta_min=min(efficiencies+[self.cfg['technical_parameters']['efficiency']])
        self.eta_max=max(efficiencies+[self.cfg['technical_parameters']['efficiency']])
        self.terminal=np.zeros((3,2,5,6,self.j))
        from .integrated import terminal_sector
        for r in stream_rows(self.inputs/'terminal_inputs.csv'):
            path,pol=r['scenario_id'].split('_')
            a,q=PATHS.index(path),POLICIES.index(pol)
            s=TERMINAL.index(terminal_sector(r['process_id'],r['population_group']))
            c=CARRIERS.index(r['carrier']);j=self.index[r['province'],int(r['year'])]
            self.terminal[a,q,s,c,j]+=float(r['water_m3'])*float(r['intensity_GJ_m3'])*float(r['energy_share'])


def definitions_for(data, registry_path=None):
    """Use inherited source IDs when their meaning is unchanged; register new ones."""
    defs = load_registry(registry_path or data.root / DEFAULT_REGISTRY, expected_count=30)
    defs,bounds=bind_boiler_efficiency_bounds(defs,data.eta_min,data.eta_max,data.root/'parameters/physical_bounds.json')
    limits={'RC_FEEDWATER_SHARE':1/max(c['pF'] for c in data.cooling.values()),
            'RC_COOLING_SHARE':1/max(c['cooling_fraction'] or 0 for c in data.cooling.values())}
    defs=[replace(d,upper=min(d.upper if d.upper is not None else math.inf,limits[d.uncertainty_id]))
          if d.uncertainty_id in limits else d for d in defs]
    return defs,bounds


def wastewater_process_emissions(parameters, sewage, draws, index):
    """Apply sampled emission factors to the province-year loads and volumes."""
    def factor(name):
        return draws[:, index[name], None]

    # Province-year BOD and nitrogen loads remain fixed during sampling.
    load = 1.0
    organic = parameters["sewage_tow_plant_kg"] * load
    nitrogen = parameters["sewage_n2o_fixed_kgco2e"] * load
    methane = (
        np.maximum(organic - sewage * parameters["sewage_sludge_bod_kg_m3"], 0.0)
        * parameters["sewage_ch4_kgco2e_kgBOD"]
        * factor("WCT_EF_CH4")
    )
    return methane + nitrogen * factor("WCT_EF_N2O") + sewage * (
        parameters["sewage_fossil_kgco2_m3"] * factor("WCT_EF_FCO2")
        + parameters["sewage_chemical_kgco2e_m3"] * factor("WCT_EF_CHEM")
        + parameters["collection_direct_kgco2e_m3"] * factor("WCT_EF_COLLECTION")
    )


def evaluate(data, draws, index):
    """Return paired province-year arrays for a bounded batch of source draws."""
    n=len(draws);j=data.j;p=data.par
    f=lambda name:draws[:,index[name],None]
    activity=np.stack([f('WU_AGR_WATER'),f('ACT_INDUSTRY'),f('ACT_INDUSTRY'),f('ACT_POWER'),
                       f('WU_RES_URBAN_WATER'),f('WU_RES_RURAL_WATER'),f('ACT_SERVICE'),np.ones((n,1))],axis=1)
    w=data.w[None,:,:,:]*activity[:,None,:,:]
    # Use the deterministic RC scientific kernel for unit responses. Unknown
    # headroom stays conditional. With fixed policy and unknown R0, deployment
    # progress scales these unit responses linearly in each province-year.
    unit=np.zeros((n,17,4))
    for k in range(n):
        tech=dict(data.cfg['technical_parameters'])
        tech['efficiency']*=draws[k,index['WU_IND_BOILER_EFF']]
        tech['return_temperature']=tech['makeup_temperature']+(tech['return_temperature']-tech['makeup_temperature'])*draws[k,index['RC_TEMPERATURE_DIFFERENCE']]
        for i,s in enumerate(data.industries):
            c=data.cooling[s];cf=c['cooling_fraction']
            cf=None if cf is None else cf*draws[k,index['RC_COOLING_SHARE']]
            r=manufacturing_rc(1.,c['pF']*draws[k,index['RC_FEEDWATER_SHARE']],c['dF'],cf,progress=1.,**tech)
            unit[k,i]=[r['water_saved_m3'],r['heat_saved_GJ'],r['auxiliary_added_kwh']*draws[k,index['RC_AUXILIARY_EI']],r['return_saved_m3']]
    scale=data.mw[None,:,:]*f('ACT_INDUSTRY')[:,None,:]*data.progress[None,:,:]
    mf_water=np.sum(scale*unit[:,:,0,None],axis=1)
    heat=scale*unit[:,:,1,None]
    aux=np.sum(scale*unit[:,:,2,None],axis=1)
    w[:,1,1,:]-=mf_water
    if np.any(w<0):raise DataContractError('A sampled end-use water quantity is negative')

    def services(water,q):
        # Mirrors the scalar balance, not an independent stage-factor model.
        pol=data.policy[q]
        sewage=p['fixed_sewage_inflow_m3']*f('ANCHOR_SEWAGE')+p['sewage_return_fraction']*(water[:,4,:]+water[:,6,:])
        rec=pol['recycled_fraction']*sewage
        des,rain=data.alt[q,1],data.alt[q,2]
        proxy=p['unallocated_treatment_m3']*f('ANCHOR_PUBLIC')+p['industrial_treatment_derivative']*(water[:,1,:]+water[:,2,:])+water[:,4,:]+water[:,6,:]
        b=(1-pol['anchor_leakage_fraction'])*proxy
        g=b/(1-pol['leakage_fraction']);loss=g-b
        total=np.sum(water,axis=1)-proxy+g
        natural=total-rec-des-rain
        if np.any(natural < -1e-6) or np.any(proxy-np.sum(water,axis=1)>1e-6):
            raise DataContractError('A sampled source allocation is infeasible; distributions require review, no clipping')
        sw=natural*p['lambda_surface'];gw=natural-sw
        wa_e=(sw*(p['storage_share']*p['ei_storage']+p['lifting_share']*p['ei_lifting'])+gw*p['ground_electric_share']*p['ei_ground_elc']+data.transfer*p['ei_transfer'])*f('WA_EI')
        wa_o=gw*(1-p['ground_electric_share'])*p['ei_ground_oil_GJ']*f('WA_EI')
        wtd_e=(g*(p['ei_treatment']+p['ei_distribution'])+rec*p['ei_recycled']+des*p['ei_desalinated_elc']+rain*p['ei_rain'])*f('WTD_EI')
        wtd_c=des*p['ei_desalinated_coal_GJ']*f('WTD_EI')
        wct_e=sewage*(p['ei_collection']+p['ei_sewage_treatment'])*f('WCT_EI')
        process = wastewater_process_emissions(p, sewage, draws, index)
        return dict(wa_e=wa_e,wa_o=wa_o,wtd_e=wtd_e,wtd_c=wtd_c,wct_e=wct_e,process=process,
                    water=total,fresh=natural,gross=g,loss=loss,sewage=sewage,recycled=rec)
    ref=services(w[:,0],0);ws=services(w[:,1],1)
    offw=w[:,1].copy();offw[:,1,:]=w[:,0,1,:];off=services(offw,1)
    def carbon(state,a):
        grid=data.grid[a]*f('EF_ELC')
        return ((state['wa_e']+state['wtd_e']+state['wct_e'])*grid+
            state['wa_o']*71.1*f('EF_OIL')+state['wtd_c']*87.3*f('EF_COA')+state['process'])
    terminal_act=np.stack([f('WU_AGR_WATER'),f('ACT_POWER'),f('WU_RES_URBAN_WATER'),f('WU_RES_RURAL_WATER'),f('ACT_SERVICE')],axis=1)
    # Power's baseline already combines recirculating make-up and once-through
    # withdrawal using their own coefficients. Both receive the same draw.
    terminal_ei=np.stack([f('WU_AGR_EI'),f('POWER_ENDUSE_EI'),f('WU_RES_EI'),f('WU_RES_EI'),f('SERVICE_ENDUSE_EI')],axis=1)
    inventory=np.zeros((n,3,2,j));tech=np.zeros((n,3,j));mfg=np.zeros_like(tech);onsite=np.zeros_like(tech);extension=np.zeros_like(tech)
    for a in range(3):
        factors=np.stack([data.grid[a]*f('EF_ELC')/.0036]+[np.broadcast_to(FUEL_FACTORS[c]*f('EF_'+c) if c in {'COA','GAS','OIL'} else np.zeros((n,1)),(n,j)) for c in CARRIERS[1:]],axis=1)
        mix_factor=np.einsum('icj,bcj->bij',data.mix[a],factors,optimize=True)
        heat_carbon=np.sum(heat*mix_factor,axis=1)
        aux_carbon=aux*data.grid[a]*f('EF_ELC')
        base_energy=data.direct_energy[None,:,:]*f('ACT_INDUSTRY')[:,None,:]*f('RC_FEEDWATER_SHARE')[:,None,:]/f('WU_IND_BOILER_EFF')[:,None,:]
        base=np.sum(base_energy*mix_factor,axis=1)
        base+=np.sum(data.old_cooling,axis=0)*f('ACT_INDUSTRY')*f('RC_COOLING_SHARE')*f('WU_IND_COOL_EI')*data.grid[a]*f('EF_ELC')
        for q,state in enumerate((ref,ws)):
            terminal=np.einsum('scj,bsj,bcj->bj',data.terminal[a,q],terminal_act*terminal_ei,factors,optimize=True)
            inventory[:,a,q]=terminal+base+carbon(state,a)+(aux_carbon if q else 0.)
        extension[:,a]=heat_carbon
        onsite[:,a]=heat_carbon-aux_carbon
        # Compute the intervention total before applying its return-heat credit.
        # This preserves the intervention result and avoids counting heat twice.
        tech[:,a]=inventory[:,a,0]-inventory[:,a,1]+heat_carbon
        inventory[:,a,1]=account_ws(inventory[:,a,1],heat_carbon,
            data.cfg['ws_accounting'])
        mfg[:,a]=onsite[:,a]+carbon(off,a)-carbon(ws,a)
    return dict(inventory=inventory,technical=tech,manufacturing=mfg,manufacturing_onsite=onsite,return_extension=extension,
                external_water=np.stack([ref['water'],ws['water']],axis=1),freshwater=np.stack([ref['fresh'],ws['fresh']],axis=1),
                gross_public=np.stack([ref['gross'],ws['gross']],axis=1),physical_loss=np.stack([ref['loss'],ws['loss']],axis=1),
                wastewater=np.stack([ref['sewage'],ws['sewage']],axis=1),recycled=np.stack([ref['recycled'],ws['recycled']],axis=1),
                manufacturing_water=mf_water)


def sum_provinces(data, result):
    return {k:v.reshape(*v.shape[:-1],len(data.provinces),len(data.years)).sum(axis=-2) for k,v in result.items()}


def verify_central(data, result, deterministic):
    national={(r['scenario_id'],int(r['year'])):r for r in _rows(deterministic/'national_six.csv')}
    shared=json.loads((deterministic/'shared/run_manifest.json').read_text(encoding='utf-8'))
    maximum=0.
    for a,path in enumerate(PATHS):
        for q,policy in enumerate(POLICIES):
            for t,y in enumerate(data.years):
                row=national[path+'_'+policy,y]
                for actual,key in ((result['inventory'][0,a,q,t],'inherited_boundary_identified_inventory_kgCO2e'),
                                   (result['external_water'][0,q,t],'external_withdrawal_m3'),
                                   (result['gross_public'][0,q,t],'treatment_m3'),
                                   (result['recycled'][0,q,t],'recycled_m3')):
                    rel=abs(actual-float(row[key]))/max(1.,abs(float(row[key])))
                    maximum=max(maximum,rel)
                if q:
                    maximum=max(maximum,abs(result['technical'][0,a,t]-float(row['full_technical_net_saved_kgCO2e']))/max(1.,abs(float(row['full_technical_net_saved_kgCO2e']))))
        maximum=max(maximum,abs(result['manufacturing'][0,a,-1]-shared['manufacturing2060'][path]['manufacturing_linked_saved_kg'])/max(1.,abs(shared['manufacturing2060'][path]['manufacturing_linked_saved_kg'])))
    if maximum>1e-9:raise DataContractError(f'Zero-variance replay failed: {maximum}')
    return maximum


def run_integrated_mc(config_path, output_override=None, *, deterministic_override=None):
    config_path=Path(config_path).resolve()
    root=next((p for p in config_path.parents if (p/'pyproject.toml').is_file()),None)
    if root is None:raise ConfigurationError('MC config must be inside model')
    cfg=yaml.safe_load(config_path.read_text(encoding='utf-8'))
    expected={'profile','deterministic_config','deterministic_output','output_root','iterations','seed','chunk_size','interval_quantiles','fixed_policy_endpoints'}
    if set(cfg)-{'uncertainty_registry'}!=expected or cfg['profile'] not in {'future_mc'} or cfg['fixed_policy_endpoints'] is not True:
        raise ConfigurationError('Unexpected integrated MC configuration')
    n=cfg['iterations'];chunk=cfg['chunk_size']
    if type(n) is not int or n<2 or type(chunk) is not int or chunk<1 or cfg['interval_quantiles']!=[.025,.5,.975]:
        raise ConfigurationError('Invalid iteration, chunk or quantile settings')
    output=next_run_directory(safe_child(root,cfg['output_root'])) if output_override is None else Path(output_override).resolve()
    if output.exists() or not output.is_relative_to(root) or output==root:
        raise DataContractError('MC output must be a new directory inside the model')
    if deterministic_override is not None:
        supplied = Path(deterministic_override).resolve()
        if supplied == root or not supplied.is_relative_to(root):
            raise ConfigurationError("The deterministic output must be inside the model project")
        cfg["deterministic_output"] = supplied.relative_to(root).as_posix()
    deterministic = safe_child(root, cfg["deterministic_output"])
    deterministic = find_result_directory(deterministic, ("run_manifest.json", "national_six.csv", "shared/run_manifest.json"))
    cfg["deterministic_output"] = deterministic.relative_to(root).as_posix()
    print(f"Deterministic reference: {deterministic}", flush=True)
    data=PreparedIntegrated(safe_child(root,cfg['deterministic_config']))
    record=json.loads((deterministic/'run_manifest.json').read_text(encoding='utf-8'))
    if record['configuration']!=data.cfg:raise DataContractError('Deterministic MC anchor configuration mismatch')
    registry_path=safe_child(root,cfg.get('uncertainty_registry',DEFAULT_REGISTRY))
    defs,bounds=definitions_for(data,registry_path)
    draws,index=sample_factors(defs,n,cfg['seed'])
    central_draws,_=sample_factors(defs,1,cfg['seed'],zero_variance=True)
    central=sum_provinces(data,evaluate(data,central_draws,index))
    zero_error=verify_central(data,central,deterministic)
    output.mkdir(parents=True)
    blocks=defaultdict(list)
    for start in range(0,n,chunk):
        r=evaluate(data,draws[start:start+chunk],index)
        for k,v in sum_provinces(data,r).items():blocks[k].append(v)
    samples={k:np.concatenate(v,axis=0) for k,v in blocks.items()}
    np.savez_compressed(output/'sample_national.npz',**samples,years=np.array(data.years),paths=np.array(PATHS),sample_id=np.arange(n))
    _write(output/'source_draws.csv',[dict(sample_id=i,**{d.uncertainty_id:draws[i,k] for k,d in enumerate(defs)}) for i in range(n)])
    summary=[]
    def row(metric,identity,y,v,anchor,unit):
        q=np.quantile(v,[.025,.5,.975])
        summary.append(dict(metric=metric,identity=identity,year=y,unit=unit,deterministic=anchor,
            mean=float(np.mean(v)),p025=q[0],p50=q[1],p975=q[2],sd=float(np.std(v,ddof=1)),
            mean_mcse=float(np.std(v,ddof=1)/math.sqrt(n)),interval_type='conditional_simulation_interval'))
    for a,path in enumerate(PATHS):
        for t,y in enumerate(data.years):
            for q,policy in enumerate(POLICIES):
                row('identified_inventory',path+'_'+policy,y,samples['inventory'][:,a,q,t]/1e9,central['inventory'][0,a,q,t]/1e9,'MtCO2e')
            for k in ('technical','manufacturing','manufacturing_onsite','return_extension'):
                row(k,path,y,samples[k][:,a,t]/1e9,central[k][0,a,t]/1e9,'MtCO2e')
            # Pair each realization before computing the distribution.
            v=samples['inventory'][:,a,0,t]-samples['inventory'][:,a,1,t]
            anchor=central['inventory'][0,a,0,t]-central['inventory'][0,a,1,t]
            row('identified_inventory_delta',path,y,v/1e9,anchor/1e9,'MtCO2e')
    for t,y in enumerate(data.years):
        for k in ('external_water','freshwater','gross_public','physical_loss','wastewater','recycled'):
            for q,policy in enumerate(POLICIES):row(k,policy,y,samples[k][:,q,t]/1e8,central[k][0,q,t]/1e8,'1e8m3')
        row('manufacturing_water','all_paths',y,samples['manufacturing_water'][:,t]/1e8,central['manufacturing_water'][0,t]/1e8,'1e8m3')
    _write(output/'uncertainty_summary.csv',summary)
    convergence=[]
    for a,path in enumerate(PATHS):
        for m in sorted({min(n,512),min(n,1024),min(n,2048),n}):
            v=samples['technical'][:m,a,-1]/1e9;q=np.quantile(v,[.025,.5,.975])
            convergence.append(dict(energy_path=path,n=m,mean=float(np.mean(v)),p025=q[0],p50=q[1],p975=q[2],mean_mcse=float(np.std(v,ddof=1)/math.sqrt(m))))
    _write(output/'convergence2060.csv',convergence)
    sensitivity=[]
    ranks=np.argsort(np.argsort(draws,axis=0,kind='stable'),axis=0,kind='stable').astype(float)
    for a,path in enumerate(PATHS):
        v=samples['technical'][:,a,-1]
        vr=np.argsort(np.argsort(v,kind='stable'),kind='stable').astype(float)
        for k,d in enumerate(defs):
            rho=float(np.corrcoef(ranks[:,k],vr)[0,1])
            sensitivity.append(dict(energy_path=path,year=2060,uncertainty_id=d.uncertainty_id,spearman_rho=rho,
                interpretation='conditional rank association, not variance attribution'))
    _write(output/'sensitivity2060.csv',sensitivity)
    cooling_count = sum(row['cooling_fraction'] is not None for row in data.cooling.values())
    report=dict(model_version=__version__,profile=cfg['profile'],status='calculation_passed',configuration=cfg,iterations=n,
        ws_accounting=data.cfg['ws_accounting'],
        uncertainty_factor_count=len(defs),
        wastewater_loads='fixed_province_year_baselines',
        power_cooling_intensity_factor='POWER_ENDUSE_EI',
        cooling_scope=data.cfg['cooling_scope'],cooling_quantified=cooling_count,
        scientific_status='conditional_uncertainty_under_assumed_input_distributions',
        zero_variance_max_relative_error=zero_error,source_draw_sha256=sample_sha256(draws),
        paired='same sample_id and applicable source draw for all six scenarios and every future year; quantify REF_k-WS_k',
        fixed='M2 additional return .20, cooling deployment .50, N3/6; M7 27.86/80%; M10 12.7/5%; energy-path identity; fixed manufacturing cooling coverage',
        excluded_uncertainty='GCAM scenario probabilities; unidentified actual R0 and qualified-return headroom; technology adoption probabilities; industry coverage and crosswalk structure; missing cooling baseline; appliance allocation structure',
        parameterization='relative_multipliers',boiler_efficiency_bounds=bounds,
        historical_relation='separate future job; unchanged-source IDs and deterministic seed streams are reusable',
        parameter_registry_sha256=hashlib.sha256(registry_path.read_bytes()).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output/'run_manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return dict(output=str(output),**report)
