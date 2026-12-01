"""Shared water service calculations for the six future scenarios."""
from __future__ import annotations
import csv
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

import yaml

from wecam.exceptions import ConfigurationError, DataContractError
from wecam.data_io.files import FUTURE_INPUTS, require_files, next_run_directory, read_csv_rows
from wecam.manufacturing.core import fraction
from wecam.reporting.csv_writer import output_columns
from .linked import (ServiceParameters, SECTORS, agricultural_remainder,
                     manufacturing_rc, service_delta, service_state)
from .models import safe_child
from .registry import SCENARIOS
from .policy import policy_arguments


def _rows(path):
    return list(read_csv_rows(path))


def _write(path,rows):
    if not rows: raise DataContractError(f"No output rows: {path.name}")
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=output_columns(rows[0]),extrasaction="ignore");w.writeheader();w.writerows(rows)


def load_manufacturing_deployment(path: Path) -> dict[int, float]:
    schedule = {}
    for row in _rows(path):
        year = int(row["year"])
        if year in schedule:
            raise DataContractError(f"Duplicate manufacturing deployment year: {year}")
        schedule[year] = fraction(float(row["progress"]), f"manufacturing deployment/{year}")
    return schedule


def manufacturing_water_rows(inputs: Path) -> list[dict]:
    rows = _rows(inputs / "manufacturing_water.csv")
    schedule_path = inputs / "manufacturing_deployment.csv"
    if schedule_path.is_file():
        schedule = load_manufacturing_deployment(schedule_path)
        missing = {int(row["year"]) for row in rows} - schedule.keys()
        if missing:
            raise DataContractError(f"Missing manufacturing deployment years: {sorted(missing)}")
        for row in rows:
            row["progress"] = schedule[int(row["year"])]
    elif any("progress" not in row for row in rows):
        raise DataContractError(f"Missing manufacturing deployment schedule: {schedule_path}")
    # Frozen older input packages carry their deployment values on each water row.
    return rows


def load_linked_config(path):
    path = Path(path).resolve()
    roots = [parent for parent in path.parents if (parent / "pyproject.toml").is_file()]
    if not roots:
        raise ConfigurationError("The future configuration must be inside the model project")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    required = {"profile", "input_root", "output_root", "cooling_scope", "technical_parameters", "water_policies", "sewage_hydraulic_energy_fraction", "effluent_yield", "ws_accounting"}
    if not isinstance(raw, dict) or set(raw) != required or raw["profile"] != "future":
        raise ConfigurationError("Unexpected future configuration")
    if raw["cooling_scope"] != "three_industries" or raw["ws_accounting"] != "baseline_minus_mitigation":
        raise ConfigurationError("The paper profile requires three cooling industries and REF minus net mitigation")
    if raw["sewage_hydraulic_energy_fraction"] != 1 or raw["effluent_yield"] != 1:
        raise ConfigurationError("The paper profile uses unit hydraulic response and treated-effluent yield")
    if not isinstance(raw["technical_parameters"], dict):
        raise ConfigurationError("Expected manufacturing technical parameters")
    policy = raw["water_policies"]
    if not isinstance(policy, dict) or set(policy) != {"anchor_year", "end_year", "recycled_fraction_2023", "recycled_fraction_2060", "leakage_2060"}:
        raise ConfigurationError("Incomplete water-policy parameters")
    if policy["anchor_year"] != 2023 or policy["end_year"] != 2060:
        raise ConfigurationError("The paper profile uses a 2023 anchor and 2060 endpoint")
    for name in ("recycled_fraction_2060", "leakage_2060"):
        if set(policy[name]) != {"REF", "WS"}:
            raise ConfigurationError("Both REF and WS endpoints are required")
    for name in ("REF", "WS"):
        policy_arguments(policy, {"leakage_fraction_2023": 0.1}, name, 2060)
    root = roots[0]
    return root, raw, safe_child(root, raw["input_root"]), safe_child(root, raw["output_root"])


def _cooling_parameters(sectors):
    result = {}
    for row in sectors:
        cooling = row["cooling_water_share"]
        if cooling is not None:
            fraction(cooling, "cooling water share")
        result[row["industry"]] = dict(industry=row["industry"], name=row["industry_name"],
            pF=row["feedwater_share"], dF=row["direct_steam_share"], cooling_fraction=cooling)
    if len(result) != 17 or {key for key, value in result.items() if value["cooling_fraction"] is not None} != {"WU_2_8", "WU_2_11", "WU_2_16"}:
        raise DataContractError("Manufacturing requires 17 industries and the three registered cooling groups")
    return result


def run_linked(config_path,output_override=None):
    root,cfg,inputs,output=load_linked_config(config_path)
    if output_override is None:
        output = next_run_directory(output)
    if output_override is not None:
        requested=Path(output_override).resolve()
        if not requested.is_relative_to(root) or requested==root:
            raise ConfigurationError("Linked output must remain inside the model project")
        output=requested
    if output.exists():raise DataContractError(f"Immutable output already exists: {output}")
    require_files(inputs, FUTURE_INPUTS)
    sectors=json.loads((inputs/"manufacturing_parameters.json").read_text(encoding="utf-8"))
    cooling=_cooling_parameters(sectors)
    if len(cooling)!=17:raise DataContractError("Expected 17 unique manufacturing sectors")
    py={(r["province"],int(r["year"])):r for r in _rows(inputs/"province_year.csv")}
    anchors = ({r["province"]:r for r in _rows(inputs/"policy_anchors.csv")})
    if anchors and set(anchors)!={p for p,y in py}:
        raise DataContractError("Missing public-supply policy anchors")
    pars={}
    for r in _rows(inputs/"service_parameters.csv"):
        key=(r.pop("province"),int(r.pop("year")))
        pars[key]=ServiceParameters(**{k:float(v) for k,v in r.items()},
            sewage_hydraulic_energy_fraction=cfg["sewage_hydraulic_energy_fraction"],
            effluent_yield=cfg["effluent_yield"])
        if cfg["profile"] in {"future"} and pars[key].sewage_tow_plant_kg is None:
            raise DataContractError("Main profile requires original WCT BOD and nitrogen equations")
    if set(pars)!=set(py) or len(py)!=31*37:raise DataContractError("Incomplete province-year package")
    grid={(r["energy_path"],r["province"],int(r["year"])):float(r["grid_ef"]) for r in _rows(inputs/"grid.csv")}
    mix={}
    for r in _rows(inputs/"heat_mix.csv"):
        key=(r["energy_path"],r["industry"],int(float(r["year"])))
        mix.setdefault(key,{})[r["carrier"]]=float(r["share"])
    mrows=manufacturing_water_rows(inputs)
    if len(mrows)!=31*37*17:raise DataContractError("Incomplete manufacturing package")
    all_m=[];responses={};mfactors={"COA":87.3,"GAS":54.3,"BIO":0.,"OIL":71.1}
    for path in ("BAU","NDC","CN"):
        for r in mrows:
            p,y,i=r["province"],int(r["year"]),r["industry"]
            s=cooling[i]
            effect=manufacturing_rc(float(r["external_ref_m3"]),s["pF"],s["dF"],s["cooling_fraction"],
                progress=float(r["progress"]),**cfg["technical_parameters"])
            shares=mix[(path,i,y)]
            expected={"ELC","COA","GAS","BIO"}|({"OIL"})
            if set(shares)!=expected or not math.isclose(sum(shares.values()),1.,abs_tol=1e-9):
                raise DataContractError("Expected a complete, normalized and labelled heat-mix proxy")
            ef=grid[(path,p,y)]
            saved={k:effect["heat_saved_GJ"]*v for k,v in shares.items()}
            net_elc=saved["ELC"]/.0036-effect["auxiliary_added_kwh"]
            site=sum(saved.get(k,0.)*mfactors[k] for k in mfactors)+net_elc*ef
            row=dict(energy_path=path,province=p,year=y,industry=i,
                external_ref_m3=float(r["external_ref_m3"]),cooling_water_share=s["cooling_fraction"],**effect,
                heat_COA_saved_GJ=saved["COA"],heat_GAS_saved_GJ=saved["GAS"],
                heat_BIO_saved_GJ=saved["BIO"],heat_OIL_saved_GJ=saved.get("OIL",0.),net_electricity_saved_kwh=net_elc,onsite_saved_kg=site)
            all_m.append(row)
            a=responses.setdefault((path,p,y),dict(water_saved_m3=0.,onsite_saved_kg=0.,return_saved_m3=0.,cooling_saved_m3=0.))
            for k in a:a[k]+=row[k]
    output.mkdir(parents=True)
    _write(output/"cooling_parameters.csv",list(cooling.values()))
    _write(output/"manufacturing_response.csv",all_m)
    states=[];paired=[];attrib=[];agri=[];marginal=[];national={}
    max_source=0.;max_attrib=0.
    for path in ("BAU","NDC","CN"):
        for (p,y),r in py.items():
            param=pars[(p,y)];ef=grid[(path,p,y)];response=responses[(path,p,y)]
            def withdrawals(policy):
                return {**{s:float(r[policy+"_"+s+"_m3"]) for s in
                    ("agriculture","power","household_urban","household_rural","service")},
                    "manufacturing":float(r["manufacturing_ref_m3"]),
                    "excluded_industry":float(r["excluded_industry_m3"]),"other":float(r["other_m3"])}
            def supplies(policy):
                return {"recycled": 0.0, **{k:float(r[policy+"_"+k+"_m3"]) for k in ("desalinated","rain")}}
            transfer=float(r["transfer_m3"])
            def state_for(water,policy,*,leakage_policy=None,reference_sewage_m3=None):
                kwargs={}
                if anchors:
                    kwargs=policy_arguments(cfg["water_policies"],anchors[p],policy,y)
                    if leakage_policy is not None:
                        kwargs["leakage_fraction"]=policy_arguments(cfg["water_policies"],anchors[p],leakage_policy,y)["leakage_fraction"]
                return service_state(water,**supplies(policy),transfer=transfer,parameters=param,
                    reference_sewage_m3=reference_sewage_m3,**kwargs)
            refw=withdrawals("REF");wsw=withdrawals("WS")
            wsw["manufacturing"]-=response["water_saved_m3"]
            ref=state_for(refw,"REF")
            ws=state_for(wsw,"WS",reference_sewage_m3=ref["sewage_m3"])
            delta=service_delta(ref,ws,ef)
            # Whole-system totals use only this shared stage delta plus onsite
            # RC. Attribution rows below must NEVER be added to it a second time.
            row=dict(energy_path=path,province=p,year=y,**delta,
                     manufacturing_onsite_saved_kg=response["onsite_saved_kg"],
                     identified_linked_saved_kg=delta["shared_services_saved_kg"]+response["onsite_saved_kg"])
            paired.append(row)
            for policy,state in (("REF",ref),("WS",ws)):
                states.append(dict(scenario_id=path+"_"+policy,province=p,year=y,**state))
                max_source=max(max_source,abs(state["source_residual_m3"]))
                n=national.setdefault((path+"_"+policy,y),dict(external_withdrawal_m3=0.,
                    delta_withdrawal_m3=0.,manufacturing_water_saved_m3=0.,
                    manufacturing_onsite_saved_kg=0.,shared_services_saved_kg=0.,identified_linked_saved_kg=0.))
                n["external_withdrawal_m3"]+=state["external_withdrawal_m3"]
                if policy=="WS":
                    n["delta_withdrawal_m3"]+=delta["delta_external_withdrawal_m3"]
                    n["manufacturing_water_saved_m3"]+=response["water_saved_m3"]
                    for k in ("manufacturing_onsite_saved_kg","shared_services_saved_kg","identified_linked_saved_kg"):n[k]+=row[k]
            # Deterministic telescoping allocation; source-policy interactions
            # are assigned last. This is an attribution, not independent effects.
            current=dict(refw);prior=ref;total_credit=0.
            for sector in SECTORS:
                current[sector]=wsw[sector]
                after=state_for(current,"REF",reference_sewage_m3=ref["sewage_m3"])
                d=service_delta(prior,after,ef);total_credit+=d["shared_services_saved_kg"]
                attrib.append(dict(energy_path=path,province=p,year=y,sector=sector,role="attribution_only_do_not_add_to_system",
                                   **d))
                prior=after
            source_state=(state_for(current,"WS",leakage_policy="REF",reference_sewage_m3=ref["sewage_m3"])
                          if anchors else ws)
            d=service_delta(prior,source_state,ef);total_credit+=d["shared_services_saved_kg"]
            attrib.append(dict(energy_path=path,province=p,year=y,sector="source_substitution",role="attribution_only_do_not_add_to_system",**d))
            if anchors:
                d=service_delta(source_state,ws,ef);total_credit+=d["shared_services_saved_kg"]
                attrib.append(dict(energy_path=path,province=p,year=y,sector="M10_physical_leakage",role="attribution_only_do_not_add_to_system",**d))
            max_attrib=max(max_attrib,abs(total_credit-delta["shared_services_saved_kg"]))
            # M2 paired intervention on the same other-policy WS background.
            offw=dict(wsw);offw["manufacturing"]=refw["manufacturing"]
            off=state_for(offw,"WS",reference_sewage_m3=ref["sewage_m3"])
            md=service_delta(off,ws,ef)
            marginal.append(dict(energy_path=path,province=p,year=y,**response,**md,
                                  manufacturing_linked_saved_kg=response["onsite_saved_kg"]+md["shared_services_saved_kg"]))
    for (p,y),r in py.items():
        ar=agricultural_remainder(float(r["REF_irrigation_m3"]),float(r["REF_irrigation_efficiency"]))
        aw=agricultural_remainder(float(r["WS_irrigation_m3"]),float(r["WS_irrigation_efficiency"]))
        agri.append(dict(province=p,year=y,**{"REF_"+k:v for k,v in ar.items()},**{"WS_"+k:v for k,v in aw.items()},
                         route="outside_urban_WCT; remainder_not_equal_recoverable_return"))
    national_rows=[dict(scenario_id=s,year=y,**v) for (s,y),v in sorted(national.items())]
    for name,rows in [("shared_stage_states.csv",states),("paired_shared_effects.csv",paired),
                      ("sector_attribution.csv",attrib),("agricultural_return_bounds.csv",agri),
                      ("manufacturing_marginal.csv",marginal),("national_six.csv",national_rows)]:_write(output/name,rows)
    totals={}
    for path in ("BAU","NDC","CN"):
        rows=[r for r in marginal if r["energy_path"]==path and r["year"]==2060]
        totals[path]={k:math.fsum(r[k] for r in rows) for k in
            ("water_saved_m3","onsite_saved_kg","shared_services_saved_kg","manufacturing_linked_saved_kg")}
    if max_attrib>1e-3 or max_source>1e-3:raise DataContractError("Shared ledger failed closure")
    report=dict(profile=cfg["profile"],scientific_status="conditional_scenario_not_empirical_validation",
        status="calculation_passed",cooling_scope=cfg["cooling_scope"],cooling_quantified=sum(s["cooling_fraction"] is not None for s in cooling.values()),
        manufacturing_industries=17,scenarios=[s.scenario_id for s in SCENARIOS],
        source_closure_max_m3=max_source,attribution_closure_max_kg=max_attrib,
        industrial_wastewater=False,process_steam_reduction=False,full_system_absolute_emissions_available=False,
        identified_system_effect_scope="shared WA/WTD/WCT configured responses + manufacturing RC onsite; other end-use onsite measures excluded",
        WCT_process_load_effect=("original equations: fixed same-year population-derived BOD/N; flow-dependent sludge subtraction, fossil CO2, chemicals and collection; N2O unchanged"),
        reclaimed_water_resource_constraint=("R=r_t*same-scenario wastewater; r<=1, yield=1 approximate production/delivery" if anchors else "actual=min(requested, effluent_yield*urban_sewage); conventional sources fill the shortfall"),
        reclaimed_capacity_binding_rows=sum(s["recycled_shortfall_m3"]>1e-6 for s in states),
        global_totals_rule="shared_services_delta + manufacturing_onsite; sector attribution is a decomposition only",
        treatment_baseline_change=("G_proxy inherited gross; B=(1-ell_2023)*G_proxy; G=B/(1-ell_t); source total=sector activity-G_proxy+G; y=1; distribution=G" if anchors else "bounded urban/service derivative=1 and fixed unallocated 2023 throughput; differs from raw hybrid and prior k-scaled future baseline"),
        manufacturing2060=totals,configuration=cfg,
        code_hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                     [Path(__file__),Path(__file__).with_name("linked.py")]})
    (output/"run_manifest.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    return {"output":str(output),**report}
