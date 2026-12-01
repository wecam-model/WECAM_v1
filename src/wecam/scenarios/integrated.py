"""Integrated RC mitigation with one shared service ledger and existing end uses.

Versioned configurations can use the manuscript accounting definition
WS = REF - all intervention reductions. Older configurations retain their
separate-inventory replay so archived results remain reproducible.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from wecam import __version__
from wecam.exceptions import ConfigurationError, DataContractError
from wecam.data_io.files import next_run_directory
from .linked_pipeline import _rows, _write, load_linked_config, run_linked

FUEL_FACTORS = {"COA": 87.3, "GAS": 54.3, "OIL": 71.1, "BIO": 0., "SOL": 0.}


def account_ws(ws_before_return_credit, return_heat_credit, method):
    """Credit recovered heat once; accept scalars or paired NumPy arrays."""
    if method == "baseline_minus_mitigation":
        return ws_before_return_credit - return_heat_credit
    raise ConfigurationError(f"Unknown WS emissions accounting method: {method}")


def energy_carbon(energy_gj: float, carrier: str, grid: float) -> float:
    if carrier == "ELC":
        return energy_gj / .0036 * grid
    if carrier not in FUEL_FACTORS:
        raise DataContractError(f"Unidentified carrier {carrier}")
    return energy_gj * FUEL_FACTORS[carrier]


def shared_carbon(state, grid):
    """Each global process appears exactly once; sector credits are excluded."""
    wa = (state["WA_elc_kwh"] + state["WA_transfer_kwh"]) * grid + state["WA_oil_GJ"] * 71.1
    wtd = sum(state[k] for k in ("WTD_treatment_kwh", "WTD_distribution_kwh", "WTD_alternative_kwh")) * grid
    wtd += state["WTD_desalinated_coal_GJ"] * 87.3
    wct = (state["WCT_collection_kwh"] + state["WCT_treatment_kwh"]) * grid
    wct += sum(state[k] for k in ("WCT_ch4_kgco2e", "WCT_n2o_kgco2e", "WCT_fossil_kgco2",
                                 "WCT_chemical_kgco2e", "WCT_collection_direct_kgco2e"))
    return {"WA": wa, "WTD": wtd, "WCT": wct}


def terminal_sector(process, group):
    if process.startswith("WU_1_"):
        return "agriculture"
    if process == "WU_2_18":
        return "power"
    if process.startswith("WU_3_"):
        return "household_" + group
    if process.startswith("WU_4_"):
        return "service"
    raise DataContractError(f"Unexpected terminal process: {process}")


def run_integrated(config_path, output_override=None):
    root, cfg, inputs, output = load_linked_config(config_path)
    if output_override is None:
        output = next_run_directory(output)
    accounting = cfg["ws_accounting"]
    profile = cfg["profile"]
    if profile not in {"future"}:
        raise ConfigurationError("Unsupported integrated RC profile")
    cooling_scopes = {"three_industries"}
    if cfg["cooling_scope"] not in cooling_scopes:
        raise ConfigurationError(f"Unsupported manufacturing cooling scope for {profile}")
    if cfg["sewage_hydraulic_energy_fraction"] != 1.:
        raise ConfigurationError("Integrated sewage energy must use the original fully flow-based equation")
    if output_override is not None:
        output = Path(output_override).resolve()
        if not output.is_relative_to(root) or output == root:
            raise ConfigurationError("Integrated output must remain inside the model project")
    if output.exists():
        raise DataContractError(f"Immutable output exists: {output}")
    shared = run_linked(config_path, output / "shared")
    grid = {(r["energy_path"], r["province"], int(r["year"])): float(r["grid_ef"])
            for r in _rows(inputs / "grid.csv")}
    water = {(r["province"], int(r["year"])): r for r in _rows(inputs / "province_year.csv")}
    # Group independent end uses without ever summing their replicated fuel rows
    # as withdrawal. Each process/component/group water volume counts once.
    terminal = defaultdict(float)
    component_water = {}
    weights = defaultdict(float)
    energy_rows = []
    for r in _rows(inputs / "terminal_inputs.csv"):
        scenario, p, y = r["scenario_id"], r["province"], int(r["year"])
        process, group, c = r["process_id"], r["population_group"], r["carrier"]
        w, ei, share = (float(r[k]) for k in ("water_m3", "intensity_GJ_m3", "energy_share"))
        if min(w, ei, share) < 0 or not all(math.isfinite(v) for v in (w, ei, share)):
            raise DataContractError("Invalid terminal response")
        key = (scenario, p, y, process, r["component"], group)
        if key in component_water and component_water[key] != w:
            raise DataContractError("Fuel rows disagree about end-use water")
        component_water[key] = w
        weights[key] += share
        sector = terminal_sector(process, group)
        energy = w * ei * share
        carbon = energy_carbon(energy, c, grid[(scenario.split("_")[0], p, y)])
        terminal[(scenario, p, y, sector)] += carbon
        energy_rows.append(dict(**r, energy_GJ=energy, emissions_kgCO2e=carbon))
    if any(not math.isclose(v, 1., abs_tol=1e-9) for v in weights.values()):
        raise DataContractError("Terminal carrier shares do not close")
    bound_water = defaultdict(float)
    for (scenario, p, y, process, component, group), w in component_water.items():
        bound_water[(scenario, p, y, terminal_sector(process, group))] += w
    max_water_relative = 0.
    for (scenario, p, y, sector), volume in bound_water.items():
        policy = scenario.split("_")[1]
        water_scope = "irrigation" if sector == "agriculture" else sector
        expected = float(water[(p, y)][policy + "_" + water_scope + "_m3"])
        error = abs(volume - expected) / max(1., expected)
        max_water_relative = max(max_water_relative, error)
        if error > 1e-9:
            raise DataContractError(f"Terminal water disconnected from shared ledger: {scenario}/{p}/{y}/{sector}: {volume}/{expected}")
    _write(output / "terminal_energy_emissions.csv", energy_rows)
    energy_rows.clear()
    _write(output / "terminal_sector_emissions.csv", [dict(scenario_id=s, province=p, year=y, sector=z,
        emissions_kgCO2e=v) for (s,p,y,z),v in sorted(terminal.items())])
    states = {}
    for r in _rows(output / "shared/shared_stage_states.csv"):
        key = r["scenario_id"], r["province"], int(r["year"])
        states[key] = {k: float(v) for k,v in r.items() if k not in {"scenario_id", "province", "year"}}
    # Absolute comparison uses only the inherited direct-steam allocation and
    # the original three cooling inventories. Their service is fixed REF/WS.
    # Cooling baselines outside those three subsectors are unavailable.
    audit_path = root / "data/manufacturing/baseline.csv"
    audit = {(r["province"], r["industry"]): r for r in _rows(audit_path)}
    params = {r["industry"]: r for r in json.loads((inputs / "manufacturing_parameters.json").read_text(encoding="utf-8"))}
    mix = defaultdict(dict)
    for r in _rows(inputs / "heat_mix.csv"):
        mix[(r["energy_path"], r["industry"], int(r["year"]))][r["carrier"]] = float(r["share"])
    mf_inventory, mf_onsite, return_heat = defaultdict(float), defaultdict(float), defaultdict(float)
    for r in _rows(output / "shared/manufacturing_response.csv"):
        path, p, y, i = r["energy_path"], r["province"], int(r["year"]), r["industry"]
        a, shares, ef = audit[(p,i)], mix[(path,i,y)], grid[(path,p,y)]
        energy = 1000. * float(r["D_m3"]) * (float(a["steam_enthalpy_kJ_kg"]) - float(a["feedwater_enthalpy_kJ_kg"])) / (1e6 * float(a["boiler_efficiency"]))
        base = sum(energy_carbon(energy * v, c, ef) for c,v in shares.items())
        if params[i]["cooling_water_share"] is not None:
            base += float(r["external_ref_m3"]) * params[i]["cooling_water_share"] * float(a["cooling_intensity_kWh_m3"]) * ef
        aux = float(r["auxiliary_added_kwh"]) * ef
        mf_inventory[(path+"_REF",p,y)] += base
        mf_inventory[(path+"_WS",p,y)] += base + aux
        mf_onsite[(path,p,y)] += float(r["onsite_saved_kg"])
        return_heat[(path,p,y)] += float(r["onsite_saved_kg"]) + aux
    provincial, national, paired = [], defaultdict(lambda: defaultdict(float)), []
    sectors = ("agriculture", "power", "household_urban", "household_rural", "service")
    absolute = {}
    for (s,p,y), state in states.items():
        stage = shared_carbon(state, grid[(s.split("_")[0],p,y)])
        fields = {"shared_"+k+"_kgCO2e": v for k,v in stage.items()}
        fields.update({k+"_enduse_kgCO2e": terminal[(s,p,y,k)] for k in sectors})
        fields["manufacturing_D_original3cooling_aux_kgCO2e"] = mf_inventory[(s,p,y)]
        if s.endswith("_WS"):
            fields["manufacturing_D_original3cooling_aux_kgCO2e"] = account_ws(
                fields["manufacturing_D_original3cooling_aux_kgCO2e"],
                return_heat[(s.split("_")[0],p,y)], accounting)
        total = math.fsum(fields.values())
        fields["inherited_boundary_identified_inventory_kgCO2e"] = total
        absolute[(s,p,y)] = fields
        provincial.append(dict(scenario_id=s,province=p,year=y,**fields))
        for k,v in fields.items(): national[(s,y)][k] += v
        national[(s,y)]["external_withdrawal_m3"] += state["external_withdrawal_m3"]
        if cfg["profile"] in {"future"}:
            for k in ("public_effective_supply_m3","public_physical_loss_m3","treatment_m3",
                      "distribution_m3","sewage_m3","recycled_m3","surface_m3","groundwater_m3"):
                national[(s,y)][k] += state[k]
    max_bridge = 0.
    for path in ("BAU","NDC","CN"):
      for p,y in water:
        ref,ws = absolute[(path+"_REF",p,y)], absolute[(path+"_WS",p,y)]
        fields = {k.replace("_kgCO2e", "_saved_kgCO2e"): ref[k]-ws[k] for k in ref}
        terminal_saved = sum(terminal[(path+"_REF",p,y,z)]-terminal[(path+"_WS",p,y,z)] for z in sectors)
        shared_saved = sum(ref["shared_"+z+"_kgCO2e"]-ws["shared_"+z+"_kgCO2e"] for z in ("WA","WTD","WCT"))
        tech = terminal_saved + shared_saved + mf_onsite[(path,p,y)]
        inventory_delta = ref["inherited_boundary_identified_inventory_kgCO2e"]-ws["inherited_boundary_identified_inventory_kgCO2e"]
        separate_credit = 0.
        bridge = abs(tech-inventory_delta-separate_credit)
        max_bridge = max(max_bridge,bridge)
        fields.update(manufacturing_RC_onsite_saved_kgCO2e=mf_onsite[(path,p,y)],
            return_heat_boundary_extension_saved_kgCO2e=return_heat[(path,p,y)],
            full_technical_net_saved_kgCO2e=tech,
            external_water_saved_m3=states[(path+"_REF",p,y)]["external_withdrawal_m3"]-states[(path+"_WS",p,y)]["external_withdrawal_m3"])
        paired.append(dict(energy_path=path,province=p,year=y,**fields))
        for policy in ("REF","WS"):
            for k,v in fields.items(): national[(path+"_"+policy,y)][k] += v if policy=="WS" else 0.
    if max_bridge>1e-3:
        raise DataContractError("Technical/inventory boundary bridge failed closure")
    _write(output / "provincial_identified_inventory.csv", provincial)
    _write(output / "paired_integrated_effects.csv", paired)
    national_rows=[dict(scenario_id=s,year=y,**v) for (s,y),v in sorted(national.items())]
    _write(output / "national_six.csv", national_rows)
    comparison=[]
    for path in ("BAU","NDC","CN"):
        ws = national[(path+"_WS",2060)]
        mf=shared["manufacturing2060"][path]
        comparison.append(dict(energy_path=path,year=2060,
            water_saved_1e8m3=ws["external_water_saved_m3"]/1e8,
            manufacturing_water_saved_1e8m3=mf["water_saved_m3"]/1e8,
            manufacturing_onsite_net_MtCO2=mf["onsite_saved_kg"]/1e9,
            manufacturing_with_marginal_upstream_MtCO2=mf["manufacturing_linked_saved_kg"]/1e9,
            full_technical_net_MtCO2e=ws["full_technical_net_saved_kgCO2e"]/1e9,
            identified_inventory_REF_MtCO2e=national[(path+"_REF",2060)]["inherited_boundary_identified_inventory_kgCO2e"]/1e9,
            identified_inventory_WS_MtCO2e=ws["inherited_boundary_identified_inventory_kgCO2e"]/1e9,
            return_heat_extension_MtCO2=ws["return_heat_boundary_extension_saved_kgCO2e"]/1e9))
    _write(output / "comparison2060.csv", comparison)
    report=dict(model_version=__version__,profile=cfg["profile"],status="calculation_passed",scientific_status="conditional_scenario_not_empirical_validation",
        WCT_method=shared["WCT_process_load_effect"],
        manufacturing_industries=shared["manufacturing_industries"],cooling_scope=cfg["cooling_scope"],
        cooling_quantified=shared["cooling_quantified"],industrial_wastewater=False,process_steam_reduction=False,
        full_expanded_absolute_emissions_available=False,
        ws_accounting=accounting,
        absolute_inventory_scope=("REF minus M1-M10 net reductions; recovered heat credited once to WU manufacturing"),
        full_technical_delta_scope="RC full return-heat net effect + existing nonmanufacturing end-use delta + single shared WA/WTD/WCT delta",
        unavailable_absolute_components="indirect-steam/complete boiler baseline and cooling baselines outside the original three subsectors; unknown actual R0",
        agriculture_enduse_scope="existing field pressurization on irrigation; other agricultural withdrawal remains in shared WA but has no quantified WU energy",
        boundary_bridge=("WS = REF - full technical net reduction; return heat is already included, not added again"),
        enduse_water_closure_max_relative=max_water_relative,boundary_bridge_max_kg=max_bridge,
        source_closure_max_m3=shared["source_closure_max_m3"],attribution_closure_max_kg=shared["attribution_closure_max_kg"],
        comparison2060=comparison,manufacturing2060=shared["manufacturing2060"],
        baseline_audit_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest(),configuration=cfg,
        code_hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),Path(__file__).with_name("linked_pipeline.py"),Path(__file__).with_name("linked.py")]})
    (output / "run_manifest.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    return {"output":str(output),**report}
