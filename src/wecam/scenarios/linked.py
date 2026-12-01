"""Conditional RC responses and one shared water-service ledger.

Savings are REF minus WS. Stage flows describe repeated services on the same
water and must never be added to end-use withdrawal savings. Unknown cooling
coverage and agricultural return flows remain explicit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from wecam.exceptions import DataContractError
from wecam.manufacturing.core import cooling_makeup_ratio, fraction, quantity, steam_balance


SECTORS = ("agriculture", "manufacturing", "excluded_industry", "power",
           "household_urban", "household_rural", "service", "other")




def manufacturing_rc(water_m3: float, feedwater_fraction: float, direct_fraction_F: float,
                     cooling_fraction_W: float | None, *, progress: float,
                     return_increment_H: float = .1, effective_cooling_share: float = .5,
                     return_fraction_H: float | None = None,
                     blowdown_fraction_P: float = .06, loss_fraction_P: float = .015,
                     return_temperature: float = 80., makeup_temperature: float = 25.,
                     efficiency: float = .76345, pressure_MPa: float = .3,
                     pump_efficiency: float = .7, cooling_aux_kwh_saved_m3: float = .1,
                     cycles_ref: float = 3., cycles_ws: float = 6.) -> dict:
    w = quantity(water_m3, "external withdrawal")
    f = w * fraction(feedwater_fraction, "F/W")
    bP = quantity(blowdown_fraction_P, "B/P")
    lP = quantity(loss_fraction_P, "L/P")
    denom = 1+bP+lP
    state = steam_balance(f, bP/denom, direct_fraction_F, lP/denom)
    g = quantity(progress, "deployment progress")
    if g > 1+1e-12:raise DataContractError("Deployment progress exceeds one")
    g = min(g,1.) # workbook roundoff at the endpoint, not a deployment correction
    x = fraction(return_increment_H, "additional return/H") * g
    phi = fraction(effective_cooling_share, "effective cooling fraction") * g
    new_return = x * state.indirect_m3
    conditional = return_fraction_H is None
    if not conditional:
        r0 = fraction(return_fraction_H, "R0/H")
        new_return = min(new_return, (1-r0)*state.indirect_m3)
    c = None if cooling_fraction_W is None else fraction(cooling_fraction_W, "C/W")
    # Unknown is excluded from identified totals, but retained in the coverage ledger.
    cool_saved = 0. if c is None else w*c*phi*(1-cooling_makeup_ratio(cycles_ref, cycles_ws))
    eta = fraction(efficiency, "boiler efficiency", positive=True)
    pe = fraction(pump_efficiency, "pump efficiency", positive=True)
    if return_temperature < makeup_temperature:
        raise DataContractError("Return temperature is below makeup temperature")
    heat = new_return * 1000*4.18*(return_temperature-makeup_temperature)/(1e6*eta)
    added = new_return * quantity(pressure_MPa, "return pressure")/(3.6*pe)
    added += cool_saved * quantity(cooling_aux_kwh_saved_m3, "cooling auxiliary power")
    if new_return+cool_saved > w+max(1e-6, w*1e-12):
        raise DataContractError("Identified external water saving exceeds intake")
    return dict(F_m3=f, D_m3=state.direct_m3, H_m3=state.indirect_m3,
                B_m3=state.blowdown_m3, L_m3=state.loss_m3,
                delta_F_m3=0., delta_D_m3=0., delta_H_m3=0.,
                return_saved_m3=new_return, cooling_saved_m3=cool_saved,
                water_saved_m3=new_return+cool_saved, heat_saved_GJ=heat,
                auxiliary_added_kwh=added, cooling_quantified=c is not None,
                return_headroom_conditional=conditional,
                required_r0_upper_bound=1-x)


@dataclass(frozen=True)
class ServiceParameters:
    lambda_surface: float
    storage_share: float
    lifting_share: float
    industrial_treatment_derivative: float
    unallocated_treatment_m3: float
    sewage_return_fraction: float
    fixed_sewage_inflow_m3: float
    ei_storage: float
    ei_lifting: float
    ei_ground_elc: float
    ei_ground_oil_GJ: float
    ei_treatment: float
    ei_distribution: float
    ei_collection: float
    ei_sewage_treatment: float
    ei_recycled: float = 0.
    ei_desalinated_elc: float = 0.
    ei_desalinated_coal_GJ: float = 0.
    ei_rain: float = 0.
    ei_transfer: float = 0.
    ground_electric_share: float = .76
    sewage_hydraulic_energy_fraction: float = .5
    effluent_yield: float = 1.
    sewage_ch4_kgco2e_m3: float = 0.
    sewage_n2o_kgco2e_m3: float = 0.
    sewage_fossil_kgco2_m3: float = 0.
    sewage_chemical_kgco2e_m3: float = 0.
    collection_direct_kgco2e_m3: float = 0.
    sewage_tow_plant_kg: float | None = None
    sewage_sludge_bod_kg_m3: float = 0.
    sewage_ch4_kgco2e_kgBOD: float = 0.
    sewage_n2o_fixed_kgco2e: float | None = None

    def __post_init__(self):
        for name, value in self.__dict__.items():
            if value is not None:
                quantity(value, name)
        if (self.sewage_tow_plant_kg is None) != (self.sewage_n2o_fixed_kgco2e is None):
            raise DataContractError("Original sewage formulas require both BOD and nitrogen reference loads")
        for name in ("lambda_surface", "storage_share", "lifting_share",
                     "industrial_treatment_derivative", "sewage_return_fraction",
                     "ground_electric_share", "sewage_hydraulic_energy_fraction", "effluent_yield"):
            fraction(getattr(self, name), name)
        if self.storage_share+self.lifting_share > 1+1e-12:
            raise DataContractError("Surface abstraction fractions exceed one")


def service_state(withdrawals: Mapping[str, float], *, recycled: float, desalinated: float,
                  rain: float, transfer: float, parameters: ServiceParameters,
                  reference_sewage_m3: float | None = None,
                  recycled_fraction: float | None = None,
                  leakage_fraction: float | None = None,
                  anchor_leakage_fraction: float = 0.) -> dict:
    """Compute each global stage once. No industrial sewage is introduced.

    Conventional public supply uses a bounded marginal allocation, with the
    unallocated anchor throughput frozen. Transfer is a process, not a third
    mutually exclusive source. Population-derived BOD/N loads are fixed
    within each province-year; flow-dependent terms respond to water use.
    """
    if set(withdrawals) != set(SECTORS):
        raise DataContractError("The shared ledger requires every registered sector exactly once")
    w = {k: quantity(v, k) for k, v in withdrawals.items()}
    rec, des, rain, transfer = (quantity(v, n) for v, n in
                               [(recycled, "recycled"), (desalinated, "desalinated"),
                                (rain, "rain"), (transfer, "transfer process")])
    p = parameters
    sewage = p.fixed_sewage_inflow_m3+p.sewage_return_fraction*(w["household_urban"]+w["service"])
    # Urban reclaimed-water supply must be supported by the same reduced
    # wastewater stream. A shortfall is supplied by the conventional partition.
    # Yield=1 is an explicit upper-bound scenario, not observed plant recovery.
    if recycled_fraction is not None:
        rec = fraction(recycled_fraction, "reclaimed / treated wastewater") * sewage
    requested_rec=rec
    available_rec=p.effluent_yield*sewage
    rec=min(rec,available_rec)
    sector_total = math.fsum(w.values())
    gross_proxy = (p.unallocated_treatment_m3 + p.industrial_treatment_derivative *
                   (w["manufacturing"]+w["excluded_industry"]) + w["household_urban"]+w["service"])
    # The inherited public-treatment proxy is already gross. Replace that
    # component in the source account; never add ell*G again to sector_total.
    # At ell_t=ell_2023 both G and total reproduce their inherited anchors.
    treated = gross_proxy
    total = sector_total
    extra = {}
    if leakage_fraction is not None:
        ell = fraction(leakage_fraction, "physical leakage / gross public supply")
        ell0 = fraction(anchor_leakage_fraction, "anchor physical leakage")
        if ell >= 1 or ell0 >= 1:
            raise DataContractError("Physical leakage must be below one")
        public_net = (1-ell0)*gross_proxy
        treated = public_net/(1-ell)
        total = sector_total-gross_proxy+treated
        extra = dict(sector_activity_water_m3=sector_total,
            inherited_public_gross_proxy_m3=gross_proxy,
            public_effective_supply_m3=public_net,
            public_physical_loss_m3=ell*treated, public_leakage_fraction=ell,
            anchor_leakage_fraction=ell0,
            nonpublic_source_remainder_m3=sector_total-gross_proxy,
            net_service_account_m3=sector_total-gross_proxy+public_net,
            public_balance_residual_m3=treated-public_net-ell*treated)
    natural = total-rec-des-rain
    if natural < -1e-6:
        raise DataContractError("Unconventional sources exceed external withdrawal")
    sw = natural*p.lambda_surface
    gw = natural-sw
    if treated > total+max(1e-6, total*1e-12):
        raise DataContractError("Conventional public treatment exceeds all withdrawal")
    refq = sewage if reference_sewage_m3 is None else quantity(reference_sewage_m3, "reference sewage")
    # The paper profile uses the full flow-dependent energy response.
    sewage_energy = p.ei_sewage_treatment * (p.sewage_hydraulic_energy_fraction*sewage +
                                           (1-p.sewage_hydraulic_energy_fraction)*refq)
    if p.sewage_tow_plant_kg is None:
        ch4 = sewage*p.sewage_ch4_kgco2e_m3
        n2o = sewage*p.sewage_n2o_kgco2e_m3
    else:
        ch4 = max(p.sewage_tow_plant_kg-sewage*p.sewage_sludge_bod_kg_m3,0.)*p.sewage_ch4_kgco2e_kgBOD
        n2o = p.sewage_n2o_fixed_kgco2e
    return dict(external_withdrawal_m3=total, surface_m3=sw, groundwater_m3=gw,
                recycled_m3=rec, desalinated_m3=des, rain_m3=rain, transfer_process_m3=transfer,
                recycled_requested_m3=requested_rec, recycled_available_m3=available_rec,
                recycled_shortfall_m3=requested_rec-rec,
                treatment_m3=treated, distribution_m3=treated, sewage_m3=sewage,
                source_residual_m3=sw+gw+rec+des+rain-total,
                WA_elc_kwh=sw*(p.storage_share*p.ei_storage+p.lifting_share*p.ei_lifting)+
                           gw*p.ground_electric_share*p.ei_ground_elc,
                WA_oil_GJ=gw*(1-p.ground_electric_share)*p.ei_ground_oil_GJ,
                WA_transfer_kwh=transfer*p.ei_transfer,
                WTD_treatment_kwh=treated*p.ei_treatment,
                WTD_distribution_kwh=treated*p.ei_distribution,
                WTD_alternative_kwh=rec*p.ei_recycled+des*p.ei_desalinated_elc+rain*p.ei_rain,
                WTD_desalinated_coal_GJ=des*p.ei_desalinated_coal_GJ,
                WCT_collection_kwh=sewage*p.ei_collection,
                WCT_treatment_kwh=sewage_energy,
                WCT_ch4_kgco2e=ch4,
                WCT_n2o_kgco2e=n2o,
                WCT_fossil_kgco2=sewage*p.sewage_fossil_kgco2_m3,
                WCT_chemical_kgco2e=sewage*p.sewage_chemical_kgco2e_m3,
                WCT_collection_direct_kgco2e=sewage*p.collection_direct_kgco2e_m3,
                **extra)


def service_delta(ref: Mapping[str, float], ws: Mapping[str, float], grid_ef: float,
                  oil_ef: float = 71.1) -> dict:
    grid = quantity(grid_ef, "grid factor")
    result = {"delta_"+k: ref[k]-ws[k] for k in ref}
    result["WA_saved_kg"] = (result["delta_WA_elc_kwh"]+result["delta_WA_transfer_kwh"])*grid+result["delta_WA_oil_GJ"]*oil_ef
    result["WTD_saved_kg"] = (result["delta_WTD_treatment_kwh"]+result["delta_WTD_distribution_kwh"]+
                             result["delta_WTD_alternative_kwh"])*grid+result["delta_WTD_desalinated_coal_GJ"]*87.3
    result["WCT_energy_saved_kg"] = (result["delta_WCT_collection_kwh"]+result["delta_WCT_treatment_kwh"])*grid
    result["WCT_process_load_saved_kg"] = sum(result["delta_"+k] for k in
        ("WCT_ch4_kgco2e","WCT_n2o_kgco2e","WCT_fossil_kgco2","WCT_chemical_kgco2e","WCT_collection_direct_kgco2e"))
    result["shared_services_saved_kg"] = sum(result[k] for k in
        ("WA_saved_kg", "WTD_saved_kg", "WCT_energy_saved_kg", "WCT_process_load_saved_kg"))
    return result


def agricultural_remainder(irrigation_m3: float, efficiency: float,
                           return_share_of_remainder: float | None = None) -> dict:
    irrigation = quantity(irrigation_m3, "irrigation withdrawal")
    effective = irrigation*fraction(efficiency, "irrigation efficiency")
    remainder = irrigation-effective
    return dict(effective_irrigation_m3=effective, remainder_m3=remainder,
                return_flow_m3=None if return_share_of_remainder is None else
                remainder*fraction(return_share_of_remainder, "return/remainder"),
                return_flow_lower_m3=0., return_flow_upper_m3=remainder)
