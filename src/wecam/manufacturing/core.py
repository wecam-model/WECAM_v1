"""MF01--MF11. SI units; savings = REF minus TECH; unknown is None, never zero.

All steam volumes are liquid-water equivalents. No adoption or eligibility is
hidden inside the single-system physics. Source and unit contracts live in io.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Mapping, Sequence

from wecam.exceptions import DataContractError


def quantity(value: float, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise DataContractError(f"Invalid {'positive' if positive else 'nonnegative'} {name}: {value}")
    return float(value)


def fraction(value: float, name: str, *, positive: bool = False) -> float:
    value = quantity(value, name, positive=positive)
    if value > 1:
        raise DataContractError(f"{name} must be within {'(0,1]' if positive else '[0,1]'}")
    return value


def signed(value: float, name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value):
        raise DataContractError(f"Nonfinite {name}")
    return float(value)


@dataclass(frozen=True)
class SteamState:
    feedwater_m3: float
    steam_m3: float
    blowdown_m3: float
    direct_m3: float
    indirect_m3: float
    loss_m3: float
    return_m3: float | None
    makeup_m3: float | None


def steam_balance(feedwater_m3: float, blowdown_fraction_F: float, direct_fraction_F: float,
                  loss_fraction_F: float, return_m3: float | None = None) -> SteamState:
    """MF01. F is feedwater, not external water; missing R leaves M unidentified."""
    f = quantity(feedwater_m3, "F")
    b, d, loss = (fraction(v, n) for v, n in
                  [(blowdown_fraction_F, "B/F"), (direct_fraction_F, "D/F"),
                   (loss_fraction_F, "L/F")])
    if b + d + loss > 1 + 1e-12:
        raise DataContractError("B/F + D/F + L/F exceeds one")
    h = max(0., f * (1 - b - d - loss))
    if return_m3 is not None:
        return_m3 = quantity(return_m3, "net qualified return R")
        if return_m3 > h + max(1e-6, f * 1e-12):
            raise DataContractError("R exceeds indirect steam H in this closed archetype")
        return_m3 = min(return_m3, h)
    return SteamState(f, f * (1-b), f*b, f*d, h, f*loss, return_m3,
                      None if return_m3 is None else f-return_m3)


def future_feedwater(steam_base_m3: float, activity_base: float, activity_future: float,
                     blowdown_fraction_F: float, psi: float = 1.) -> tuple[float, float]:
    """MF03. psi=1 explicitly freezes service intensity, without a water-policy scalar."""
    s = quantity(steam_base_m3, "base steam") * quantity(activity_future, "future activity")
    s *= quantity(psi, "background steam intensity") / quantity(activity_base, "base activity", positive=True)
    b = fraction(blowdown_fraction_F, "B/F")
    if b == 1:
        raise DataContractError("B/F must be below one to generate F from S")
    return s, s/(1-b)


def boiler_fuel_gj(state: SteamState, *, steam_h: float, blowdown_h: float,
                   makeup_h: float, return_h: float, efficiency: float,
                   density: float = 1000.) -> float:
    """Full single-pressure fuel balance used only by joint intervention states.

    MF05 extension: fuel = rho*[S(hs-hm)+B(hb-hm)-R(hr-hm)]/eta.
    This must never replace the narrow direct-steam inventory formula MF02.
    """
    if state.return_m3 is None:
        raise DataContractError("Full boiler balance requires actual net R")
    eta = fraction(efficiency, "boiler efficiency", positive=True)
    hs, hb, hm, hr = (signed(v, n) for v, n in
                      [(steam_h, "hs"), (blowdown_h, "hb"), (makeup_h, "hm"), (return_h, "hr")])
    return quantity(quantity(density, "rho", positive=True) *
                    (state.steam_m3*(hs-hm) + state.blowdown_m3*(hb-hm)
                     - state.return_m3*(hr-hm)) / (1e6*eta), "full boiler fuel")


def cooling_makeup_ratio(n0: float, n1: float) -> float:
    for n in (n0, n1):
        if not math.isfinite(n) or n <= 1:
            raise DataContractError("Cooling cycles N must exceed one")
    return (n1/(n1-1))/(n0/(n0-1))


def auxiliary_electricity(operations: Sequence[Mapping[str, float]]) -> float:
    """MF08. Each volume is the actual denominator of its paired intensity.

    Caller must convert inlet/product/side-stream water explicitly before use.
    An empty sequence represents a documented absence, not missing observations.
    """
    return sum(quantity(o["intensity_kwh_per_m3"], "auxiliary intensity") *
               quantity(o["volume_m3"], "auxiliary denominator volume") for o in operations)


@dataclass(frozen=True)
class UnitResponse:
    archetype: str
    basis_unit: str
    delta_makeup_m3: float | None
    delta_steam_m3: float | None
    delta_fuel_gj: float | None
    delta_equipment_electricity_kwh: float | None
    added_auxiliary_electricity_kwh: float | None
    missing: tuple[str, ...] = ()
    delta_feedwater_m3: float | None = None

    @property
    def delta_electricity_kwh(self) -> float | None:
        if self.delta_equipment_electricity_kwh is None or self.added_auxiliary_electricity_kwh is None:
            return None
        return self.delta_equipment_electricity_kwh-self.added_auxiliary_electricity_kwh


def evaluate_unit(archetype: str, p: Mapping[str, float]) -> UnitResponse:
    """Calculate physical old/new states before MF09 adoption mixing.

    Unknown operands propagate locally: known water can coexist with unknown
    auxiliary power, fuel carrier or carbon. All supplied absolute inputs are
    validated, even if they are not sufficient to calculate a full response.
    """
    for key, value in p.items():
        quantity(value, key)
    missing: set[str] = set()

    def have(*keys: str) -> bool:
        absent = set(keys)-p.keys()
        missing.update(absent)
        return not absent

    def diff(name: str) -> float | None:
        return p[f"old.{name}"]-p[f"new.{name}"] if have(f"old.{name}", f"new.{name}") else None

    if "old.total_electricity" in p or "new.total_electricity" in p:
        if any(k.endswith(("equipment_electricity", "auxiliary_electricity")) for k in p):
            raise DataContractError("Paired total electricity already includes auxiliary power; do not add it again")
        eq = diff("total_electricity")
        aux = 0.  # no separate increment, already inside the measured total
    else:
        if p.get("equipment_unchanged") == 1 and not any(k.endswith("equipment_electricity") for k in p):
            eq = 0.  # common unchanged power cancels; absolute pumping is not set to zero
        else:
            eq = diff("equipment_electricity")
        aux = diff("auxiliary_electricity")
        aux = -aux if aux is not None else None
    water = steam = fuel = feed = None
    rho = p.get("density", 1000.)
    quantity(rho, "density", positive=True)
    if "efficiency" in p:
        fraction(p["efficiency"], "efficiency", positive=True)
    if "eta_eff" in p:
        fraction(p["eta_eff"], "effective delivered-heat efficiency", positive=True)
    if "equipment_unchanged" in p and p["equipment_unchanged"] not in {0., 1.}:
        raise DataContractError("equipment_unchanged must be an explicit 0/1 assumption")

    if archetype == "condensate":
        for state in ("old", "new"):
            if f"{state}.return_fraction" in p:
                fraction(p[f"{state}.return_fraction"], "R/H_eligible")
        if have("old.return_fraction", "new.return_fraction"):
            water = p["new.return_fraction"]-p["old.return_fraction"]
            steam = feed = 0.  # fixed steam service and blowdown, not an imputation
            if have("old.return_h", "new.return_h", "makeup_h", "efficiency"):
                fuel = rho*(p["new.return_fraction"]*(p["new.return_h"]-p["makeup_h"])
                            -p["old.return_fraction"]*(p["old.return_h"]-p["makeup_h"]))/(1e6*p["efficiency"])
        basis = "m3_eligible_H"
    elif archetype == "cooling":
        if have("old.cycles", "new.cycles"):
            water = 1-cooling_makeup_ratio(p["old.cycles"], p["new.cycles"])
        for key in ("old.cycles", "new.cycles"):
            if key in p and p[key] <= 1:
                raise DataContractError("Cooling cycles N must exceed one")
        fuel = steam = feed = 0.  # solely cooling concentration; other heat systems unchanged
        basis = "m3_baseline_cooling_makeup"
    elif archetype == "wet_processing":
        water = diff("water")
        steam_kg = diff("steam_kg") if any(k.endswith("steam_kg") for k in p) else None
        steam = steam_kg/rho if steam_kg is not None else None
        if "old.fuel" in p or "new.fuel" in p:
            fuel = diff("fuel")  # priority 1, no secondary steam/heat credit
        elif steam_kg is not None:
            if have("kappa"):
                fuel = steam_kg*p["kappa"]
        else:
            # Each heated stage has its own volume and enthalpy lift.
            stages = sorted({k.split(".")[1] for k in p if k.startswith(("old.stage_", "new.stage_"))})
            if stages:
                q = 0.
                complete = True
                for stage in stages:
                    keys = [f"{z}.{stage}.{v}" for z in ("old", "new") for v in ("volume", "delta_h")]
                    if have(*keys):
                        q += p[keys[0]]*p[keys[1]]-p[keys[2]]*p[keys[3]]
                    else:
                        complete = False
                if complete and have("eta_eff"):
                    fuel = rho*q/(1e6*p["eta_eff"])
            else:
                missing.add("paired_fuel_or_steam_or_stage_heat")
        basis = "t_qualified_product"
    elif archetype == "joint_steam":
        keys = [f"{z}.{k}" for z in ("old", "new") for k in
                ("steam", "blowdown_fraction_F", "direct", "loss_fraction_F", "eligible_H_fraction", "return_fraction", "return_h")]
        if have(*keys, "steam_h", "blowdown_h", "makeup_h", "efficiency"):
            states = []
            for z in ("old", "new"):
                b = fraction(p[f"{z}.blowdown_fraction_F"], "B/F")
                if b == 1:
                    raise DataContractError("Joint state requires B/F < 1")
                f = p[f"{z}.steam"]/(1-b)
                direct = p[f"{z}.direct"]
                if f == 0 and direct != 0:
                    raise DataContractError("Positive D in zero-feedwater state")
                state = steam_balance(f, b, direct/f if f else 0., p[f"{z}.loss_fraction_F"])
                r = state.indirect_m3*fraction(p[f"{z}.eligible_H_fraction"], "eligible/H")
                r *= fraction(p[f"{z}.return_fraction"], "R/eligible H")
                states.append(replace(state, return_m3=r, makeup_m3=f-r))
            old, new = states
            water = old.makeup_m3-new.makeup_m3
            steam, feed = old.steam_m3-new.steam_m3, old.feedwater_m3-new.feedwater_m3
            fuels = [boiler_fuel_gj(s, steam_h=p["steam_h"], blowdown_h=p["blowdown_h"],
                                   makeup_h=p["makeup_h"], return_h=p[f"{z}.return_h"],
                                   efficiency=p["efficiency"], density=rho)
                     for z, s in zip(("old", "new"), states)]
            fuel = fuels[0]-fuels[1]
        basis = "system"
    else:
        raise DataContractError(f"Unknown manufacturing archetype {archetype}")
    return UnitResponse(archetype, basis, water, steam, fuel, eq, aux,
                        tuple(sorted(missing)), feed)


def mix_response(unit: UnitResponse, eligible_quantity: float, adoption_ref: float,
                  adoption_tech: float) -> UnitResponse:
    """MF09. Eligible quantity and deployment each enter exactly once."""
    scale = quantity(eligible_quantity, "eligible base") * (
        fraction(adoption_tech, "TECH adoption")-fraction(adoption_ref, "REF adoption"))
    def scaled(value):
        # No implementation change is a known zero even when performance is missing.
        return 0. if scale == 0 else (None if value is None else value*scale)
    return replace(unit, delta_makeup_m3=scaled(unit.delta_makeup_m3),
                   delta_steam_m3=scaled(unit.delta_steam_m3), delta_fuel_gj=scaled(unit.delta_fuel_gj),
                   delta_equipment_electricity_kwh=scaled(unit.delta_equipment_electricity_kwh),
                   added_auxiliary_electricity_kwh=scaled(unit.added_auxiliary_electricity_kwh),
                   delta_feedwater_m3=scaled(unit.delta_feedwater_m3))


def net_emissions(fuel_savings_gj: Mapping[str, float | None], fuel_factors: Mapping[str, float],
                   electricity_savings_kwh: float | None, grid_factor: float | None,
                   other_identified_kg: float = 0.) -> float | None:
    """MF10. Carrier-resolved supply inputs; negative net reductions are retained."""
    result = signed(other_identified_kg, "other identified carbon")
    for carrier, saving in fuel_savings_gj.items():
        if saving is None:
            return None
        signed(saving, "fuel saving")
        if saving != 0:
            if carrier not in fuel_factors:
                return None
            result += saving*quantity(fuel_factors[carrier], "fuel emission factor")
    if grid_factor is not None and quantity(grid_factor, "grid emission factor") == 0:
        return result  # unknown auxiliary electricity has zero carbon effect at an explicit zero grid EF
    if electricity_savings_kwh is None:
        return None
    signed(electricity_savings_kwh, "electricity saving")
    if electricity_savings_kwh != 0:
        if grid_factor is None:
            return None
        result += electricity_savings_kwh*quantity(grid_factor, "grid emission factor")
    return result


def break_even_electricity(other_identified_carbon_kg: float, grid_factor: float) -> dict[str, float | str | None]:
    """B excludes the unknown auxiliary increment; a negative threshold is meaningful."""
    b = signed(other_identified_carbon_kg, "B")
    ef = quantity(grid_factor, "grid emission factor")
    if ef == 0:
        return {"threshold_kwh": None, "status": "grid_zero_positive" if b > 0 else
                ("grid_zero_neutral" if b == 0 else "grid_zero_negative")}
    return {"threshold_kwh": b/ef, "status": "conditional"}


def target_diagnostic(external_ref_m3: float, target_fraction: float,
                       identified_saving_m3: float, *, coverage_complete: bool) -> dict[str, float | str | None]:
    """MF11. Unidentified water never receives an invented energy/carbon value."""
    target = quantity(external_ref_m3, "external REF water") * fraction(target_fraction, "water target")
    saving = signed(identified_saving_m3, "identified external water saving")
    return {"target_saving_m3": target, "identified_saving_m3": saving,
            "unidentified_gap_m3": max(0., target-saving), "excess_m3": max(0., saving-target),
            "identified_target_coverage": saving/target if target else None,
            "coverage_status": "complete" if coverage_complete else "partial_identification",
            "gap_energy_gj": None, "gap_carbon_kg": None,
            "full_system_carbon_kg": None}
