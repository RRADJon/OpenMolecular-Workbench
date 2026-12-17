#@title 7 — Reuse original user pyPBPK equations (unchanged)
import numpy as np
from scipy.integrate import solve_ivp

#Tissue Composition Data ---
tissue_composition = {
    "liver":    {"f_w": 0.72, "f_nl": 0.02, "f_ph": 0.025, "f_p": 0.18, "pH": 7.2},
    "muscle":   {"f_w": 0.76, "f_nl": 0.01, "f_ph": 0.01,  "f_p": 0.18, "pH": 7.0},
    "adipose":  {"f_w": 0.15, "f_nl": 0.79, "f_ph": 0.002, "f_p": 0.04, "pH": 7.4},
    "brain":    {"f_w": 0.77, "f_nl": 0.05, "f_ph": 0.04,  "f_p": 0.10, "pH": 7.1},
    "kidney":   {"f_w": 0.77, "f_nl": 0.01, "f_ph": 0.02,  "f_p": 0.18, "pH": 7.2},
    "stomach":  {"f_w": 0.72, "f_nl": 0.02, "f_ph": 0.02,  "f_p": 0.18, "pH": 7.2},
    "duodenum": {"f_w": 0.74, "f_nl": 0.02, "f_ph": 0.02,  "f_p": 0.16, "pH": 7.2},
    "jejunum":  {"f_w": 0.74, "f_nl": 0.02, "f_ph": 0.02,  "f_p": 0.16, "pH": 7.2},
    "ileum":    {"f_w": 0.74, "f_nl": 0.02, "f_ph": 0.02,  "f_p": 0.16, "pH": 7.2},
}

#Physiological & Model Functions ---

def kp_rodgers_rowland(drug, tissue_name):
    """Original tissue-composition estimate, used as a REFERENCE Kp only.

    This is not a full Rodgers–Rowland tissue binding model. Reference Kp is
    multiplied by (fu/reference_fu)^exponent. Higher fu increases tissue:blood
    partition when unbound tissue affinity is assumed fixed.
    """
    if tissue_name not in tissue_composition:
        k_ref = 1.2
    else:
        comp = tissue_composition[tissue_name]
        logP = drug['physchem']['logP']
        pKa = drug['physchem'].get('pKa')
        is_base = drug['physchem'].get('is_base', True)
        partition = 10 ** float(np.clip(logP, -4, 6))
        if pKa is not None:
            if is_base:
                charge_ratio = (1 + 10 ** (pKa - comp['pH'])) / (1 + 10 ** (pKa - 7.4))
            else:
                charge_ratio = (1 + 10 ** (comp['pH'] - pKa)) / (1 + 10 ** (7.4 - pKa))
        else:
            charge_ratio = 1.0
        k_ref = comp['f_w'] * charge_ratio + comp['f_nl'] * partition + comp['f_ph'] * partition * 0.3 + comp['f_p'] * 0.05
    scale = (drug['fu'] / drug['reference_fu']) ** drug['kp_fu_exponent']
    return max(1e-5, float(k_ref) * float(np.clip(scale, drug['min_kp_scale'], drug['max_kp_scale'])))


def coupled_clearance_parameters(phys, drug):
    """All flows/clearances in L/h; fu_b = unbound plasma / total blood."""
    fu_b = float(drug['fu']) / float(drug['Rbp'])
    Qh = float(phys['organs']['liver']['Q']) + sum(float(phys['organs'][v]['Q']) for v in GI_segments)
    cl_int_h = drug['CL_liver_ml_min_kg'] * phys['weight'] * 60 / 1000
    hepatic_extraction = fu_b * cl_int_h / (Qh + fu_b * cl_int_h) if (Qh + fu_b * cl_int_h) > 0 else 0
    gfr = drug['gfr_ml_min_kg'] * phys['weight'] * 60 / 1000
    cl_secretory = (drug['CL_kidney_ml_min_kg'] * phys['weight'] * 60 / 1000 if drug['enable_renal_secretion'] else 0)
    cl_renal = fu_b * (gfr + cl_secretory)
    return {'hepatic_extraction':hepatic_extraction,'hepatic_clearance_blood_L_h':Qh*hepatic_extraction,
            'renal_clearance_blood_L_h':cl_renal,'fu_b':fu_b}

def calculate_effective_mw(base_mw, n_f=0, n_cl=0, n_br=0, n_i=0):
    halogens = {'F': 18.99, 'Cl': 35.45, 'Br': 79.90, 'I': 126.90}
    return base_mw + (n_f * halogens['F']) + (n_cl * halogens['Cl']) + \
           (n_br * halogens['Br']) + (n_i * halogens['I'])

def blood_to_plasma_ratio(logP):
    """
    Simple empirical approximation.
    PK-Sim typically ranges 0.8–1.4 for most drugs.
    """
    return max(0.6, 1.0 + 0.4 * logP)

def get_fixed_physiology(base_physiology, weight=70):
    phys = {"weight": weight}
    ratio = weight / 70
    phys["cardiac_output"] = base_physiology["cardiac_output"] * (ratio ** 0.75)
    phys["blood"] = {k: v * ratio for k, v in base_physiology["blood"].items()}
    phys["organs"] = {}
    total_frac = sum(p["Q_frac"] for p in base_physiology["organs"].values() if p["Q_frac"] is not None)

    for organ, props in base_physiology["organs"].items():
        phys["organs"][organ] = props.copy()
        phys["organs"][organ]["V"] *= ratio
        if props.get("Q_frac") is not None:
            phys["organs"][organ]["Q"] = phys["cardiac_output"] * (props["Q_frac"] / total_frac)

    phys["organs"]["rest"]["Q"] = phys["cardiac_output"] - sum(o.get("Q", 0) for o in phys["organs"].values() if "Q" in o)
    return phys

def calculate_half_life(t, c):
    """Estimates half-life from the terminal elimination phase."""
    try:
        max_idx = np.argmax(c)
        # Look at the curve after Cmax
        t_post_cmax = t[max_idx:]
        c_post_cmax = c[max_idx:]

        # Only take points where concentration is significant (above 10% of Cmax)
        mask = c_post_cmax > (np.max(c) * 0.1)
        if sum(mask) < 2: return np.nan

        # Linear regression on log-transformed data: ln(C) = -ke * t + ln(C0)
        slope, intercept = np.polyfit(t_post_cmax[mask], np.log(c_post_cmax[mask] + 1e-9), 1)
        ke = -slope
        if ke <= 0: return np.nan
        return np.log(2) / ke
    except:
        return np.nan

#ODE System ---

physiology_base = {
    "cardiac_output": 420,
    "organs": {
        "liver":   {"V": 1.8, "Q_frac": 0.25}, "kidney":  {"V": 0.31, "Q_frac": 0.195},
        "stomach": {"V": 0.5, "Q_frac": 0.01}, "duodenum":{"V": 0.3, "Q_frac": 0.015},
        "jejunum": {"V": 0.6, "Q_frac": 0.035}, "ileum":   {"V": 0.6, "Q_frac": 0.03},
        "muscle":  {"V": 29,  "Q_frac": 0.145}, "adipose": {"V": 18,  "Q_frac": 0.05},
        "brain":   {"V": 1.4, "Q_frac": 0.08},  "rest":    {"V": 15,  "Q_frac": None}
    },
    "blood": {"V_art": 1.5, "V_ven": 3.0}
}

state_names = ["stomach_lumen", "duodenum_lumen", "jejunum_lumen", "ileum_lumen",
               "liver", "kidney", "stomach", "duodenum", "jejunum", "ileum",
               "muscle", "adipose", "brain", "rest", "arterial", "venous", "cm_absorbed"]
state_index = {name: i for i, name in enumerate(state_names)}
GI_segments = ["stomach", "duodenum", "jejunum", "ileum"]
GI_LUMEN_VOLUMES = {"stomach": 0.15, "duodenum": 0.05, "jejunum": 0.13, "ileum": 0.18}

def solve_multi_dose(pbpk_ode, y0, phys, drug, t_eval, dose_times, route):
    """
    Handles repeated dosing (oral or IV) by restarting the ODE between doses.
    """
    y_current = y0.copy()
    full_t = []
    full_y = []

    t_end = t_eval[-1]
    dose_times = sorted([t for t in dose_times if t < t_end]) + [t_end]

    for i in range(len(dose_times) - 1):
        t_start = dose_times[i]
        t_next = dose_times[i + 1]

        # ---- Administer dose ----
        if i > 0 or t_start == 0:
            if route == "oral":
                y_current[state_index["stomach_lumen"]] += drug["dose_mg"]
            elif route == "iv":
                y_current[state_index["venous"]] += drug["dose_mg"]

        t_span = [t_start, t_next]
        t_seg = t_eval[(t_eval >= t_start) & (t_eval <= t_next)]

        if len(t_seg) > 0:
            sol = solve_ivp(
                pbpk_ode,
                t_span,
                y_current,
                t_eval=t_seg,
                args=(phys, drug),
                method="LSODA"
            )

            full_t.extend(sol.t)
            full_y.append(sol.y)
            y_current = sol.y[:, -1]

    return np.hstack(full_y)

def pbpk_ode(t, y, phys, drug):

    dydt = np.zeros(len(state_names))

    Rbp = drug["Rbp"]
    C_art = (y[state_index["arterial"]] / phys["blood"]["V_art"]) / Rbp
    C_ven = (y[state_index["venous"]] / phys["blood"]["V_ven"]) / Rbp

    clearance = coupled_clearance_parameters(phys, drug)

    portal_flow_mass = 0.0
    T_rates = {"stomach": 0.2, "distal": 2.0}

    # --- GI SEGMENTS ---
    for i, seg in enumerate(GI_segments):

        l_idx = state_index[seg + "_lumen"]
        t_idx = state_index[seg]
        V_lum = GI_LUMEN_VOLUMES[seg]

        A_dissolved = min(y[l_idx], drug["solubility_mg_L"] * V_lum)
        abs_rate = drug["KA"] * A_dissolved

        out_rate = T_rates["stomach"] if seg == "stomach" else T_rates["distal"]
        in_flow = 0.0 if i == 0 else (
            T_rates["stomach"] if i == 1 else T_rates["distal"]
        ) * y[state_index[GI_segments[i-1] + "_lumen"]]

        dydt[l_idx] = in_flow - abs_rate - (out_rate * y[l_idx])
        dydt[state_index["cm_absorbed"]] += abs_rate

        Q = phys["organs"][seg]["Q"]
        V = phys["organs"][seg]["V"]
        Kp = drug["Kp_map"][seg]

        C_ven_seg = (y[t_idx] / V) / Kp
        dydt[t_idx] = abs_rate + Q * (C_art - C_ven_seg)

        portal_flow_mass += Q * C_ven_seg

    # --- SYSTEMIC ORGANS ---
    venous_return = 0.0

    for organ in ["liver", "kidney", "muscle", "adipose", "brain", "rest"]:

        o_idx = state_index[organ]
        Q = phys["organs"][organ]["Q"]
        V = phys["organs"][organ]["V"]
        Kp = drug["Kp_map"][organ]

        C_org = y[o_idx] / V
        C_ven_org = C_org / Kp

        if organ == "liver":

            Q_liver = phys["organs"]["liver"]["Q"]
            Q_portal = sum(phys["organs"][s]["Q"] for s in GI_segments)
            Q_total_liver = Q_liver + Q_portal

            elim = Q_total_liver * clearance["hepatic_extraction"] * C_ven_org

            dydt[o_idx] = (
                (Q_liver * C_art)
                + portal_flow_mass
                - (Q_total_liver * C_ven_org)
                - elim
            )

            venous_return += Q_total_liver * C_ven_org

        elif organ == "kidney":

            # Flow-limited renal elimination
            elim = clearance["renal_clearance_blood_L_h"] * C_ven_org
            dydt[o_idx] = Q * (C_art - C_ven_org) - elim

            venous_return += Q * C_ven_org

        else:

            dydt[o_idx] = Q * (C_art - C_ven_org)
            venous_return += Q * C_ven_org

    # --- BLOOD ---
    dydt[state_index["venous"]] = venous_return - phys["cardiac_output"] * C_ven
    dydt[state_index["arterial"]] = phys["cardiac_output"] * (C_ven - C_art)

    return dydt