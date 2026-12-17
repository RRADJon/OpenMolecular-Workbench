import math
def number(p,k,default=None,lo=None,hi=None):
    x=p.get(k,default)
    if x is None: x=default
    if x is None: raise ValueError(f'Missing {k}')
    x=float(x)
    if not math.isfinite(x) or lo is not None and x<lo or hi is not None and x>hi: raise ValueError(f'Invalid {k}')
    return x
def choice(p,k,options,default):
    v=p.get(k,default)
    if v not in options: raise ValueError(f'Invalid {k}')
    return v

def pbpk(p):
    import numpy as np
    from scipy.integrate import solve_ivp
    from pbpk_equations import physiology_base,get_fixed_physiology,kp_rodgers_rowland,blood_to_plasma_ratio,calculate_half_life,coupled_clearance_parameters,state_names,state_index,pbpk_ode
    weight=number(p,'weight',70,1,500); dose=number(p,'dose',100,0,1e6); hours=number(p,'hours',24,0.01,720)
    route=choice(p,'route',['oral','iv'],'oral');logp=number(p,'logp',-.07,-20,20);fu=number(p,'fu',.64,1e-8,1)
    phys=get_fixed_physiology(physiology_base,weight)
    drug={'physchem':{'logP':logp,'pKa':None if p.get('pka') is None else number(p,'pka',lo=-20,hi=30),'is_base':choice(p,'is_base',['base','acid'],'base')=='base'},'KA':(2*number(p,'permeability',.8,0,100)/1.5)*60,'solubility_mg_L':number(p,'solubility',34,0,1e9),'CL_liver_ml_min_kg':number(p,'liver_cl',4.5,0,1e5),'CL_kidney_ml_min_kg':number(p,'renal_cl',.5,0,1e5),'fu':fu,'reference_fu':number(p,'reference_fu',.1,1e-8,1),'kp_fu_exponent':number(p,'exponent',1,0,1.5),'min_kp_scale':.01,'max_kp_scale':100.,'gfr_ml_min_kg':number(p,'gfr',1.8,0,100),'enable_renal_secretion':choice(p,'secretion',['disabled','enabled'],'disabled')=='enabled','Rbp':number(p,'rbp',blood_to_plasma_ratio(logp),.01,100),'dose_mg':dose,'route':route}
    drug['Kp_map']={o:kp_rodgers_rowland(drug,o) for o in phys['organs']}
    y0=np.zeros(len(state_names));y0[state_index['venous' if route=='iv' else 'stomach_lumen']]=dose
    times=np.linspace(0,hours,350); sol=solve_ivp(pbpk_ode,(0,hours),y0,args=(phys,drug),t_eval=times,method='LSODA',rtol=1e-6,atol=1e-9)
    if not sol.success or not np.isfinite(sol.y).all(): raise RuntimeError('ODE solve failed: '+sol.message)
    total=sol.y[state_index['arterial']]/phys['blood']['V_art'];free=total*fu
    trap=getattr(np,'trapezoid',None) or np.trapz
    hl=calculate_half_life(times,total);cl=coupled_clearance_parameters(phys,drug)
    rows=[{'model':'manual_fu','time_h':float(t),'total_mg_L':float(c),'unbound_mg_L':float(u)} for t,c,u in zip(times,total,free)]
    metrics=[{'model':'manual_fu','fu':fu,'Cmax_mg_L':float(total.max()),'Tmax_h':float(times[np.argmax(total)]),'AUC_mg_h_L':float(trap(total,times)),'Cmax_free_mg_L':float(free.max()),'AUC_free_mg_h_L':float(trap(free,times)),'half_life_h':float(hl) if np.isfinite(hl) else None,'CL_h_blood_L_h':float(cl['hepatic_clearance_blood_L_h']),'CL_renal_blood_L_h':float(cl['renal_clearance_blood_L_h'])}]
    return {'rows':rows,'metrics':metrics,'provenance':{'model':'Uploaded notebook cell 7, LSODA single-dose workflow from cell 8','parameters':p,'solver':'SciPy LSODA','backend':'Pyodide / WebAssembly CPU','limitation':'Sensitivity simulation; not independently calibrated. Original equations preserved; concentration conventions need scientific review.'}}
