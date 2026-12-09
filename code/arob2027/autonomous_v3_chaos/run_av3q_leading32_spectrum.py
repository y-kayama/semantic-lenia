from __future__ import annotations

import hashlib, json, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from run_av3n_torch_direct_precision_replication import PARAMS, DirectTorchSemanticLenia, bootstrap_interval, initial_states
from run_av3o_tangent_lle_confirmation import analytic_step_and_jvp
from run_av3p_leading_lyapunov_spectrum import initial_orthonormal_bases, multi_step_and_jvp, qr_renormalize

ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "SL8B-AV3Q-LEADING32-SPECTRUM-20260905-001"
OUTPUT = ROOT / "runs" / RUN_ID
PROTOCOL = ROOT / "protocol" / "AUTONOMOUS_V3Q_LEADING32_SPECTRUM_PREREG_20260905_JA.md"
P_SOURCE = Path(__file__).with_name("run_av3p_leading_lyapunov_spectrum.py")
P_RESULT = ROOT / "runs" / "SL8B-AV3P-LEADING-LYAPUNOV-SPECTRUM-20260905-001" / "result.json"
SEEDS = list(range(328000, 328016))
COUNT, BURN_IN, STEPS = 32, 512, 4096
CHECKPOINTS = [1024, 2048, 4096]
P_MEDIANS = [0.10335837012798571,0.09625783202519106,0.09030118533234474,0.08449716660337558,0.07875962177070982,0.07446622204991399,0.06795559289442685,0.06496641179348575]

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")

def oracle(device: torch.device) -> dict:
    model=DirectTorchSemanticLenia(PARAMS,torch.float64,device)
    rng=np.random.Generator(np.random.PCG64(328900))
    state=torch.tensor(0.05+0.4*rng.random((1,3,32,32)),dtype=torch.float64,device=device)
    basis=initial_orthonormal_bases([328900],COUNT,device)
    code=torch.zeros(1,dtype=torch.int64,device=device)
    state_m,jvp_m,_=multi_step_and_jvp(model,state,basis,code)
    diffs=[]
    for k in range(4):
        state_s,jvp_s,_=analytic_step_and_jvp(model,state,basis[:,k],code)
        diffs.append(float(torch.max(torch.abs(jvp_m[:,k]-jvp_s)).cpu()))
    normalized,logs,diag=qr_renormalize(jvp_m)
    matrix=normalized.reshape(1,COUNT,-1)
    orth=float(torch.max(torch.abs(matrix@matrix.transpose(1,2)-torch.eye(COUNT,dtype=torch.float64,device=device)[None])).cpu())
    values={"jvp_max_difference":max(diffs),"state_max_difference":float(torch.max(torch.abs(state_m-state_s)).cpu()),"orthogonality_error":orth,"reconstruction_relative_rms_error":float(diag["relative_reconstruction_rms_error"].max().cpu()),"finite":bool(torch.isfinite(logs).all())}
    gates={"jvp_le_1e_12":values["jvp_max_difference"]<=1e-12,"state_le_1e_14":values["state_max_difference"]<=1e-14,"orthogonality_le_1e_11":orth<=1e-11,"reconstruction_le_1e_11":values["reconstruction_relative_rms_error"]<=1e-11,"finite":values["finite"]}
    return {**values,"gates":gates,"passed":all(gates.values())}

def main() -> None:
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    if OUTPUT.exists(): raise FileExistsError(str(OUTPUT))
    device=torch.device("cuda:0")
    tech_oracle=oracle(device)
    if not tech_oracle["passed"]: raise RuntimeError(str(tech_oracle))
    OUTPUT.mkdir(parents=True); (OUTPUT/"parts").mkdir()
    source=Path(__file__).resolve()
    lock={"run_id":RUN_ID,"created_utc":datetime.now(timezone.utc).isoformat(),"protocol_sha256":sha256(PROTOCOL),"source_sha256":sha256(source),"p_source_sha256":sha256(P_SOURCE),"p_result_sha256":sha256(P_RESULT),"params":PARAMS.to_dict(),"seeds":SEEDS,"condition":"full","dtype":"fp64","burn_in":BURN_IN,"steps":STEPS,"tangent_count":COUNT,"qr_interval":1,"checkpoints":CHECKPOINTS,"expected_state_trajectories":16,"expected_tangent_trajectories":512,"network":0,"download":0,"package_change":0,"model_forward":0,"paid_cost_jpy":0,"device":torch.cuda.get_device_name(0),"torch":torch.__version__}
    write_json(OUTPUT/"run_lock.json",lock); write_json(OUTPUT/"technical_oracle.json",tech_oracle)
    model=DirectTorchSemanticLenia(PARAMS,torch.float64,device)
    state=initial_states(model,SEEDS); codes=torch.zeros(len(SEEDS),dtype=torch.int64,device=device)
    with torch.inference_mode():
        for _ in range(BURN_IN): state=model.step(state,codes)
        basis=initial_orthonormal_bases(SEEDS,COUNT,device)
        initial_matrix=basis.reshape(len(SEEDS),COUNT,-1)
        initial_orth=float(torch.max(torch.abs(initial_matrix@initial_matrix.transpose(1,2)-torch.eye(COUNT,dtype=torch.float64,device=device)[None])).cpu())
        logs=torch.empty((STEPS,len(SEEDS),COUNT),dtype=torch.float64,device=device)
        max_orth=max_recon=0.0; zero_diag=clip_kinks=growth_kinks=0
        torch.cuda.reset_peak_memory_stats(device); started=time.perf_counter()
        for step in range(STEPS):
            state,prop,diag_step=multi_step_and_jvp(model,state,basis,codes)
            basis,step_logs,qr_diag=qr_renormalize(prop); logs[step]=step_logs
            max_orth=max(max_orth,float(qr_diag["orthogonality_error"].max().cpu()))
            max_recon=max(max_recon,float(qr_diag["relative_reconstruction_rms_error"].max().cpu()))
            zero_diag+=int(qr_diag["zero_diagonal_count"].sum().cpu())
            clip_kinks+=int(diag_step["clip_kink_count"].sum().cpu()); growth_kinks+=int(diag_step["growth_kink_count"].sum().cpu())
        elapsed=time.perf_counter()-started; peak=int(torch.cuda.max_memory_allocated(device))
    logs_np=logs.cpu().numpy(); spectra=logs_np.mean(axis=0)
    rank=[]
    for i in range(COUNT):
        values=spectra[:,i]
        rank.append({"rank":i+1,"median":float(np.median(values)),"median_bootstrap_95ci":bootstrap_interval(values,350000+i,statistic="median"),"positive_n":int(np.count_nonzero(values>0.002)),"minimum":float(values.min()),"maximum":float(values.max())})
    checkpoints={str(p):{"median_spectrum":np.median(logs_np[:p].mean(axis=0),axis=0).tolist(),"rank32_positive_n":int(np.count_nonzero(logs_np[:p].mean(axis=0)[:,31]>0.002))} for p in CHECKPOINTS}
    confirmed=0
    for r in rank:
        if r["positive_n"]>=14 and r["median_bootstrap_95ci"][0]>0.002: confirmed+=1
        else: break
    agreement=[abs(rank[i]["median"]-P_MEDIANS[i]) for i in range(8)]
    median_spectrum=np.median(spectra,axis=0); cumulative=np.cumsum(median_spectrum)
    ky={"status":"lower_bound_only","lower_bound":32.0,"value":None} if np.all(cumulative>0) else {"status":"crossing_within_32","lower_bound":None,"value":None}
    if not np.all(cumulative>0):
        nonneg=np.flatnonzero(cumulative>=0)
        if nonneg.size==0: ky["value"]=0.0
        else:
            j=int(nonneg[-1]); ky["value"]=float(j+1+cumulative[j]/abs(median_spectrum[j+1])) if j+1<COUNT and median_spectrum[j+1]<0 else None
    diagnostics={"initial_orthogonality_error":initial_orth,"maximum_qr_orthogonality_error":max_orth,"maximum_qr_reconstruction_relative_rms_error":max_recon,"zero_qr_diagonal_count":zero_diag,"clip_kink_count":clip_kinks,"growth_kink_count":growth_kinks}
    technical_gates={"oracle_passed":tech_oracle["passed"],"all_finite":bool(np.isfinite(logs_np).all()),"state_range_valid":bool(float(state.min().cpu())>=0 and float(state.max().cpu())<=1),"initial_orthogonality_le_1e_11":initial_orth<=1e-11,"main_orthogonality_le_1e_11":max_orth<=1e-11,"main_reconstruction_le_1e_11":max_recon<=1e-11,"state_trajectories_16":spectra.shape[0]==16,"tangent_trajectories_512":spectra.size==512,"peak_memory_le_8gib":peak<=8*1024**3,"network_zero":True,"model_forward_zero":True,"paid_cost_zero":True}
    rank32_gates={"positive_at_least_14":rank[31]["positive_n"]>=14,"ci_lower_gt_0_002":rank[31]["median_bootstrap_95ci"][0]>0.002,"checkpoint_1024_positive_at_least_14":checkpoints["1024"]["rank32_positive_n"]>=14,"checkpoint_2048_positive_at_least_14":checkpoints["2048"]["rank32_positive_n"]>=14,"checkpoint_4096_positive_at_least_14":checkpoints["4096"]["rank32_positive_n"]>=14}
    part=OUTPUT/"parts"/"fp64_leading32_spectrum.npz"; np.savez_compressed(part,local_log_diagonal=logs_np.astype(np.float32),seed=np.asarray(SEEDS,dtype=np.int64))
    result={"run_id":RUN_ID,"technical_complete":all(technical_gates.values()),"technical_gates":technical_gates,"technical_oracle":tech_oracle,"elapsed_seconds":elapsed,"peak_allocated_bytes":peak,"diagnostics":diagnostics,"rank_summaries":rank,"checkpoint":checkpoints,"seed_spectra":spectra.tolist(),"confirmed_positive_leading_exponents":confirmed,"positive_exponent_count_at_least_32":bool(all(technical_gates.values()) and all(rank32_gates.values())),"rank32_gates":rank32_gates,"leading8_absolute_differences_vs_v3p":agreement,"leading8_cross_run_agreement":max(agreement)<=0.02,"median_spectrum":median_spectrum.tolist(),"median_sum_first_32":float(np.median(spectra.sum(axis=1))),"kaplan_yorke":ky,"part_sha256":sha256(part),"finite_time_only":True}
    write_json(OUTPUT/"result.json",result); write_json(OUTPUT/"complete.json",{"run_id":RUN_ID,"status":"complete","positive_exponent_count_at_least_32":result["positive_exponent_count_at_least_32"]})
    print(json.dumps({"run_id":RUN_ID,"confirmed_positive":confirmed,"at_least_32":result["positive_exponent_count_at_least_32"],"elapsed":elapsed},indent=2))

if __name__=="__main__": main()
