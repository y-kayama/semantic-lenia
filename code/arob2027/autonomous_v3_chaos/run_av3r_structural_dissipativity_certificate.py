from __future__ import annotations
import hashlib,json,math
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from run_av3n_torch_direct_precision_replication import PARAMS

ROOT=Path(__file__).resolve().parents[2]
RUN_ID="SL8B-AV3R-STRUCTURAL-DISSIPATIVITY-20260905-001"
OUT=ROOT/"runs"/RUN_ID
PROTOCOL=ROOT/"protocol"/"AUTONOMOUS_V3R_STRUCTURAL_DISSIPATIVITY_CERTIFICATE_PLAN_20260905_JA.md"
O_RAW=ROOT/"runs"/"SL8B-AV3O-TANGENT-LLE-CONFIRM-20260905-001"/"parts"/"fp64_tangent_trajectories.npz"
Q_RESULT=ROOT/"runs"/"SL8B-AV3Q-LEADING32-SPECTRUM-20260905-001"/"result.json"

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x): p.write_text(json.dumps(x,indent=2,sort_keys=True)+"\n",encoding="utf-8")
def main():
 if OUT.exists(): raise FileExistsError(str(OUT))
 with np.load(O_RAW) as z:
  active=np.asarray(z["clip_active_fraction"],dtype=np.float64); codes=np.asarray(z["condition_code"])
 full=active[:,codes==0]; dim=PARAMS.channels*PARAMS.size*PARAMS.size
 counts=np.rint(full*dim).astype(np.int64); nullity=dim-counts
 q=json.loads(Q_RESULT.read_text(encoding="utf-8"))
 derivative=2*math.exp(-0.5)/PARAMS.sigma; lipschitz=1+PARAMS.dt*derivative
 role=np.array([[.70,.20,.10],[.20,.65,.15],[.10,.15,.75]])
 coupling=(1-PARAMS.beta)*np.eye(3)+PARAMS.beta*role
 cert={"run_id":RUN_ID,"created_utc":datetime.now(timezone.utc).isoformat(),"inputs":{"protocol_sha256":sha(PROTOCOL),"o_raw_sha256":sha(O_RAW),"q_result_sha256":sha(Q_RESULT)},"exact_structural_results":{"state_dimension":dim,"one_step_global_absorbing_cube":True,"cube_forward_invariant":True,"map_continuous":True,"brouwer_fixed_point_exists":True,"nonempty_compact_omega_limit_each_orbit":True,"invariant_borel_probability_measure_exists":True,"growth_derivative_global_max":derivative,"full_map_l2_lipschitz_upper_bound":lipschitz,"convolution_l2_norm_upper_bound":1.0,"coupling_l2_norm":float(np.linalg.norm(coupling,2)),"coupling_symmetric":bool(np.allclose(coupling,coupling.T)),"coupling_row_sum_error":float(np.max(np.abs(coupling.sum(1)-1))),"proof_scope":"existence/compactness/bounds only; not chaos or SRB proof"},"empirical_orbit_certificate":{"full_step_seed_observations":int(counts.size),"all_observed_jacobians_singular_by_zero_rows":bool(np.all(counts<dim)),"active_coordinate_count_min":int(counts.min()),"active_coordinate_count_median":float(np.median(counts)),"active_coordinate_count_max":int(counts.max()),"rank_upper_fraction_median":float(np.median(counts/dim)),"nullity_lower_bound_min":int(nullity.min()),"nullity_lower_bound_median":float(np.median(nullity)),"v3q_confirmed_positive_leading_exponents":q["confirmed_positive_leading_exponents"],"stretching_and_rank_collapse_coexist":bool(np.all(counts<dim) and q["confirmed_positive_leading_exponents"]>=32),"finite_observed_orbits_only":True},"not_proved":["unique chaotic attractor","infinite-time positive Lyapunov exponents","SRB measure","mixing or horseshoe","original public LLM loop attractor"],"gpu_forward":0,"model_forward":0,"network":0,"paid_cost_jpy":0}
 OUT.mkdir(parents=True); write(OUT/"result.json",cert); write(OUT/"run_lock.json",cert["inputs"]|{"run_id":RUN_ID}); write(OUT/"complete.json",{"run_id":RUN_ID,"status":"complete"}); print(json.dumps(cert["empirical_orbit_certificate"],indent=2))
if __name__=="__main__": main()
