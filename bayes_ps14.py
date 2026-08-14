"""
                        ACI - Assignment 2 
PS14 - Bayesian Network Inference for Cybersecurity Threat Detection
Author: Group 78
Group Members:
Student-ID  - Name
2025AA05418 - Ghanta Kusuma Chandra Mouli
2025AA05443 - Syed Shiraz Ahmed
2025AB05042 - Husna Hamid Toragall
2025AB05169 - Ruchi Mahajan
2025AA05404 - Podapati Suneel

Reads probabilities from inputPS14.txt, performs exact inference via
joint enumeration, and writes results to outputPS14.txt.
"""

import itertools
import sys


# ── Inference Engine ─────────────────────────────────────────────────────────

def joint_probability(assignment, bn):
    """Compute P(assignment) by multiplying CPT entries along the BN."""
    prob = 1.0
    for var, node in bn.items():
        parent_vals = tuple(assignment[p] for p in node["parents"])
        p_true = node["cpt"](parent_vals)
        prob *= p_true if assignment[var] else (1 - p_true)
    return prob


def enumerate_joint(variables, evidence, bn):
    """Sum joint probabilities over all assignments consistent with evidence."""
    total = 0.0
    for combo in itertools.product([True, False], repeat=len(variables)):
        assignment = dict(zip(variables, combo))
        # skip assignments that contradict observed evidence
        if all(assignment[k] == v for k, v in evidence.items()):
            total += joint_probability(assignment, bn)
    return total


def infer(target, value, evidence, bn):
    """Compute P(target=value | evidence) using enumeration and normalisation."""
    variables = list(bn.keys())
    # P(target, evidence) / P(evidence) gives the conditional
    numerator = enumerate_joint(variables, {**evidence, target: value}, bn)
    denominator = enumerate_joint(variables, evidence, bn)
    if denominator == 0:
        return 0.0
    return numerator / denominator


def marginal(var, value, bn):
    """Compute marginal probability P(var=value) with no evidence."""
    return infer(var, value, {}, bn)


# ── Independence Testing ─────────────────────────────────────────────────────

EPSILON = 1e-9  # tolerance for floating-point comparison

def check_marginal_independence(var1, var2, bn):
    """Test if var1 and var2 are marginally independent: P(v1,v2) == P(v1)*P(v2)."""
    variables = list(bn.keys())
    for v1 in [True, False]:
        for v2 in [True, False]:
            p_joint = enumerate_joint(variables, {var1: v1, var2: v2}, bn)
            p_v1 = enumerate_joint(variables, {var1: v1}, bn)
            p_v2 = enumerate_joint(variables, {var2: v2}, bn)
            if abs(p_joint - p_v1 * p_v2) > EPSILON:
                return False
    return True


def check_conditional_independence(var1, var2, given_var, bn):
    """Test if var1 ⊥ var2 | given_var by checking all conditioning values."""
    variables = list(bn.keys())
    # must hold for every value of the conditioning variable
    for gv in [True, False]:
        denom = enumerate_joint(variables, {given_var: gv}, bn)
        if denom == 0:
            continue
        for v1 in [True, False]:
            for v2 in [True, False]:
                p_joint_given = enumerate_joint(variables, {var1: v1, var2: v2, given_var: gv}, bn) / denom
                p_v1_given = enumerate_joint(variables, {var1: v1, given_var: gv}, bn) / denom
                p_v2_given = enumerate_joint(variables, {var2: v2, given_var: gv}, bn) / denom
                if abs(p_joint_given - p_v1_given * p_v2_given) > EPSILON:
                    return False
    return True


# ── BN Construction ──────────────────────────────────────────────────────────

def build_scenario1(params):
    """Build BN: Attack -> SuspiciousLogin, Attack -> MalwareAlert."""
    pA = params["P_A"]
    pL_A = params["P_L_given_A"]
    pL_nA = params["P_L_given_notA"]
    pM_A = params["P_M_given_A"]
    pM_nA = params["P_M_given_notA"]
    # each node stores its parents and a CPT lookup function
    return {
        "A": {"parents": [], "cpt": lambda _: pA},
        "L": {"parents": ["A"], "cpt": lambda pv: pL_A if pv[0] else pL_nA},
        "M": {"parents": ["A"], "cpt": lambda pv: pM_A if pv[0] else pM_nA},
    }


def build_scenario2(params):
    """Build BN: S->T, S->P, T->D, P->D."""
    pS = params["P_S"]
    pT_S = params["P_T_given_S"]
    pT_nS = params["P_T_given_notS"]
    pP_S = params["P_P_given_S"]
    pP_nS = params["P_P_given_notS"]
    pD_TP = params["P_D_given_T_P"]
    pD_TnP = params["P_D_given_T_notP"]
    pD_nTP = params["P_D_given_notT_P"]
    pD_nTnP = params["P_D_given_notT_notP"]

    # Shutdown depends on both parents — use a named function to avoid closure issues
    def d_cpt(pv):
        t, p = pv[0], pv[1]
        if t and p:     return pD_TP
        if t and not p: return pD_TnP
        if not t and p: return pD_nTP
        return pD_nTnP

    return {
        "S": {"parents": [], "cpt": lambda _: pS},
        "T": {"parents": ["S"], "cpt": lambda pv: pT_S if pv[0] else pT_nS},
        "P": {"parents": ["S"], "cpt": lambda pv: pP_S if pv[0] else pP_nS},
        "D": {"parents": ["T", "P"], "cpt": d_cpt},
    }


# ── Input Parsing & Validation ───────────────────────────────────────────────

VALID_SCENARIO_IDS = {"SCENARIO_1_INTRUSION", "SCENARIO_2_DATACENTER"}

REQUIRED_KEYS_SC1 = {"P_A", "P_L_given_A", "P_L_given_notA", "P_M_given_A", "P_M_given_notA"}
REQUIRED_KEYS_SC2 = {"P_S", "P_T_given_S", "P_T_given_notS", "P_P_given_S", "P_P_given_notS",
                     "P_D_given_T_P", "P_D_given_T_notP", "P_D_given_notT_P", "P_D_given_notT_notP"}
ALL_VALID_KEYS = REQUIRED_KEYS_SC1 | REQUIRED_KEYS_SC2


def error_exit(msg):
    """Print error to stderr and exit with non-zero status."""
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def parse_input(filename):
    """Parse input file with full validation."""
    try:
        with open(filename, "r") as f:
            lines = f.readlines()
    except FileNotFoundError:
        error_exit(f"Input file not found: {filename}")
    except PermissionError:
        error_exit(f"Permission denied reading: {filename}")

    if not lines or all(ln.strip() == "" for ln in lines):
        error_exit("Input file is empty")

    data = {}  # stores validated probability values
    seen_keys = set()
    scenario1_found = False
    scenario2_found = False

    for line_num, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line or line == "PS14":
            continue

        # scenario identifier handling
        if line.startswith("SCENARIO_"):
            if line not in VALID_SCENARIO_IDS:
                error_exit(f"Line {line_num}: Invalid scenario identifier '{line}'")
            if line == "SCENARIO_1_INTRUSION":
                scenario1_found = True
            else:
                scenario2_found = True
            continue

        # probability key=value lines
        if "=" in line:
            parts = line.split("=")
            if len(parts) != 2:
                error_exit(f"Line {line_num}: Malformed input '{line}'")

            key, val_str = parts[0].strip(), parts[1].strip()

            if not key:
                error_exit(f"Line {line_num}: Empty key in '{line}'")
            if key not in ALL_VALID_KEYS:
                error_exit(f"Line {line_num}: Unrecognized key '{key}'")
            if key in seen_keys:
                error_exit(f"Line {line_num}: Duplicate key '{key}'")
            seen_keys.add(key)

            try:
                value = float(val_str)
            except ValueError:
                error_exit(f"Line {line_num}: Non-numeric value for '{key}': '{val_str}'")

            if value < 0 or value > 1:
                error_exit(f"Line {line_num}: Probability for '{key}' must be in [0, 1], got {value}")

            data[key] = value
        else:
            # line is neither empty, PS14 header, scenario id, nor key=value
            error_exit(f"Line {line_num}: Unrecognized line '{line}'")

    if not scenario1_found:
        error_exit("Missing scenario identifier: SCENARIO_1_INTRUSION")
    if not scenario2_found:
        error_exit("Missing scenario identifier: SCENARIO_2_DATACENTER")

    missing_sc1 = REQUIRED_KEYS_SC1 - seen_keys
    if missing_sc1:
        error_exit(f"Missing Scenario 1 keys: {', '.join(sorted(missing_sc1))}")
    missing_sc2 = REQUIRED_KEYS_SC2 - seen_keys
    if missing_sc2:
        error_exit(f"Missing Scenario 2 keys: {', '.join(sorted(missing_sc2))}")

    return data


# ── Joint Probability Table ──────────────────────────────────────────────────

def build_joint_table(bn, var_order):
    """Enumerate full joint distribution over given variable ordering."""
    rows = []
    for combo in itertools.product([True, False], repeat=len(var_order)):
        assignment = dict(zip(var_order, combo))
        prob = joint_probability(assignment, bn)
        rows.append((*combo, prob))
    return rows


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    params = parse_input("inputPS14.txt")

    # --- Scenario 1: Network Intrusion Detection ---
    bn1 = build_scenario1(params)

    joint_table = build_joint_table(bn1, ["A", "L", "M"])

    p_a_given_l = infer("A", True, {"L": True}, bn1)
    p_a_given_m = infer("A", True, {"M": True}, bn1)
    p_a_given_lm = infer("A", True, {"L": True, "M": True}, bn1)

    # numerically verify independence rather than assuming
    marginal_indep = check_marginal_independence("L", "M", bn1)
    cond_indep = check_conditional_independence("L", "M", "A", bn1)

    # --- Scenario 2: Secure Data Center Monitoring ---
    bn2 = build_scenario2(params)

    p_d_given_s = infer("D", True, {"S": True}, bn2)
    p_d = infer("D", True, {}, bn2)
    p_s_given_d = infer("S", True, {"D": True}, bn2)
    p_s = params["P_S"]

    # --- Write output ---
    with open("outputPS14.txt", "w") as out:
        out.write("PS14\n")

        # Scenario 1 joint table
        out.write("Scenario 1 - Joint probability table\n")
        out.write("A L M Probability\n")
        for row in joint_table:
            a, l, m, prob = row
            out.write(f"{'T' if a else 'F'} {'T' if l else 'F'} {'T' if m else 'F'} {prob:.4f}\n")

        # Scenario 1 posteriors
        out.write("Scenario 1: Network Intrusion Detection\n")
        out.write(f"P(A | L) = {p_a_given_l:.4f}\n")
        out.write(f"P(A | M) = {p_a_given_m:.4f}\n")
        out.write(f"P(A | L and M) = {p_a_given_lm:.4f}\n")

        # independence results (computed, not assumed)
        if marginal_indep:
            out.write("L and M are independent without evidence.\n")
        else:
            out.write("L and M are not independent without evidence.\n")

        if cond_indep:
            out.write("L and M are conditionally independent given Attack.\n")
        else:
            out.write("L and M are not conditionally independent given Attack.\n")

        # Scenario 2 posteriors
        out.write("Scenario 2: Secure Data Center Monitoring\n")
        out.write(f"P(D | S) = {p_d_given_s:.4f}\n")
        out.write(f"P(D) = {p_d:.4f}\n")
        out.write(f"P(S | D) = {p_s_given_d:.4f}\n")

        # evidence propagation analysis
        out.write("Evidence propagates forward from ServerFailure to TemperatureAlert "
                  "and PowerAlert, and then to Shutdown.\n")
        out.write("For P(S | D), evidence also propagates backward from the observed "
                  "Shutdown event to revise the belief in ServerFailure.\n")
        if p_s_given_d > p_s:
            out.write(f"Observing Shutdown = True increases P(S) from {p_s:.4f} to {p_s_given_d:.4f}.\n")
        elif p_s_given_d < p_s:
            out.write(f"Observing Shutdown = True decreases P(S) from {p_s:.4f} to {p_s_given_d:.4f}.\n")
        else:
            out.write(f"Observing Shutdown = True does not change P(S) from {p_s:.4f}.\n")
        out.write("Dependency paths: ServerFailure -> TemperatureAlert -> Shutdown; "
                  "ServerFailure -> PowerAlert -> Shutdown.\n")

    print("outputPS14.txt generated successfully.")


if __name__ == "__main__":
    main()
