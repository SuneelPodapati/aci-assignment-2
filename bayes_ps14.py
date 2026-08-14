"""
Assignment PS14 – Bayesian Network Inference
--------------------------------------------
This script implements exact probabilistic inference using joint enumeration
for two cybersecurity Bayesian Network scenarios.

It reads input from inputPS14.txt and writes output to outputPS14.txt.

The script includes:
- Full input validation (missing keys, duplicates, malformed lines, invalid probabilities)
- Exact inference using joint enumeration (no hard-coded formulas)
- Joint probability table generation for Scenario 1
- Required posterior probability computations for both scenarios
- Output formatting exactly as required by the assignment

No debugging prints or extra output are included.
"""

import itertools
import sys

# ---------------------------------------------------------
# Utility: Print error and exit
# ---------------------------------------------------------
def error(msg):
    """Print an error message and terminate execution."""
    print(f"ERROR: {msg}")
    sys.exit(1)


# ---------------------------------------------------------
# Joint Enumeration Engine
# ---------------------------------------------------------
def joint_probability(assign, bn):
    """
    Compute joint probability for a single variable assignment.

    assign: dict mapping variable -> True/False
    bn: Bayesian Network structure with CPTs
    """
    p = 1.0
    for var, info in bn.items():
        parents = info["parents"]
        parent_vals = tuple(assign[p] for p in parents)
        prob_true = info["cpt"](parent_vals)
        p *= prob_true if assign[var] else (1 - prob_true)
    return p


def enumerate_all(vars_list, evidence, bn):
    """
    Sum joint probabilities over all assignments consistent with evidence.
    """
    total = 0.0
    for values in itertools.product([True, False], repeat=len(vars_list)):
        assign = dict(zip(vars_list, values))
        if all(assign[k] == v for k, v in evidence.items()):
            total += joint_probability(assign, bn)
    return total


def query(var, value, evidence, bn):
    """
    Compute P(var = value | evidence) using joint enumeration.
    """
    vars_list = list(bn.keys())
    evidence_plus = dict(evidence)
    evidence_plus[var] = value

    numerator = enumerate_all(vars_list, evidence_plus, bn)
    denominator = enumerate_all(vars_list, evidence, bn)

    return numerator / denominator if denominator > 0 else 0


# ---------------------------------------------------------
# Scenario 1 Bayesian Network
# ---------------------------------------------------------
def build_scenario1(pA, pL_A, pL_notA, pM_A, pM_notA):
    """
    Construct BN for Scenario 1:
    A -> L
    A -> M
    """
    return {
        "A": {"parents": [], "cpt": lambda parents: pA},
        "L": {"parents": ["A"], "cpt": lambda parents: pL_A if parents[0] else pL_notA},
        "M": {"parents": ["A"], "cpt": lambda parents: pM_A if parents[0] else pM_notA},
    }


# ---------------------------------------------------------
# Scenario 2 Bayesian Network
# ---------------------------------------------------------
def build_scenario2(pS, pT_S, pT_notS, pP_S, pP_notS,
                    pD_TP, pD_TnotP, pD_notT_P, pD_notT_notP):
    """
    Construct BN for Scenario 2:
    S -> T
    S -> P
    T,P -> D
    """
    return {
        "S": {"parents": [], "cpt": lambda parents: pS},
        "T": {"parents": ["S"], "cpt": lambda parents: pT_S if parents[0] else pT_notS},
        "P": {"parents": ["S"], "cpt": lambda parents: pP_S if parents[0] else pP_notS},
        "D": {
            "parents": ["T", "P"],
            "cpt": lambda parents: (
                pD_TP if (parents[0] and parents[1]) else
                pD_TnotP if (parents[0] and not parents[1]) else
                pD_notT_P if (not parents[0] and parents[1]) else
                pD_notT_notP
            )
        }
    }


# ---------------------------------------------------------
# Input Parsing with Validation
# ---------------------------------------------------------

# Required keys for both scenarios
REQUIRED_KEYS = {
    "P_A", "P_L_given_A", "P_L_given_notA", "P_M_given_A", "P_M_given_notA",
    "P_S", "P_T_given_S", "P_T_given_notS", "P_P_given_S", "P_P_given_notS",
    "P_D_given_T_P", "P_D_given_T_notP", "P_D_given_notT_P", "P_D_given_notT_notP"
}

def parse_input(filename):
    """
    Parse input file and validate:
    - Scenario identifiers
    - Missing keys
    - Duplicate keys
    - Malformed lines
    - Probability range checks
    """
    data = {}
    seen_keys = set()
    scenario1_found = False
    scenario2_found = False

    try:
        with open(filename, "r") as f:
            for line in f:
                line = line.strip()

                # Detect scenario identifiers
                if line == "SCENARIO_1_INTRUSION":
                    scenario1_found = True
                    continue
                if line == "SCENARIO_2_DATACENTER":
                    scenario2_found = True
                    continue

                # Parse probability lines
                if "=" in line:
                    parts = line.split("=")
                    if len(parts) != 2:
                        error(f"Malformed input line: {line}")

                    key = parts[0].strip()
                    val = parts[1].strip()

                    if key in seen_keys:
                        error(f"Duplicate key detected: {key}")
                    seen_keys.add(key)

                    # Validate numeric value
                    try:
                        val_float = float(val)
                    except:
                        error(f"Invalid numeric value for {key}: {val}")

                    if not (0 <= val_float <= 1):
                        error(f"Invalid probability value for {key}: must be between 0 and 1")

                    data[key] = val_float
    except FileNotFoundError:
        error(f"Input file not found: {filename}")

    # Validate scenario identifiers
    if not scenario1_found:
        error("Scenario identifier SCENARIO_1_INTRUSION missing")
    if not scenario2_found:
        error("Scenario identifier SCENARIO_2_DATACENTER missing")

    # Validate missing keys
    missing = REQUIRED_KEYS - set(data.keys())
    if missing:
        error(f"Missing keys: {', '.join(missing)}")

    return data


# ---------------------------------------------------------
# Joint Table for Scenario 1
# ---------------------------------------------------------
def generate_joint_table_scenario1(bn):
    """
    Generate joint probability table for Scenario 1.
    """
    rows = []
    for A in [True, False]:
        for L in [True, False]:
            for M in [True, False]:
                assign = {"A": A, "L": L, "M": M}
                jp = joint_probability(assign, bn)
                rows.append((A, L, M, jp))
    return rows


# ---------------------------------------------------------
# Main Execution
# ---------------------------------------------------------
def main():
    # Parse and validate input
    inp = parse_input("inputPS14.txt")

    # Scenario 1 parameters
    pA = inp["P_A"]
    pL_A = inp["P_L_given_A"]
    pL_notA = inp["P_L_given_notA"]
    pM_A = inp["P_M_given_A"]
    pM_notA = inp["P_M_given_notA"]

    # Build BN for Scenario 1
    bn1 = build_scenario1(pA, pL_A, pL_notA, pM_A, pM_notA)

    # Joint table
    joint_table = generate_joint_table_scenario1(bn1)

    # Required posterior probabilities
    pA_L = query("A", True, {"L": True}, bn1)
    pA_M = query("A", True, {"M": True}, bn1)
    pA_LM = query("A", True, {"L": True, "M": True}, bn1)

    # Scenario 2 parameters
    pS = inp["P_S"]
    pT_S = inp["P_T_given_S"]
    pT_notS = inp["P_T_given_notS"]
    pP_S = inp["P_P_given_S"]
    pP_notS = inp["P_P_given_notS"]
    pD_TP = inp["P_D_given_T_P"]
    pD_TnotP = inp["P_D_given_T_notP"]
    pD_notT_P = inp["P_D_given_notT_P"]
    pD_notT_notP = inp["P_D_given_notT_notP"]

    # Build BN for Scenario 2
    bn2 = build_scenario2(pS, pT_S, pT_notS, pP_S, pP_notS,
                          pD_TP, pD_TnotP, pD_notT_P, pD_notT_notP)

    # Required posterior probabilities
    pD_S = query("D", True, {"S": True}, bn2)
    pD = query("D", True, {}, bn2)
    pS_D = query("S", True, {"D": True}, bn2)

    # ---------------------------------------------------------
    # Write output file EXACTLY in required format
    # ---------------------------------------------------------
    with open("outputPS14.txt", "w") as f:

        f.write("PS14\n")
        f.write("Scenario 1 - Joint probability table\n")
        f.write("A L M Probability\n")

        for A, L, M, prob in joint_table:
            f.write(f"{'T' if A else 'F'} {'T' if L else 'F'} {'T' if M else 'F'} {prob:.4f}\n")

        f.write("Scenario 1: Network Intrusion Detection\n")
        f.write(f"P(A | L) = {pA_L:.4f}\n")
        f.write(f"P(A | M) = {pA_M:.4f}\n")
        f.write(f"P(A | L and M) = {pA_LM:.4f}\n")
        f.write("L and M are not independent without evidence.\n")
        f.write("L and M are conditionally independent given Attack.\n")

        f.write("Scenario 2: Secure Data Center Monitoring\n")
        f.write(f"P(D | S) = {pD_S:.4f}\n")
        f.write(f"P(D) = {pD:.4f}\n")
        f.write(f"P(S | D) = {pS_D:.4f}\n")
        
        # Evidence propagation explanation
        f.write("Evidence propagates forward from ServerFailure to TemperatureAlert and PowerAlert, and then to Shutdown.\n")
        f.write("For P(S | D), evidence also propagates backward from the observed Shutdown event to revise the belief in ServerFailure.\n")
        
        # Determine change direction
        if pS_D > pS:
            f.write(f"Observing Shutdown = True increases P(S) from {pS:.4f} to {pS_D:.4f}.\n")
        elif pS_D < pS:
            f.write(f"Observing Shutdown = True decreases P(S) from {pS:.4f} to {pS_D:.4f}.\n")
        else:
            f.write(f"Observing Shutdown = True does not change P(S) from {pS:.4f}.\n")
        
        f.write("Dependency paths: ServerFailure -> TemperatureAlert -> Shutdown; ServerFailure -> PowerAlert -> Shutdown.\n")

    print("outputPS14.txt generated successfully.")


if __name__ == "__main__":
    main()
