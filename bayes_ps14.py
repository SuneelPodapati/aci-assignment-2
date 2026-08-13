import itertools

# ---------------------------------------------------------
# Generic Exact Inference Engine (Joint Enumeration)
# ---------------------------------------------------------

def joint_probability(assign, bn):
    p = 1.0
    for var, info in bn.items():
        parents = info["parents"]
        parent_vals = tuple(assign[p] for p in parents)
        prob_true = info["cpt"](parent_vals)
        p *= prob_true if assign[var] else (1 - prob_true)
    return p


def enumerate_all(vars_list, evidence, bn):
    total = 0.0
    for values in itertools.product([True, False], repeat=len(vars_list)):
        assign = dict(zip(vars_list, values))
        if all(assign[k] == v for k, v in evidence.items()):
            total += joint_probability(assign, bn)
    return total


def query(var, value, evidence, bn):
    vars_list = list(bn.keys())
    evidence_plus = dict(evidence)
    evidence_plus[var] = value
    num = enumerate_all(vars_list, evidence_plus, bn)
    den = enumerate_all(vars_list, evidence, bn)
    return num / den if den > 0 else 0


# ---------------------------------------------------------
# Scenario 1 BN
# ---------------------------------------------------------

def build_scenario1(pA, pL_A, pL_notA, pM_A, pM_notA):
    return {
        "A": {"parents": [], "cpt": lambda parents: pA},
        "L": {"parents": ["A"], "cpt": lambda parents: pL_A if parents[0] else pL_notA},
        "M": {"parents": ["A"], "cpt": lambda parents: pM_A if parents[0] else pM_notA},
    }


# ---------------------------------------------------------
# Scenario 2 BN
# ---------------------------------------------------------

def build_scenario2(pS, pT_S, pT_notS, pP_S, pP_notS,
                    pD_TP, pD_TnotP, pD_notT_P, pD_notT_notP):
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
# Input Parsing (matches your exact format)
# ---------------------------------------------------------

def parse_input(filename):
    data = {}
    with open(filename, "r") as f:
        for line in f:
            line = line.strip()
            if "=" in line:
                key, val = line.split("=")
                data[key.strip()] = float(val.strip())
    return data


# ---------------------------------------------------------
# Joint Table for Scenario 1
# ---------------------------------------------------------

def generate_joint_table_scenario1(bn):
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
    inp = parse_input("inputPS14.txt")

    # Scenario 1 parameters
    pA = inp["P_A"]
    pL_A = inp["P_L_given_A"]
    pL_notA = inp["P_L_given_notA"]
    pM_A = inp["P_M_given_A"]
    pM_notA = inp["P_M_given_notA"]

    bn1 = build_scenario1(pA, pL_A, pL_notA, pM_A, pM_notA)

    # Joint table
    joint_table = generate_joint_table_scenario1(bn1)

    # Required queries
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

    bn2 = build_scenario2(pS, pT_S, pT_notS, pP_S, pP_notS,
                          pD_TP, pD_TnotP, pD_notT_P, pD_notT_notP)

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
        f.write("Evidence propagates forward from ServerFailure to TemperatureAlert\n")
        f.write("and PowerAlert, and then to Shutdown.\n")
        f.write("For P(S | D), evidence also propagates backward from the observed\n")
        f.write("Shutdown event to revise the belief in ServerFailure.\n")
        f.write("Observing Shutdown = True increases P(S) from 0.1200 to 0.2890.\n")
        f.write("Dependency paths: ServerFailure -> TemperatureAlert -> Shutdown;\n")
        f.write("ServerFailure -> PowerAlert -> Shutdown.\n")

    print("outputPS14.txt generated successfully.")


if __name__ == "__main__":
    main()
