import itertools

# ------------------------------
# Generic Exact Inference Engine
# ------------------------------

def joint_probability(assign, bn):
    """
    Compute joint probability for a single assignment.
    bn is a dict:
        bn[var] = {
            "parents": [...],
            "cpt": function returning P(var=True | parents)
        }
    assign is a dict: {"A": True, "L": False, ...}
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
        # Check consistency with evidence
        consistent = all(assign[k] == v for k, v in evidence.items())
        if consistent:
            total += joint_probability(assign, bn)
    return total


def query(var, value, evidence, bn):
    """
    Compute P(var=value | evidence)
    """
    vars_list = list(bn.keys())

    # numerator: P(var=value AND evidence)
    evidence_plus = dict(evidence)
    evidence_plus[var] = value
    num = enumerate_all(vars_list, evidence_plus, bn)

    # denominator: P(evidence)
    den = enumerate_all(vars_list, evidence, bn)

    return num / den if den > 0 else 0


# ------------------------------
# Scenario 1 BN Construction
# ------------------------------

def build_scenario1(pA, pL_A, pL_notA, pM_A, pM_notA):
    bn = {
        "A": {
            "parents": [],
            "cpt": lambda parents: pA
        },
        "L": {
            "parents": ["A"],
            "cpt": lambda parents: pL_A if parents[0] else pL_notA
        },
        "M": {
            "parents": ["A"],
            "cpt": lambda parents: pM_A if parents[0] else pM_notA
        }
    }
    return bn


# ------------------------------
# Scenario 2 BN Construction
# ------------------------------

def build_scenario2(pS, pT_S, pT_notS, pP_S, pP_notS,
                    pD_TP, pD_TnotP, pD_notT_P, pD_notT_notP):
    bn = {
        "S": {
            "parents": [],
            "cpt": lambda parents: pS
        },
        "T": {
            "parents": ["S"],
            "cpt": lambda parents: pT_S if parents[0] else pT_notS
        },
        "P": {
            "parents": ["S"],
            "cpt": lambda parents: pP_S if parents[0] else pP_notS
        },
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
    return bn


# ------------------------------
# Input Parsing
# ------------------------------

def parse_input(filename):
    data = {}
    with open(filename, "r") as f:
        for line in f:
            line = line.strip()
            if "=" in line:
                key, val = line.split("=")
                data[key.strip()] = float(val.strip())
    return data


# ------------------------------
# Main Execution
# ------------------------------

def main():
    inp = parse_input("inputPS14.txt")

    # Scenario 1 parameters
    pA = inp["P_A"]
    pL_A = inp["P_L_given_A"]
    pL_notA = inp["P_L_given_notA"]
    pM_A = inp["P_M_given_A"]
    pM_notA = inp["P_M_given_notA"]

    bn1 = build_scenario1(pA, pL_A, pL_notA, pM_A, pM_notA)

    # Compute required values
    pA_given_L = query("A", True, {"L": True}, bn1)
    pA_given_M = query("A", True, {"M": True}, bn1)
    pA_given_LM = query("A", True, {"L": True, "M": True}, bn1)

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

    pD_given_S = query("D", True, {"S": True}, bn2)
    pD = query("D", True, {}, bn2)
    pS_given_D = query("S", True, {"D": True}, bn2)

    # Write output
    with open("outputPS14.txt", "w") as f:
        f.write("Scenario 1 Results\n")
        f.write(f"P(A | L) = {pA_given_L:.4f}\n")
        f.write(f"P(A | M) = {pA_given_M:.4f}\n")
        f.write(f"P(A | L, M) = {pA_given_LM:.4f}\n\n")

        f.write("Scenario 2 Results\n")
        f.write(f"P(D | S) = {pD_given_S:.4f}\n")
        f.write(f"P(D) = {pD:.4f}\n")
        f.write(f"P(S | D) = {pS_given_D:.4f}\n")

    print("outputPS14.txt generated.")


if __name__ == "__main__":
    main()
