"""Small QAOA example for preventive maintenance scheduling.

The Industrial Engineering idea is a tiny preventive maintenance planning
problem: choose which machines to maintain while respecting a weekly budget.
This file keeps the modeling and quantum code together so a beginner can trace
the full workflow from data to a candidate schedule.
"""

from itertools import product

import pennylane as qml
from pennylane import numpy as np


MACHINES = [
    {
        "name": "CNC mill",
        "maintenance_cost": 4,
        "risk_reduction_benefit": 8.0,
        "downtime_impact": 2.0,
    },
    {
        "name": "Hydraulic press",
        "maintenance_cost": 2,
        "risk_reduction_benefit": 5.0,
        "downtime_impact": 1.0,
    },
    {
        "name": "Conveyor motor",
        "maintenance_cost": 3,
        "risk_reduction_benefit": 6.0,
        "downtime_impact": 1.5,
    },
    {
        "name": "Packaging robot",
        "maintenance_cost": 5,
        "risk_reduction_benefit": 9.0,
        "downtime_impact": 3.0,
    },
    {
        "name": "Air compressor",
        "maintenance_cost": 6,
        "risk_reduction_benefit": 10.0,
        "downtime_impact": 4.0,
    },
]

BUDGET = 10
DOWNTIME_WEIGHT = 0.5
PENALTY_STRENGTH = 2.0
N_QUBITS = len(MACHINES)


def schedule_metrics(schedule):
    """Return useful maintenance-planning totals for a binary schedule."""
    total_cost = sum(
        machine["maintenance_cost"] * decision
        for machine, decision in zip(MACHINES, schedule)
    )
    total_benefit = sum(
        machine["risk_reduction_benefit"] * decision
        for machine, decision in zip(MACHINES, schedule)
    )
    total_downtime = sum(
        machine["downtime_impact"] * decision
        for machine, decision in zip(MACHINES, schedule)
    )
    net_value = total_benefit - DOWNTIME_WEIGHT * total_downtime

    return {
        "total_cost": total_cost,
        "total_benefit": total_benefit,
        "total_downtime": total_downtime,
        "net_value": net_value,
        "is_budget_feasible": total_cost <= BUDGET,
    }


def qubo_energy(schedule):
    """QUBO-style energy that QAOA tries to minimize.

    The negative net value rewards maintenance with high expected risk reduction.
    The squared budget penalty discourages schedules that drift away from the
    weekly maintenance budget. In a larger project, more careful constraint
    handling would be useful; here the goal is a readable QAOA demonstration.
    """
    metrics = schedule_metrics(schedule)
    budget_gap = metrics["total_cost"] - BUDGET
    return -metrics["net_value"] + PENALTY_STRENGTH * budget_gap**2


def build_cost_hamiltonian():
    """Convert the binary QUBO objective into a Pauli-Z Hamiltonian."""
    costs = np.array([machine["maintenance_cost"] for machine in MACHINES])
    values = np.array(
        [
            machine["risk_reduction_benefit"]
            - DOWNTIME_WEIGHT * machine["downtime_impact"]
            for machine in MACHINES
        ]
    )

    # Linear QUBO terms: a_i * x_i, where x_i is 1 if machine i is maintained.
    linear = PENALTY_STRENGTH * (costs**2 - 2 * BUDGET * costs) - values
    z_coefficients = [-0.5 * coeff for coeff in linear]
    zz_terms = []

    # Pairwise QUBO terms from the squared budget penalty. Each x_i*x_j term
    # creates both a two-qubit Z_i Z_j term and extra one-qubit Z terms.
    for i in range(N_QUBITS):
        for j in range(i + 1, N_QUBITS):
            quadratic = 2 * PENALTY_STRENGTH * costs[i] * costs[j]

            # x_i*x_j = (1 - Z_i - Z_j + Z_i*Z_j) / 4.
            z_coefficients[i] -= 0.25 * quadratic
            z_coefficients[j] -= 0.25 * quadratic
            zz_terms.append((0.25 * quadratic, qml.PauliZ(i) @ qml.PauliZ(j)))

    coeffs = []
    observables = []

    for i, coeff in enumerate(z_coefficients):
        coeffs.append(float(coeff))
        observables.append(qml.PauliZ(i))

    for coeff, observable in zz_terms:
        coeffs.append(float(coeff))
        observables.append(observable)

    return qml.Hamiltonian(coeffs, observables)


def brute_force_best_schedule():
    """Evaluate all 2^5 possible schedules and keep the best feasible one."""
    best_schedule = None
    best_metrics = None

    for schedule in product([0, 1], repeat=N_QUBITS):
        metrics = schedule_metrics(schedule)
        if not metrics["is_budget_feasible"]:
            continue

        if best_metrics is None or metrics["net_value"] > best_metrics["net_value"]:
            best_schedule = tuple(schedule)
            best_metrics = metrics

    return best_schedule, best_metrics


def run_qaoa(p=2, steps=80, seed=7, show_progress=False):
    """Run a small PennyLane QAOA optimization and return the most likely bitstring."""
    np.random.seed(seed)

    cost_hamiltonian = build_cost_hamiltonian()
    mixer_hamiltonian = qml.qaoa.x_mixer(wires=range(N_QUBITS))
    device = qml.device("default.qubit", wires=N_QUBITS)

    def apply_qaoa_layers(params):
        for wire in range(N_QUBITS):
            qml.Hadamard(wires=wire)

        for layer in range(p):
            qml.qaoa.cost_layer(params[0, layer], cost_hamiltonian)
            qml.qaoa.mixer_layer(params[1, layer], mixer_hamiltonian)

    @qml.qnode(device)
    def cost_circuit(params):
        apply_qaoa_layers(params)
        return qml.expval(cost_hamiltonian)

    @qml.qnode(device)
    def probability_circuit(params):
        apply_qaoa_layers(params)
        return qml.probs(wires=range(N_QUBITS))

    params = 0.01 * np.random.random(size=(2, p), requires_grad=True)
    optimizer = qml.AdamOptimizer(stepsize=0.08)

    for step in range(steps):
        params = optimizer.step(cost_circuit, params)
        if show_progress and (step + 1) % 20 == 0:
            print(f"  QAOA optimization step {step + 1}/{steps}", flush=True)

    probabilities = probability_circuit(params)
    best_index = int(np.argmax(probabilities))
    bitstring = format(best_index, f"0{N_QUBITS}b")
    qaoa_schedule = tuple(int(bit) for bit in bitstring)

    return {
        "schedule": qaoa_schedule,
        "metrics": schedule_metrics(qaoa_schedule),
        "qubo_energy": qubo_energy(qaoa_schedule),
        "probability": float(probabilities[best_index]),
        "optimized_cost": float(cost_circuit(params)),
        "parameters": params,
    }


def selected_machine_names(schedule):
    """Return the names of machines selected for maintenance."""
    return [
        machine["name"]
        for machine, decision in zip(MACHINES, schedule)
        if decision == 1
    ]
