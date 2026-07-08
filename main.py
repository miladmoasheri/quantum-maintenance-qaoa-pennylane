"""Command-line entry point for the preventive maintenance QAOA demo."""

print("Loading PennyLane and project code...", flush=True)

from maintenance_qaoa import (
    MACHINES,
    brute_force_best_schedule,
    qubo_energy,
    run_qaoa,
    selected_machine_names,
)


def format_schedule(schedule):
    return "".join(str(bit) for bit in schedule)


def print_machine_data():
    print("Machine data")
    print("------------")
    for index, machine in enumerate(MACHINES):
        print(
            f"{index}: {machine['name']} | "
            f"cost={machine['maintenance_cost']} | "
            f"benefit={machine['risk_reduction_benefit']} | "
            f"downtime={machine['downtime_impact']}"
        )
    print()


def print_result(label, schedule, metrics, probability=None):
    selected = selected_machine_names(schedule)
    selected_text = ", ".join(selected) if selected else "None"

    print(label)
    print("-" * len(label))
    print(f"Schedule bitstring: {format_schedule(schedule)}")
    print(f"Selected machines: {selected_text}")
    print(f"Total cost: {metrics['total_cost']}")
    print(f"Total benefit: {metrics['total_benefit']:.1f}")
    print(f"Total downtime impact: {metrics['total_downtime']:.1f}")
    print(f"Net objective value: {metrics['net_value']:.2f}")
    print(f"QUBO energy: {qubo_energy(schedule):.2f}")
    print(f"Budget feasible: {metrics['is_budget_feasible']}")

    if probability is not None:
        print(f"QAOA probability of this schedule: {probability:.3f}")

    print()


def main():
    print("Quantum-Assisted Preventive Maintenance Scheduling")
    print("Using a small QAOA simulation in PennyLane")
    print()

    print_machine_data()

    classical_schedule, classical_metrics = brute_force_best_schedule()
    print("Running QAOA optimization. This may take a few seconds...")
    qaoa_result = run_qaoa(p=2, steps=80, seed=7, show_progress=True)
    print()

    print_result(
        "Classical brute-force best feasible solution",
        classical_schedule,
        classical_metrics,
    )
    print_result(
        "QAOA most likely solution",
        qaoa_result["schedule"],
        qaoa_result["metrics"],
        probability=qaoa_result["probability"],
    )

    same_schedule = classical_schedule == qaoa_result["schedule"]
    print("Comparison")
    print("----------")
    print(f"Same selected schedule: {same_schedule}")
    print(f"Classical objective value: {classical_metrics['net_value']:.2f}")
    print(f"QAOA objective value: {qaoa_result['metrics']['net_value']:.2f}")
    print(f"QAOA optimized expected Hamiltonian cost: {qaoa_result['optimized_cost']:.2f}")
    print()
    print(
        "Note: This is a learning project. It demonstrates how QAOA can be "
        "modeled for a small Industrial Engineering scheduling problem, but it "
        "does not claim quantum advantage."
    )


if __name__ == "__main__":
    main()
