# Quantum-Assisted Preventive Maintenance Scheduling Using QAOA in PennyLane

This is a small, beginner-friendly Python project that models a simple Industrial
Engineering optimization problem with PennyLane.

## Industrial Engineering Problem

A factory has 5 machines. Each machine has:

- a preventive maintenance cost,
- an expected risk-reduction benefit,
- and a downtime impact.

The planning question is:

> Which machines should receive preventive maintenance this week while staying
> within the maintenance budget?

Each machine is represented by a binary decision:

- `1` = maintain the machine
- `0` = do not maintain the machine

This is similar to a small maintenance scheduling or capital allocation problem:
the planner wants useful risk reduction without exceeding limited resources.

## What QAOA Means Here

The Quantum Approximate Optimization Algorithm, or QAOA, is a variational quantum
algorithm for optimization problems. In simple terms, QAOA prepares a quantum
state over possible binary schedules, then adjusts circuit parameters so better
schedules become more likely when measured.

In this project, QAOA is used as a learning example for a tiny 5-qubit binary
optimization problem. One qubit represents one machine.

## Binary Decision Model

For each machine `i`, the decision variable is:

```text
x_i = 1 if machine i is maintained
x_i = 0 otherwise
```

The model rewards high risk-reduction benefit and penalizes downtime impact:

```text
net value = total benefit - 0.5 * total downtime impact
```

The QUBO-style cost function converts the problem into an energy that QAOA tries
to minimize:

```text
energy = -net value + penalty * (total maintenance cost - budget)^2
```

The brute-force baseline checks all `2^5 = 32` possible schedules and selects the
best budget-feasible schedule.

## Install Requirements

```bash
pip install -r requirements.txt
```

## Run the Project

```bash
python main.py
```

## Example Output

The exact QAOA probability can vary slightly by PennyLane or NumPy version, but
with the fixed random seed the output should look similar to this:

```text
Quantum-Assisted Preventive Maintenance Scheduling
Using a small QAOA simulation in PennyLane

Machine data
------------
0: CNC mill | cost=4 | benefit=8.0 | downtime=2.0
1: Hydraulic press | cost=2 | benefit=5.0 | downtime=1.0
2: Conveyor motor | cost=3 | benefit=6.0 | downtime=1.5
3: Packaging robot | cost=5 | benefit=9.0 | downtime=3.0
4: Air compressor | cost=6 | benefit=10.0 | downtime=4.0

Classical brute-force best feasible solution
--------------------------------------------
Schedule bitstring: 01110
Selected machines: Hydraulic press, Conveyor motor, Packaging robot
Total cost: 10
Total benefit: 20.0
Total downtime impact: 5.5
Net objective value: 17.25
QUBO energy: -17.25
Budget feasible: True

QAOA most likely solution
-------------------------
Schedule bitstring: 01110
Selected machines: Hydraulic press, Conveyor motor, Packaging robot
Total cost: 10
Total benefit: 20.0
Total downtime impact: 5.5
Net objective value: 17.25
QUBO energy: -17.25
Budget feasible: True
QAOA probability of this schedule: 0.103

Comparison
----------
Same selected schedule: True
Classical objective value: 17.25
QAOA objective value: 17.25
QAOA optimized expected Hamiltonian cost: -3.81
```

## Learning Project Note

This project is intentionally small and educational. It demonstrates introductory
applied quantum optimization modeling with PennyLane and QAOA. It does not claim
quantum advantage over classical optimization.
