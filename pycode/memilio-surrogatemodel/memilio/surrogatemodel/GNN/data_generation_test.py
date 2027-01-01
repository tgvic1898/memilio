import numpy as np
import memilio.simulation as mio
import memilio.simulation.osecir as osecir

# Small model with one age group
model = osecir.Model(1)
age = mio.AgeGroup(0)

model.parameters.TimeExposed[age] = 3.335
model.parameters.TimeInfectedNoSymptoms[age] = 2.74
model.parameters.TimeInfectedSymptoms[age] = 7.0
model.parameters.TimeInfectedSevere[age] = 5.0
model.parameters.TimeInfectedCritical[age] = 7.0

model.parameters.RelativeTransmissionNoSymptoms[age] = 1.0
model.parameters.TransmissionProbabilityOnContact[age] = 0.06
model.parameters.RecoveredPerInfectedNoSymptoms[age] = 0.25
model.parameters.RiskOfInfectionFromSymptomatic[age] = 0.25
model.parameters.MaxRiskOfInfectionFromSymptomatic[age] = 0.5
model.parameters.SeverePerInfectedSymptoms[age] = 0.02
model.parameters.CriticalPerSevere[age] = 0.075
model.parameters.DeathsPerCritical[age] = 0.05

# Baseline contact matrix: 10 contacts
contacts = model.parameters.ContactPatterns.cont_freq_mat
contacts[0].baseline = np.array([[10.0]])

# Reduction by 50 % from day 2 on
contacts.add_damping(
    mio.Damping(
        coeffs=np.array([[0.5]]),
        t=2.0,
        level=0,
        type=0,
    )
)

# Initial population
model.populations[age, osecir.InfectionState.Exposed] = 10
model.populations[age, osecir.InfectionState.InfectedNoSymptoms] = 10
model.populations.set_difference_from_group_total_AgeGroup(
    (age, osecir.InfectionState.Susceptible),
    10_000,
)
model.apply_constraints()

# Value after the damping was added, but before the parameter study
before = float(contacts.get_matrix_at(3.0)[0, 0])

graph = osecir.ModelGraph()
graph.add_node(0, model)

study = osecir.GraphParameterStudy(graph, 0.0, 4.0, 0.5, 1)
graph_run = study.run()[0]

# Contact matrix of the model that is actually simulated
simulated_model = graph_run.get_node(0).property.model
after = float(
    simulated_model.parameters.ContactPatterns.cont_freq_mat
    .get_matrix_at(3.0)[0, 0]
)

print(f"Before the parameter study: {before:.2f}")
print(f"In the simulation:          {after:.2f}")