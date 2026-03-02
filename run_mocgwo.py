from optimizers.mocgwo import MOCGWO
from optimizers.fitness import evaluate_solution

dim = 5


lb = [1e-5, 1e-6, 0.5, 5, 0.05]
ub = [5e-4, 1e-3, 0.9, 40, 0.5]

print("MOCGWO script started...")
optimizer = MOCGWO(
    obj_function=evaluate_solution,
    dim=dim,
    lb=lb,
    ub=ub,
    population=6,
    iterations=4
)

wolves, fitness = optimizer.optimize()

print("Optimization completed")