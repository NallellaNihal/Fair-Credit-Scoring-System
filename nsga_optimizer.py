import numpy as np
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize


class EMOOProblem(ElementwiseProblem):
    def __init__(self):
        super().__init__(
            n_var=3,
            n_obj=3,
            n_constr=0,
            xl=np.array([0.1, 0.1, 0.1]),
            xu=np.array([2.0, 2.0, 2.0])
        )

    def _evaluate(self, x, out, *args, **kwargs):
        accuracy_weight = x[0]
        fairness_weight = x[1]
        explainability_weight = x[2]

        objective_accuracy = 1 / accuracy_weight
        objective_fairness = fairness_weight
        objective_explainability = explainability_weight

        out["F"] = [
            objective_accuracy,
            objective_fairness,
            objective_explainability
        ]


def run_nsga2():
    problem = EMOOProblem()

    algorithm = NSGA2(pop_size=30)

    result = minimize(
        problem,
        algorithm,
        termination=("n_gen", 20),
        seed=1,
        verbose=True
    )

    return result.X, result.F