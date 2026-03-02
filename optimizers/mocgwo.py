import numpy as np
import random


class ChaoticMap:
    @staticmethod
    def logistic(x, r=3.99):
        return r * x * (1 - x)


class MOCGWO:
    def __init__(self, obj_function, dim, lb, ub, population=8, iterations=5):
        self.obj_function = obj_function
        self.dim = dim
        self.lb = np.array(lb)
        self.ub = np.array(ub)
        self.population = population
        self.iterations = iterations

        self.wolves = np.zeros((population, dim))
        self.fitness = []

    def initialize(self):
        x = random.random()
        for i in range(self.population):
            for d in range(self.dim):
                x = ChaoticMap.logistic(x)
                self.wolves[i, d] = self.lb[d] + x * (self.ub[d] - self.lb[d])

    def optimize(self):

        self.initialize()

        for iter in range(self.iterations):

            fitness_list = []
            for i in range(self.population):
                print(f"Evaluating wolf {i+1}/{self.population}")
                fitness = self.obj_function(self.wolves[i])
                print("Fitness:", fitness)
                fitness_list.append(fitness)

            self.fitness.append(fitness_list)

            fitness_array = np.array(fitness_list)

            # Multi-objective ranking (simple sum normalization for now)
            scores = fitness_array.sum(axis=1)

            alpha = self.wolves[np.argmin(scores)]
            beta = self.wolves[np.argsort(scores)[1]]
            delta = self.wolves[np.argsort(scores)[2]]

            a = 2 - iter * (2 / self.iterations)

            for i in range(self.population):
                for d in range(self.dim):
                    r1, r2 = random.random(), random.random()

                    A1 = 2 * a * r1 - a
                    C1 = 2 * r2
                    D_alpha = abs(C1 * alpha[d] - self.wolves[i, d])
                    X1 = alpha[d] - A1 * D_alpha

                    self.wolves[i, d] = np.clip(X1, self.lb[d], self.ub[d])

            print(f"Iteration {iter+1}/{self.iterations} completed")

        return self.wolves, self.fitness