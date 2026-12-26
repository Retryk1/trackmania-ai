"""The breeding AI: 100 small brains per generation, the best 2 become parents."""
import numpy as np

N_INPUTS = 21
N_HIDDEN = 16
N_OUTPUTS = 4                       # accelerate, brake, left, right
POPULATION = 100
MUTATION_RATE = 0.15                # chance each number in a brain changes
MUTATION_SIZE = 0.2                 # how big a change is
STUCK_GENERATIONS = 20              # no improvement this long: make mutations bigger


def genome_size():
    return (N_INPUTS + 1) * N_HIDDEN + (N_HIDDEN + 1) * N_OUTPUTS


def random_genome(rng):
    return rng.normal(0, 0.5, genome_size()).astype(np.float32)


def decide(genome, inputs):
    """Run one brain on what the car sees. Returns the 4 keys as True/False."""
    a = (N_INPUTS + 1) * N_HIDDEN
    w1 = genome[:a].reshape(N_INPUTS + 1, N_HIDDEN)
    w2 = genome[a:].reshape(N_HIDDEN + 1, N_OUTPUTS)
    hidden = np.tanh(np.append(inputs, 1.0) @ w1)
    out = np.append(hidden, 1.0) @ w2
    return out > 0


def breed(mom, dad, rng, boost):
    """A child gets each number from mom or dad at random, then a few mutations."""
    child = np.where(rng.random(mom.shape) < 0.5, mom, dad)
    mutate = rng.random(child.shape) < MUTATION_RATE
    child = child + mutate * rng.normal(0, MUTATION_SIZE * boost, child.shape)
    return child.astype(np.float32)


def next_generation(genomes, scores, rng, boost):
    """Best 2 survive unchanged as cars 0 and 1; 98 children fill the rest.

    Returns the new genomes and, for each car, which 2 cars of the old
    generation are its parents (for the family tree)."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    a, b = int(order[0]), int(order[1])
    new = [genomes[a].copy(), genomes[b].copy()]
    parents = [(a, a), (b, b)]
    for _ in range(POPULATION - 2):
        new.append(breed(genomes[a], genomes[b], rng, boost))
        parents.append((a, b))
    return new, parents
