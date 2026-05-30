import random
import copy
import numpy as np
import gymnasium as gym 
import os
from multiprocessing import Process, Queue

# CONFIG
ENABLE_WIND = False
WIND_POWER = 15.0
TURBULENCE_POWER = 0.0
GRAVITY = -10.0
RENDER_MODE = None
EPISODES = 1000
STEPS = 500

EVOLVE = True
NUM_ITERATIONS = 10

NUM_PROCESSES = os.cpu_count()
evaluationQueue = Queue()
evaluatedQueue = Queue()

nInputs = 8
nOutputs = 2
SHAPE = (nInputs,12,nOutputs)
GENOTYPE_SIZE = 0
for i in range(1, len(SHAPE)):
    GENOTYPE_SIZE += SHAPE[i-1]*SHAPE[i]

# Parameters
POPULATION_SIZE = 100
NUMBER_OF_GENERATIONS = 100
PROB_CROSSOVER = 0.9
PROB_MUTATION = 0.008/GENOTYPE_SIZE
ELITE_SIZE = 1
STD_DEV = 0.1

TOURNAMENT_SIZE = 2

# Crossover selection
CROSSOVER_ONE_POINT = False
CROSSOVER_TWO_POINTS = False
CROSSOVER_UNIFORM = True

def network(shape, observation,ind):
    #Computes the output of the neural network given the observation and the genotype
    x = observation[:]
    for i in range(1,len(shape)):
        y = np.zeros(shape[i])
        for j in range(shape[i]):
            for k in range(len(x)):
                y[j] += x[k]*ind[k+j*len(x)]
        x = np.tanh(y)
    return x


def check_successful_landing(observation):
    #Checks the success of the landing based on the observation
    x = observation[0]
    vy = observation[3]
    theta = observation[4]
    contact_left = observation[6]
    contact_right = observation[7]

    legs_touching = contact_left == 1 and contact_right == 1

    on_landing_pad = abs(x) <= 0.2

    stable_velocity = vy > -0.2
    stable_orientation = abs(theta) < np.deg2rad(20)
    stable = stable_velocity and stable_orientation
 
    if legs_touching and on_landing_pad and stable:
        return True
    return False

def objective_function(observation):
    # Computes the quality of the individual based on the given criteria
    x = observation[0]  # Horizontal distance to the center of the landing pad
    vy = observation[3]  # Vertical velocity
    theta = observation[4]  # Angle of the lander
    contact_left = observation[6]  # Left leg contact
    contact_right = observation[7]  # Right leg contact

    # Base fitness
    fitness = 0 

    # Penalize for being far from the center of the landing pad
    fitness -= (abs(x)/0.2) ** 2

    # Penalize for high vertical speed
    fitness -= (abs(vy)/0.2)** 2  

    # Penalize for having a larger tilt angle
    fitness -= (abs(theta) / np.deg2rad(20)) ** 2

    if contact_left == 1:
        fitness += 10 # Get reward if left leg is touching
    if contact_right == 1:
        fitness += 10 # Get reward if right leg is touching

    successful_landing = check_successful_landing(observation)# Check if the lander has landed successfully
    if successful_landing:
        fitness += 100  # Additional reward for landing successfully

    return fitness, successful_landing

def simulate(genotype, render_mode = None, seed=None, env = None):
    #Simulates an episode of Lunar Lander, evaluating an individual
    env_was_none = env is None
    if env is None:
        env = gym.make("LunarLander-v3", render_mode = render_mode, 
        continuous=True, gravity=GRAVITY, 
        enable_wind=ENABLE_WIND, wind_power=WIND_POWER, 
        turbulence_power=TURBULENCE_POWER)    
        
    observation, info = env.reset(seed=seed)

    for _ in range(STEPS):
        prev_observation = observation
        #Chooses an action based on the individual's genotype
        action = network(SHAPE, observation, genotype)
        observation, reward, terminated, truncated, info = env.step(action)        

        if terminated == True or truncated == True:
            break
    
    if env_was_none:    
        env.close()

    return objective_function(prev_observation)

def evaluate(evaluationQueue, evaluatedQueue):
    #Evaluates individuals until it receives None
    #This function runs on multiple processes
    
    env = gym.make("LunarLander-v3", render_mode = RENDER_MODE, 
        continuous=True, gravity=GRAVITY, 
        enable_wind=ENABLE_WIND, wind_power=WIND_POWER, 
        turbulence_power=TURBULENCE_POWER)    
    while True:
        ind = evaluationQueue.get()

        if ind is None:
            break
            
        ind['fitness'] = simulate(ind['genotype'], seed = None, env = env)[0]
                
        evaluatedQueue.put(ind)
    env.close()
    
def evaluate_population(population):
    #Evaluates a list of individuals using multiple processes
    for i in range(len(population)):
        evaluationQueue.put(population[i])
    new_pop = []
    for i in range(len(population)):
        ind = evaluatedQueue.get()
        new_pop.append(ind)
    return new_pop

def generate_initial_population():
    #Generates the initial population
    population = []
    for i in range(POPULATION_SIZE):
        #Each individual is a dictionary with a genotype and a fitness value
        #At this time, the fitness value is None
        #The genotype is a list of floats sampled from a uniform distribution between -1 and 1
        
        genotype = []
        for j in range(GENOTYPE_SIZE):
            genotype += [random.uniform(-1,1)]
        population.append({'genotype': genotype, 'fitness': None})
    return population

def parent_selection(population):
    #Select an individual from the population
    
    # Tournament selection
    # Select a random sample of individuals from the population
    torneio = random.sample(population, TOURNAMENT_SIZE)
    
    # Get the best individual from this tournament
    best = torneio[0]
    for i in range(1, TOURNAMENT_SIZE):
        if torneio[i]['fitness'] > best['fitness']:
            best = torneio[i]
    
    return copy.deepcopy(best)
def crossover(p1, p2):
    #Create an offspring from the individuals p1 and p2

    p1genotype = p1['genotype']
    p2genotype = p2['genotype']
    offspring_genotype = []

    if CROSSOVER_ONE_POINT:
        # The offspring is going to take a random part of the parent p1 and the rest of the parent p2
        
        size = len(p1genotype)

        crossover_point = random.random() # Get random crossover point

        point = int(size * crossover_point)
        offspring_genotype = p1genotype[:point] + p2genotype[point:]

    elif CROSSOVER_TWO_POINTS:
        # The offspring is going to take a random part between first and second crossoverpoint of the parent p2 and the rest of the parent p1
        
        size = len(p1genotype)

        crossover_point1 = random.random()# Get random crossover point
        crossover_point2 = random.random()# Get random crossover point

        point1 = int(size * crossover_point1)
        point2 = int(size * crossover_point2)

        if point1 > point2:
            point1, point2 = point2, point1 # Swap points if were inverted

        offspring_genotype = p1genotype[:point1] + p2genotype[point1:point2] + p1genotype[point2:]

    elif CROSSOVER_UNIFORM:
        for i in range(len(p1genotype)):
            if random.random() < 0.5: # The offspring has the same chance of taking the gene from p1 or p2
                offspring_genotype.append(p1genotype[i])
            else:
                offspring_genotype.append(p2genotype[i])
            
    return {'genotype': offspring_genotype, 'fitness': None}

def mutation(p):
    #Mutate the individual p
    
    new_genotype = []
    for gene in p['genotype']:
        if random.random() < PROB_MUTATION:
            gene += random.gauss(0, STD_DEV) # Do a small random change to the gene
            gene = np.clip(gene, -1, 1) # Clip the value to be between -1 and 1 to avoid out of bounds
        new_genotype.append(gene)

    return {'genotype': new_genotype, 'fitness': None}
    
def survival_selection(population, offspring):
    #reevaluation of the elite
    offspring.sort(key = lambda x: x['fitness'], reverse=True)
    p = evaluate_population(population[:ELITE_SIZE])
    new_population = p + offspring[ELITE_SIZE:]
    new_population.sort(key = lambda x: x['fitness'], reverse=True)
    return new_population    
        
def evolution():
    #Create evaluation processes
    evaluation_processes = []
    for i in range(NUM_PROCESSES):
        evaluation_processes.append(Process(target=evaluate, args=(evaluationQueue, evaluatedQueue)))
        evaluation_processes[-1].start()
    
    #Create initial population
    bests = []
    population = list(generate_initial_population())
    population = evaluate_population(population)
    population.sort(key = lambda x: x['fitness'], reverse=True)
    best = (population[0]['genotype']), population[0]['fitness']
    bests.append(best)
    
    #Iterate over generations
    for gen in range(NUMBER_OF_GENERATIONS):
        offspring = []
        
        #create offspring
        while len(offspring) < POPULATION_SIZE:
            if random.random() < PROB_CROSSOVER:
                p1 = parent_selection(population)
                p2 = parent_selection(population)
                ni = crossover(p1, p2)

            else:
                ni = parent_selection(population)
                
            ni = mutation(ni)
            offspring.append(ni)
            
        #Evaluate offspring
        offspring = evaluate_population(offspring)

        #Apply survival selection
        population = survival_selection(population, offspring)
        
        #Print and save the best of the current generation
        best = (population[0]['genotype']), population[0]['fitness']
        bests.append(best)
        print(f'Best of generation {gen}: {best[1]}')

    #Stop evaluation processes
    for i in range(NUM_PROCESSES):
        evaluationQueue.put(None)
    for p in evaluation_processes:
        p.join()
        
    #Return the list of bests
    return bests

def load_bests(fname):
    #Load bests from file
    bests = []
    with open(fname, 'r') as f:
        for line in f:
            fitness, shape, genotype = line.split('\t')
            bests.append(( eval(fitness),eval(shape), eval(genotype)))
    return bests

if __name__ == '__main__':

    if EVOLVE:
        seeds = [964, 952, 364, 913, 140, 726, 112, 631, 881, 844, 965, 672, 335, 611, 457, 591, 551, 538, 673, 437, 513, 893, 709, 489, 788, 709, 751, 467, 596, 976]
        for i in range(NUM_ITERATIONS):    
            #print(f'Iteration {i}:')
            random.seed(seeds[i])
            bests = evolution()

            with open(f'log{i}.txt', 'w') as f:
                for b in bests:
                    f.write(f'{b[1]}\t{SHAPE}\t{b[0]}\n')
    

    # Validate individuals
    avg_fitness_total = 0
    success_rate_total = 0

    for i in range(NUM_ITERATIONS):
        print(f'Validating iteration {i}...')
        bests = load_bests(f'log{i}.txt')
        b = bests[-1]
        SHAPE = b[1]
        ind = b[2]

        ind = {'genotype': ind, 'fitness': None}

        ntests = 1000
        fit, success = 0, 0
        for j in range(1, ntests + 1):
            f, s = simulate(ind['genotype'], render_mode=RENDER_MODE, seed=None)
            fit += f
            success += s

        avg_fitness = fit / ntests
        success_rate = success / ntests * 100

        print(f'Iteration {i} - Average Fitness: {avg_fitness}')
        print(f'Iteration {i} - Success Rate: {success_rate}%')

        avg_fitness_total += avg_fitness
        success_rate_total += success_rate

    # Calculate and print overall averages
    avg_fitness_total /= NUM_ITERATIONS
    success_rate_total /= NUM_ITERATIONS

    print(f'Overall Average Fitness: {avg_fitness_total}')
    print(f'Overall Success Rate: {success_rate_total}%')
