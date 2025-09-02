#include <iostream>
#include <valarray>
#include <vector>

int offset = 0;
double neuroneInputChance = 0.5;
double neuroneSpawnChance = 0.2;

std::string time(clock_t start) {
    double time = static_cast<double>(clock() - start) / CLOCKS_PER_SEC;
    std::string unite = "s";
    if (time < 1e-6) {
        time *= 1e9;
        unite = "ns";
    } else if (time < 1e-3) {
        time *= 1e6;
        unite = "us";
    } else if (time < 1) {
        time *= 1e3;
        unite = "ms";
    }
    return std::to_string(floor(time * 10) / 10) + unite;
}

struct Neurone {
    std::vector<int> inputsIndex;
    std::vector<double> weights;

    double compute(const std::vector<double> *outputs) const {
        double output = 0;
        for (int i = 0; i < inputsIndex.size(); ++i) {
            output += outputs->at(inputsIndex.at(i)) * weights.at(i);
        }
        return output;
    }
};

struct Brain {
    std::vector<Neurone> neurons;
    std::vector<double> outputs;
    double fitnessScore = 0;

    void compute(const std::vector<double> &inputs) {
        if (inputs.size() != offset) {
            throw std::invalid_argument(
                "input size must be " + std::to_string(offset) + " but is " + std::to_string(inputs.size()));
        }
        //const clock_t start = clock();
        outputs = inputs;
        /*for (int i = 0; i < offset; ++i) {
            outputs.push_back(inputs.at(i));
        }*/
        for (auto &neuron: neurons) {
            outputs.push_back(neuron.compute(&outputs));
        }

        //std::cout << "execution time: " << time(start) << std::endl;
    }

    double getOutput() const {
        return outputs.back();
    }

    void addFitnessScore(const double &score) {
        fitnessScore += score;
    }
};

double randomDouble(const double min, const double max) {
    return min + static_cast<double>(rand()) / (static_cast<double>(RAND_MAX) / (max - min));
}

int randomInt(const int min, const int max) {
    return min + static_cast<int>(rand()) / (static_cast<int>(RAND_MAX) / (max - min));
}

Neurone createRandomNeurone(const int &index) {
    Neurone neurone;
    for (int i = 0; i < (index + offset); ++i) {
        if (randomDouble(0, 1) < neuroneInputChance) {
            neurone.inputsIndex.push_back(i);
            neurone.weights.push_back(randomDouble(-2, 2));
        }
    }
    //at least one input
    if (neurone.inputsIndex.empty()) {
        neurone.inputsIndex.push_back(randomInt(0, index + offset));
        neurone.weights.push_back(randomDouble(-2, 2));
    }
    return neurone;
}

Brain createRandomBrain(int numNeurons) {
    if (numNeurons < 1) {
        numNeurons = 1;
    }
    Brain brain;
    for (int i = 0; i < numNeurons; i++) {
        brain.neurons.push_back(createRandomNeurone(i));
    }
    for (int i = 0; i < numNeurons + offset; ++i) {
        brain.outputs.push_back(0);
    }
    return brain;
}

Brain createCopyBrain(const Brain &brain) {
    Brain copy = brain;
    if (randomDouble(0, 1) < neuroneSpawnChance) {
        if (copy.neurons.size() == 1 || randomDouble(0, 1) < 0.5)
            copy.neurons.push_back(
                createRandomNeurone(copy.neurons.size()));
        else copy.neurons.pop_back();
    } else {
        int nIndex = 0;
        if (copy.neurons.size() > 1) {
            nIndex = randomInt(0, copy.neurons.size());
        }
        const int iIndex = randomInt(0, copy.neurons.at(nIndex).inputsIndex.size());
        if (randomDouble(0, 1) < 0.5) {
            copy.neurons.at(nIndex).inputsIndex.at(iIndex) = randomInt(0, nIndex + offset);
        } else {
            copy.neurons.at(nIndex).weights.at(iIndex) = randomDouble(-2, 2);
        }
    }
    return copy;
}

void printBrain(const Brain &brain) {
    for (int n = 0; n < brain.neurons.size(); ++n) {
        Neurone neurone = brain.neurons.at(n);
        std::cout << n + offset << ":" << std::endl;
        for (int i = 0; i < neurone.inputsIndex.size(); ++i) {
            std::cout << "  " << neurone.inputsIndex.at(i) << " " << neurone.weights.at(i) << std::endl;
        }
    }
}

void printSeparator() {
    std::cout << "##########" << std::endl;
}

struct Pool {
    std::vector<Brain> brains;

    double (*fitnessFunction)(const double &, const std::vector<double> &);

    double poolSize;

    Pool(const int &size, const int &numNeurons,
         double (*fitnessFunction)(const double &, const std::vector<double> &)) : fitnessFunction(
        fitnessFunction) {
        poolSize = size;
        for (int i = 0; i < size; ++i) {
            brains.push_back(createRandomBrain(numNeurons));
        }
    }

    void compute(const std::vector<double> &inputs, const bool &debug = false) {
        //const clock_t start = clock();
        for (auto &brain: brains) {
            if (debug) printBrain(brain);
            brain.compute(inputs);
            brain.addFitnessScore(fitnessFunction(brain.getOutput(), inputs));
        }
        //std::cout << "Pool execution time: " << time(start) << std::endl;
    }

    void select(const int &selectionSize) {
        std::ranges::sort(brains, [](const Brain &a, const Brain &b) {
            return a.fitnessScore > b.fitnessScore;
        });
        brains.resize(selectionSize);
        for (int i = 0; i < poolSize - selectionSize; ++i) {
            brains.push_back(createCopyBrain(brains.at(i % selectionSize)));
        }
    }

    void prepareCompute() {
        for (Brain &brain: brains) {
            brain.fitnessScore = 0;
        }
    }
};

double exec(const std::vector<double> &inputs) {
    return inputs.at(1) + inputs.at(0);
}

double fitnessFunction(const double &output, const std::vector<double> &inputs) {
    return log(1 / abs(exec(inputs) - output));
}

int main() {
    srand(time(nullptr));
    const std::vector<double> inputs = {18, 34};
    offset = inputs.size();
    const std::vector<std::vector<double> > tabs = {
        {1, 2}, {0, 1}, {8, 5}, {-2, 5}, {6,430}, {794, 479}, {-74, 784}, {-46, -71},
        {0.1, 0.4}, {1003838, 463838}
    };
    //Brain brain = createRandomBrain(5);
    //brain.compute(inputs);
    //std::cout << "output : " << brain.getOutput() << std::endl;
    /*printSeparator();
    for (const double o: brain.outputs) {
        std::cout << o << std::endl;
    }
    printSeparator();*/
    //printBrain(brain);
    Pool pool = Pool(40, 1, fitnessFunction);

    constexpr int generation = 100000;

    double bestScore = 0;
    const clock_t start = clock();
    for (int i = 0; i < generation; ++i) {
        bestScore = pool.brains.at(0).fitnessScore;
        pool.prepareCompute();
        for (const auto &inp: tabs) {
            pool.compute(inp);
        }
        pool.select(4);
        if (bestScore != pool.brains.at(0).fitnessScore) {
            std::cout << "Generation " << i << std::endl;
            std::cout << "best score : " << pool.brains.at(0).fitnessScore <<
                    std::endl;
            printBrain(pool.brains.at(0));
        }
    }
    std::cout << "Total execution time (" << generation << "): " << time(start) << std::endl;
    printSeparator();
    Brain best = pool.brains.at(0);
    std::cout << "best score : " << best.fitnessScore <<
            std::endl;
    printBrain(best);
    std::cout << "outputs : " << std::endl;
    for (const auto &inp: tabs) {
        best.compute(inp);
        std::cout << exec(inp) << " -> " << best.getOutput() << std::endl;
    }
    best.compute(inputs);
    std::cout << exec(inputs) << " -> " << best.getOutput() << " : " << fitnessFunction(
                best.getOutput(), inputs) <<
            std::endl;
    std::cout << fitnessFunction(
        best.getOutput(), inputs) * tabs.size() << std::endl;
    return 0;
}
