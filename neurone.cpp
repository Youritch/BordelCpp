#include <iostream>
#include <vector>

using namespace std;

class neurone {
public:
    neurone(int id, int offsets) : id(id) {
        std::cout << "Neurone " << id << " created." << std::endl;

    }
    ~neurone() {
        std::cout << "Neurone " << id << " destroyed." << std::endl;
    }
    double compute(){

    }
private:
    int id;
    vector<double> weights;
    vector<int> inputs;
    int* offset;
};