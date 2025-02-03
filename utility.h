#ifndef UTILITY_H
#define UTILITY_H

#include <vector>
#include <cmath>
#include <random>
#include <tuple>

class utility {
public:
    static std::tuple<std::vector<std::vector<double>>, std::vector<double>> spiral_data(int samples = 100, int classes = 3);

    static std::tuple<std::vector<std::vector<double>>, std::vector<double>> sine_data(int samples = 1000) ;

};

#endif