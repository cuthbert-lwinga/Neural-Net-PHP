#ifndef UTILITY_H
#define UTILITY_H

#include <vector>
#include <cmath>
#include <random>
#include <tuple>

class utility {
public:
    static std::tuple<std::vector<std::vector<double>>, std::vector<double>> 
    spiral_data(int samples = 100, int classes = 3) {
        // Initialize random number generator
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> r_dist(0, 1);

        // Initialize vectors
        int points_per_class = samples / classes;
        int total_points = points_per_class * classes;
        std::vector<std::vector<double>> X(total_points, std::vector<double>(2));  // 2D vector for x,y coordinates
        std::vector<double> y(total_points);  // 1D vector for labels

        for (int class_number = 0; class_number < classes; class_number++) {
            int ix = points_per_class * class_number;
            
            for (int i = 0; i < points_per_class; i++) {
                double r = 0.01 + 16 * (i / static_cast<double>(points_per_class));
                double t = 1.75 * class_number + (3.5 * i / points_per_class) + 
                          (r_dist(gen) * 0.2);

                // Set X values (x, y coordinates)
                X[ix + i][0] = r * sin(t * 2.5);  // x coordinate
                X[ix + i][1] = r * cos(t * 2.5);  // y coordinate
                
                // Set y value (class label)
                y[ix + i] = class_number;
            }
        }

        return std::make_tuple(X, y);
    }
};

#endif