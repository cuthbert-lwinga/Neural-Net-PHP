#include "Accuracy.h"
#include <stdexcept>
#include <iostream>
double Accuracy::calculate(const MatrixWrapper& predictions, const MatrixWrapper& y) {
    // Get comparison results (1s for correct, 0s for incorrect)
    MatrixWrapper comparisons = compare(predictions, y);
    // Calculate batch accuracy (mean of comparisons)
    double batch_accuracy = comparisons.mean(-1).getItem(0, 0);
    
    // Update accumulated values
    accumulated_sum += comparisons.sum(-1,0.0).getItem(0, 0);  // Total correct
    accumulated_count += comparisons.getRows();            // Total samples
    
    return batch_accuracy;
}

double Accuracy::calculate_accumulated() const {
    if (accumulated_count == 0) {
        throw std::runtime_error("Cannot calculate accumulated accuracy - no data accumulated");
    }
    return accumulated_sum / accumulated_count;
}

void Accuracy::new_pass() {
    accumulated_sum = 0.0;
    accumulated_count = 0;
}