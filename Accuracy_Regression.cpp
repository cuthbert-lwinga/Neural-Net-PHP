#include "Accuracy_Regression.h"

void Accuracy_Regression::init(const MatrixWrapper& y, bool reinit) {
    if (precision == 0.0 || reinit) {
        precision = y.std(-1).getItem(0, 0) / 250.0;
    }
}

MatrixWrapper Accuracy_Regression::compare(const MatrixWrapper& predictions, 
                                         const MatrixWrapper& y) {
    // Get absolute differences
    MatrixWrapper diff = (predictions - y).abs();
    
    // Create binary mask: 1 where diff < precision, 0 otherwise
    // Use matrix math operations to achieve comparison:
    // 1. multiply by -1 to negate the differences
    // 2. add precision to get positive values where diff < precision
    // 3. relu to keep positive values
    // 4. sign to convert to binary mask
    return ((diff * -1.0).addScalar(precision)).relu(0.0, 0.0).sign();
}