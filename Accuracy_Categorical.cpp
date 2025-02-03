#include "Accuracy_Categorical.h"

void Accuracy_Categorical::init(const MatrixWrapper& y, bool reinit) {
    // Empty implementation
}

// MatrixWrapper Accuracy_Categorical::compare(const MatrixWrapper& predictions, 
//                                           const MatrixWrapper& y) {
//     MatrixWrapper temp = y;
    
//     if(y.getCols()>1){
//         MatrixWrapper yM(y.argmax(1));
//         temp = yM;
//     }

//     return predictions.subtract(y).abs().sign().addScalar(-1).abs();
// }

MatrixWrapper Accuracy_Categorical::compare(const MatrixWrapper& predictions, 
                                          const MatrixWrapper& y) {
    // Convert one-hot encoded labels to class indices if needed
    MatrixWrapper y_compare = y;
    if (y.getCols() > 1) {
        y_compare = y.argmax(1);  // Convert one-hot to class indices
    }
    
    // Compare predictions with ground truth values
    return predictions.equals(y_compare);
}