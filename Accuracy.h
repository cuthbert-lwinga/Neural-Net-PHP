#ifndef ACCURACY_H
#define ACCURACY_H

#include "matrixwrapper.h"
#include <stdexcept>

class Accuracy {
protected:
    double accumulated_sum = 0.0;
    int accumulated_count = 0;
    
public:
    virtual ~Accuracy() = default;

    // Interface methods
    virtual void init(const MatrixWrapper& y, bool reinit = false) {}
    virtual double calculate(const MatrixWrapper& predictions, const MatrixWrapper& y);
    virtual double calculate_accumulated() const;
    virtual void new_pass();
    
    // Pure virtual comparison method for specific accuracy types
    virtual MatrixWrapper compare(const MatrixWrapper& predictions, 
                                const MatrixWrapper& y) = 0;

    virtual std::unique_ptr<Accuracy> clone() const = 0;


};

#endif // ACCURACY_H