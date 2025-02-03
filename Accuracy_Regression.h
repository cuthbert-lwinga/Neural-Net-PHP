#ifndef ACCURACY_REGRESSION_H
#define ACCURACY_REGRESSION_H

#include "Accuracy.h"
#include "matrixwrapper.h"

class Accuracy_Regression : public Accuracy {
private:
    double precision = 0.0;

public:
    void init(const MatrixWrapper& y, bool reinit = false) override;

    std::unique_ptr<Accuracy> clone() const override {
      return std::make_unique<Accuracy_Regression>(*this);
    }

protected:
    MatrixWrapper compare(const MatrixWrapper& predictions, 
                         const MatrixWrapper& y) override;
};

#endif // ACCURACY_REGRESSION_H