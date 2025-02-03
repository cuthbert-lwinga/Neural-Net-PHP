main.o: main.cpp matrixwrapper.h eigen/Eigen/Dense eigen/Eigen/Core \
  eigen/Eigen/src/Core/util/DisableStupidWarnings.h \
  eigen/Eigen/src/Core/util/Macros.h \
  eigen/Eigen/src/Core/util/MKL_support.h \
  eigen/Eigen/src/Core/util/Constants.h eigen/Eigen/src/Core/util/Meta.h \
  eigen/Eigen/src/Core/util/ForwardDeclarations.h \
  eigen/Eigen/src/Core/util/StaticAssert.h \
  eigen/Eigen/src/Core/util/XprHelper.h \
  eigen/Eigen/src/Core/util/Memory.h \
  eigen/Eigen/src/Core/util/IntegralConstant.h \
  eigen/Eigen/src/Core/util/SymbolicIndex.h \
  eigen/Eigen/src/Core/NumTraits.h eigen/Eigen/src/Core/MathFunctions.h \
  eigen/Eigen/src/Core/GenericPacketMath.h \
  eigen/Eigen/src/Core/MathFunctionsImpl.h \
  eigen/Eigen/src/Core/arch/NEON/PacketMath.h \
  eigen/Eigen/src/Core/arch/NEON/MathFunctions.h \
  eigen/Eigen/src/Core/arch/NEON/Complex.h \
  eigen/Eigen/src/Core/arch/CUDA/Half.h \
  eigen/Eigen/src/Core/arch/CUDA/PacketMathHalf.h \
  eigen/Eigen/src/Core/arch/CUDA/TypeCasting.h \
  eigen/Eigen/src/Core/arch/Default/Settings.h \
  eigen/Eigen/src/Core/functors/TernaryFunctors.h \
  eigen/Eigen/src/Core/functors/BinaryFunctors.h \
  eigen/Eigen/src/Core/functors/UnaryFunctors.h \
  eigen/Eigen/src/Core/functors/NullaryFunctors.h \
  eigen/Eigen/src/Core/functors/StlFunctors.h \
  eigen/Eigen/src/Core/functors/AssignmentFunctors.h \
  eigen/Eigen/src/Core/arch/CUDA/Complex.h \
  eigen/Eigen/src/Core/util/IndexedViewHelper.h \
  eigen/Eigen/src/Core/ArithmeticSequence.h eigen/Eigen/src/Core/IO.h \
  eigen/Eigen/src/Core/DenseCoeffsBase.h \
  eigen/Eigen/src/Core/DenseBase.h \
  eigen/Eigen/src/Core/../plugins/CommonCwiseUnaryOps.h \
  eigen/Eigen/src/Core/../plugins/BlockMethods.h \
  eigen/Eigen/src/Core/../plugins/IndexedViewMethods.h \
  eigen/Eigen/src/Core/MatrixBase.h \
  eigen/Eigen/src/Core/../plugins/CommonCwiseBinaryOps.h \
  eigen/Eigen/src/Core/../plugins/MatrixCwiseUnaryOps.h \
  eigen/Eigen/src/Core/../plugins/MatrixCwiseBinaryOps.h \
  eigen/Eigen/src/Core/EigenBase.h eigen/Eigen/src/Core/Product.h \
  eigen/Eigen/src/Core/CoreEvaluators.h \
  eigen/Eigen/src/Core/AssignEvaluator.h eigen/Eigen/src/Core/Assign.h \
  eigen/Eigen/src/Core/ArrayBase.h \
  eigen/Eigen/src/Core/../plugins/ArrayCwiseUnaryOps.h \
  eigen/Eigen/src/Core/../plugins/ArrayCwiseBinaryOps.h \
  eigen/Eigen/src/Core/util/BlasUtil.h \
  eigen/Eigen/src/Core/DenseStorage.h eigen/Eigen/src/Core/NestByValue.h \
  eigen/Eigen/src/Core/ReturnByValue.h eigen/Eigen/src/Core/NoAlias.h \
  eigen/Eigen/src/Core/PlainObjectBase.h eigen/Eigen/src/Core/Matrix.h \
  eigen/Eigen/src/Core/Array.h eigen/Eigen/src/Core/CwiseTernaryOp.h \
  eigen/Eigen/src/Core/CwiseBinaryOp.h \
  eigen/Eigen/src/Core/CwiseUnaryOp.h \
  eigen/Eigen/src/Core/CwiseNullaryOp.h \
  eigen/Eigen/src/Core/CwiseUnaryView.h \
  eigen/Eigen/src/Core/SelfCwiseBinaryOp.h eigen/Eigen/src/Core/Dot.h \
  eigen/Eigen/src/Core/StableNorm.h eigen/Eigen/src/Core/Stride.h \
  eigen/Eigen/src/Core/MapBase.h eigen/Eigen/src/Core/Map.h \
  eigen/Eigen/src/Core/Ref.h eigen/Eigen/src/Core/Block.h \
  eigen/Eigen/src/Core/VectorBlock.h eigen/Eigen/src/Core/IndexedView.h \
  eigen/Eigen/src/Core/Transpose.h eigen/Eigen/src/Core/DiagonalMatrix.h \
  eigen/Eigen/src/Core/Diagonal.h eigen/Eigen/src/Core/DiagonalProduct.h \
  eigen/Eigen/src/Core/Redux.h eigen/Eigen/src/Core/Visitor.h \
  eigen/Eigen/src/Core/Fuzzy.h eigen/Eigen/src/Core/Swap.h \
  eigen/Eigen/src/Core/CommaInitializer.h \
  eigen/Eigen/src/Core/GeneralProduct.h eigen/Eigen/src/Core/Solve.h \
  eigen/Eigen/src/Core/Inverse.h eigen/Eigen/src/Core/SolverBase.h \
  eigen/Eigen/src/Core/PermutationMatrix.h \
  eigen/Eigen/src/Core/Transpositions.h \
  eigen/Eigen/src/Core/TriangularMatrix.h \
  eigen/Eigen/src/Core/SelfAdjointView.h \
  eigen/Eigen/src/Core/products/GeneralBlockPanelKernel.h \
  eigen/Eigen/src/Core/products/Parallelizer.h \
  eigen/Eigen/src/Core/ProductEvaluators.h \
  eigen/Eigen/src/Core/products/GeneralMatrixVector.h \
  eigen/Eigen/src/Core/products/GeneralMatrixMatrix.h \
  eigen/Eigen/src/Core/SolveTriangular.h \
  eigen/Eigen/src/Core/products/GeneralMatrixMatrixTriangular.h \
  eigen/Eigen/src/Core/products/SelfadjointMatrixVector.h \
  eigen/Eigen/src/Core/products/SelfadjointMatrixMatrix.h \
  eigen/Eigen/src/Core/products/SelfadjointProduct.h \
  eigen/Eigen/src/Core/products/SelfadjointRank2Update.h \
  eigen/Eigen/src/Core/products/TriangularMatrixVector.h \
  eigen/Eigen/src/Core/products/TriangularMatrixMatrix.h \
  eigen/Eigen/src/Core/products/TriangularSolverMatrix.h \
  eigen/Eigen/src/Core/products/TriangularSolverVector.h \
  eigen/Eigen/src/Core/BandMatrix.h eigen/Eigen/src/Core/CoreIterators.h \
  eigen/Eigen/src/Core/ConditionEstimator.h \
  eigen/Eigen/src/Core/BooleanRedux.h eigen/Eigen/src/Core/Select.h \
  eigen/Eigen/src/Core/VectorwiseOp.h eigen/Eigen/src/Core/Random.h \
  eigen/Eigen/src/Core/Replicate.h eigen/Eigen/src/Core/Reverse.h \
  eigen/Eigen/src/Core/ArrayWrapper.h \
  eigen/Eigen/src/Core/GlobalFunctions.h \
  eigen/Eigen/src/Core/util/ReenableStupidWarnings.h eigen/Eigen/LU \
  eigen/Eigen/src/misc/Kernel.h eigen/Eigen/src/misc/Image.h \
  eigen/Eigen/src/LU/FullPivLU.h eigen/Eigen/src/LU/PartialPivLU.h \
  eigen/Eigen/src/LU/Determinant.h eigen/Eigen/src/LU/InverseImpl.h \
  eigen/Eigen/Cholesky eigen/Eigen/src/Cholesky/LLT.h \
  eigen/Eigen/src/Cholesky/LDLT.h eigen/Eigen/QR eigen/Eigen/Jacobi \
  eigen/Eigen/src/Jacobi/Jacobi.h eigen/Eigen/Householder \
  eigen/Eigen/src/Householder/Householder.h \
  eigen/Eigen/src/Householder/HouseholderSequence.h \
  eigen/Eigen/src/Householder/BlockHouseholder.h \
  eigen/Eigen/src/QR/HouseholderQR.h \
  eigen/Eigen/src/QR/FullPivHouseholderQR.h \
  eigen/Eigen/src/QR/ColPivHouseholderQR.h \
  eigen/Eigen/src/QR/CompleteOrthogonalDecomposition.h eigen/Eigen/SVD \
  eigen/Eigen/src/misc/RealSvd2x2.h \
  eigen/Eigen/src/SVD/UpperBidiagonalization.h \
  eigen/Eigen/src/SVD/SVDBase.h eigen/Eigen/src/SVD/JacobiSVD.h \
  eigen/Eigen/src/SVD/BDCSVD.h eigen/Eigen/Geometry \
  eigen/Eigen/src/Geometry/OrthoMethods.h \
  eigen/Eigen/src/Geometry/EulerAngles.h \
  eigen/Eigen/src/Geometry/Homogeneous.h \
  eigen/Eigen/src/Geometry/RotationBase.h \
  eigen/Eigen/src/Geometry/Rotation2D.h \
  eigen/Eigen/src/Geometry/Quaternion.h \
  eigen/Eigen/src/Geometry/AngleAxis.h \
  eigen/Eigen/src/Geometry/Transform.h \
  eigen/Eigen/src/Geometry/Translation.h \
  eigen/Eigen/src/Geometry/Scaling.h \
  eigen/Eigen/src/Geometry/Hyperplane.h \
  eigen/Eigen/src/Geometry/ParametrizedLine.h \
  eigen/Eigen/src/Geometry/AlignedBox.h \
  eigen/Eigen/src/Geometry/Umeyama.h eigen/Eigen/Eigenvalues \
  eigen/Eigen/src/Eigenvalues/Tridiagonalization.h \
  eigen/Eigen/src/Eigenvalues/RealSchur.h \
  eigen/Eigen/src/Eigenvalues/./HessenbergDecomposition.h \
  eigen/Eigen/src/Eigenvalues/EigenSolver.h \
  eigen/Eigen/src/Eigenvalues/./RealSchur.h \
  eigen/Eigen/src/Eigenvalues/SelfAdjointEigenSolver.h \
  eigen/Eigen/src/Eigenvalues/./Tridiagonalization.h \
  eigen/Eigen/src/Eigenvalues/GeneralizedSelfAdjointEigenSolver.h \
  eigen/Eigen/src/Eigenvalues/HessenbergDecomposition.h \
  eigen/Eigen/src/Eigenvalues/ComplexSchur.h \
  eigen/Eigen/src/Eigenvalues/ComplexEigenSolver.h \
  eigen/Eigen/src/Eigenvalues/./ComplexSchur.h \
  eigen/Eigen/src/Eigenvalues/RealQZ.h \
  eigen/Eigen/src/Eigenvalues/GeneralizedEigenSolver.h \
  eigen/Eigen/src/Eigenvalues/./RealQZ.h \
  eigen/Eigen/src/Eigenvalues/MatrixBaseEigenvalues.h layer_dense.h \
  Layer.h utility.h Activation_ReLU.h Activation_Softmax.h \
  Loss_CategoricalCrossentropy.h Loss.h \
  Activation_Softmax_Loss_CategoricalCrossentropy.h Optimizer.h \
  Optimizer_SGD.h Optimizer.cpp Optimizer_Adagrad.h Optimizer_RMSprop.h \
  Optimizer_Adam.h Layer_Dropout.h Activation_Sigmoid.h \
  Loss_BinaryCrossentropy.h Activation_Linear.h Loss_MeanSquaredError.h \
  Loss_MeanAbsoluteError.h Model.h Accuracy.h Accuracy_Categorical.h
