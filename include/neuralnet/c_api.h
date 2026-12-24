/* Plain C interface to the library, for PHP FFI (and any other language that can call C).
 *
 * Built into the shared library (`make shared`: libneuralnet.so / .dylib / neuralnet.dll).
 * PHP loads this header text with FFI::cdef(), so keep it to plain C declarations.
 *
 * Rules:
 *  - Functions that can fail return NULL (or -1); nn_last_error() then says why. Errors are
 *    per thread. No C++ exception ever crosses this boundary.
 *  - Pointers returned by a function on a model (output tensors, JSON strings) belong to that
 *    model and stay valid until the next call on the same model or nn_free(). Copy them first.
 *  - One model must not be used by two threads at once; load one per thread instead.
 */
#ifndef NEURALNET_C_API_H
#define NEURALNET_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  define NN_API __declspec(dllexport)
#else
#  define NN_API __attribute__((visibility("default")))
#endif

typedef struct nn_model nn_model;

/* Library version, e.g. "0.5.0". */
NN_API const char* nn_version(void);
/* Why the last failing call on this thread failed ("" if none). */
NN_API const char* nn_last_error(void);
/* Number of worker threads used for the maths (0 = keep the default: NEURALNET_THREADS or all cores).
   Only takes effect before the first model runs. */
NN_API void nn_set_threads(int threads);

/* Loads a .nnp model file. NULL on error. */
NN_API nn_model* nn_load(const char* path);
NN_API void nn_free(nn_model* model);

/* The model's header as JSON: {"input_shape": [...], "metadata": {...}, "tokenizer": "wordpiece"|"bytes"|null,
   "layers": N, "parameters": N}. */
NN_API const char* nn_info(nn_model* model);

/* Runs the model on a float32 tensor (row-major, dimension 0 = batch). Writes the output shape into
   out_shape (room for 8 sizes) and out_ndim, and returns the output values. NULL on error. */
NN_API const float* nn_predict(nn_model* model, const float* input, const int64_t* shape, int ndim,
                               int64_t* out_shape, int* out_ndim);

/* Text models: `count` texts, stored one after another in `texts` (UTF-8, no terminators needed) with
   their byte lengths in `lengths`. Tokenizes with the model's own tokenizer, runs the model, and
   returns the output like nn_predict ([count, ...]). */
NN_API const float* nn_text(nn_model* model, const char* texts, const int64_t* lengths, int count,
                            int64_t* out_shape, int* out_ndim);

/* Token ids for one text as JSON ([101, 7592, 102]). */
NN_API const char* nn_tokenize(nn_model* model, const char* text, int64_t length);

/* Image models. `image` holds an encoded file (JPEG, PNG, BMP, GIF...) of `size` bytes.
   Each returns JSON, or NULL on error. */
/* Detectors: [{"label": "face", "score": 0.97, "box": [x1, y1, x2, y2], "keypoints": {"left_eye": [x, y], ...}}].
   conf / iou <= 0 keep the model's own settings. */
NN_API const char* nn_detect(nn_model* model, const char* image, size_t size, float conf, float iou);
/* Image classifiers: [{"label": "apple", "score": 0.9}, ...], best first, at most top_k. */
NN_API const char* nn_classify(nn_model* model, const char* image, size_t size, int top_k);
/* Text-line readers: {"text": "Protein 12.5g", "confidence": 0.98}. */
NN_API const char* nn_ocr(nn_model* model, const char* image, size_t size);
/* Text-line detectors: [{"box": [x1, y1, x2, y2], "score": 0.93}, ...], top to bottom. */
NN_API const char* nn_text_lines(nn_model* model, const char* image, size_t size);

/* Training (dense chains: dense, activations, dropout, flatten). Build the model as a .nnp file with
   starting weights, nn_load() it, then:
   nn_compile: spec is JSON {"loss": "categorical_crossentropy"|"binary_crossentropy"|"mean_squared_error"|
     "mean_absolute_error", "optimizer": {"type": "sgd"|"adagrad"|"rmsprop"|"adam"|"adamw", "learning_rate": 0.001,
     "decay": 0, "momentum": 0, "epsilon": 1e-7, "rho": 0.9, "beta_1": 0.9, "beta_2": 0.999, "weight_decay": 0.01},
     "accuracy": "categorical"|"binary"|"regression"|null}. Resets optimizer state. Returns 0, or -1 on error. */
NN_API int nn_compile(nn_model* model, const char* spec_json);
/* Seeds the generator dropout uses, so a run can be repeated. */
NN_API void nn_set_seed(uint64_t seed);
/* One epoch: rows of x (shape xshape, dimension 0 = rows) in the given order (n row indices; NULL = in order),
   `batch` rows per step (0 = all). Returns JSON {"loss", "data_loss", "regularization_loss", "accuracy"}
   (accuracy null without a metric), or NULL on error. */
NN_API const char* nn_train_epoch(nn_model* model, const float* x, const int64_t* xshape, int xndim,
                                  const float* y, const int64_t* yshape, int yndim, const int64_t* order, int64_t batch);
/* Loss and accuracy on data without training, same JSON as nn_train_epoch. */
NN_API const char* nn_evaluate(nn_model* model, const float* x, const int64_t* xshape, int xndim,
                               const float* y, const int64_t* yshape, int yndim, int64_t batch);
/* Writes the model (with its current weights) to a .nnp file. Returns 0, or -1 on error. */
NN_API int nn_save(nn_model* model, const char* path);

#ifdef __cplusplus
}
#endif

#endif /* NEURALNET_C_API_H */
