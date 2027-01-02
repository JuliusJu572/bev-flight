/* Per-cell statistics over 5x5 projected RGB patches. No camera state, map
   coordinates or model weights are kept here. See vision/fusion.py for the
   NumPy reference. Use explicit binary32 operations in the same order. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <string.h>

#define SAMPLES 25
#define CHANNELS 3
#define SUMMARY 10

static float luminance(const float *rgb)
{
    return (rgb[0] + rgb[1] + rgb[2]) / 3.0f;
}

static float sq(float x)
{
    /* The reference materialises squared values before reduction. Prevent
       the compiler from replacing that pair with a fused multiply-add. */
    volatile float result = x * x;
    return result;
}

static void summarize(unsigned char *out, const unsigned char *pixels,
                      const unsigned char *mask, const float *lut)
{
    float patch[SAMPLES][CHANNELS], lum[SAMPLES];
    float avg[3] = {0}, var[3] = {0}, chroma[3], dev[3] = {0};
    float count = 0.0f, minimum = 1.0f, maximum = 0.0f;
    float result[SUMMARY];
    for (int j = 0; j < SAMPLES; ++j) {
        if (!mask[j]) continue;
        count += 1.0f;
        for (int k = 0; k < CHANNELS; ++k) {
            patch[j][k] = lut[pixels[j*CHANNELS + k]];
            avg[k] += patch[j][k];
        }
        const float y = luminance(patch[j]);
        lum[j] = y;
        if (y < minimum) minimum = y;
        if (y > maximum) maximum = y;
    }
    if (!count) count = 1.0f;
    for (int k = 0; k < CHANNELS; ++k) avg[k] /= count;
    const float mean = luminance(avg);
    for (int k = 0; k < CHANNELS; ++k)
        chroma[k] = (avg[k] - mean) / (0.06f + mean);
    for (int j = 0; j < SAMPLES; ++j) {
        if (!mask[j]) continue;
        for (int k = 0; k < CHANNELS; ++k) {
            const float value = patch[j][k];
            const float fraction = (value - lum[j]) / (0.06f + lum[j]);
            var[k] += sq(value - avg[k]);
            dev[k] += sq(fraction - chroma[k]);
        }
    }
    for (int k = 0; k < CHANNELS; ++k) {
        result[k] = avg[k];
        result[3 + k] = sqrtf(var[k] / count);
        result[6 + k] = sqrtf(dev[k] / count);
    }
    result[9] = maximum - minimum;
    memcpy(out, result, sizeof(result));
}

static PyObject *patch_stats(PyObject *self, PyObject *args)
{
    (void)self;
    Py_buffer pixels, mask;
    if (!PyArg_ParseTuple(args, "y*y*:patch_stats", &pixels, &mask)) return NULL;
    PyObject *result = NULL;
    const Py_ssize_t stride = SAMPLES * CHANNELS;
    if (pixels.len % stride != 0 || mask.len != pixels.len / CHANNELS ||
            pixels.itemsize != 1 || mask.itemsize != 1 || sizeof(float) != 4) {
        PyErr_SetString(PyExc_ValueError, "expected byte RGB and a byte mask for each 5x5 patch");
        goto finish;
    }
    const Py_ssize_t n = pixels.len / stride;
    const Py_ssize_t row_bytes = SUMMARY * sizeof(float);
    /* row_bytes is smaller than the validated input stride, so n * row_bytes
       cannot exceed PY_SSIZE_T_MAX. */
    result = PyBytes_FromStringAndSize(NULL, n * row_bytes);
    if (result != NULL && n > 0) {
        unsigned char *dst = (unsigned char *)PyBytes_AS_STRING(result);
        const unsigned char *src = (const unsigned char *)pixels.buf;
        const unsigned char *keep = (const unsigned char *)mask.buf;
        float lut[256];
        for (int k = 0; k < 256; ++k) lut[k] = (float)k / 255.0f;
        for (Py_ssize_t j = 0; j < n; ++j)
            summarize(dst+j*row_bytes, src+j*stride, keep+j*SAMPLES, lut);
    }
finish:
    PyBuffer_Release(&pixels);
    PyBuffer_Release(&mask);
    return result;
}

static PyMethodDef methods[] = {
    {"patch_stats", patch_stats, METH_VARARGS,
     "Binary32 RGB mean, deviation, chroma deviation and luminance span per cell."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef texture_module = {
    PyModuleDef_HEAD_INIT, "_bevflight_texture", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__bevflight_texture(void)
{
    return PyModule_Create(&texture_module);
}
