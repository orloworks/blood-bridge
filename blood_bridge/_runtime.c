// Runtime for generated, typed calls. No mathematical kernels live here.
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <numpy/arrayscalars.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const double *data;
    npy_intp length, cols;
    union { double d; uint32_t i; uint64_t l; };
} Arg;

enum Layout { R_F64, R_NONNEGATIVE, R_SCALAR, R_LENGTH, R_WINDOWS, R_ROWS, R_MATMUL, R_FIXED,
              R_RECORD, R_BUFFER, R_MASK, R_LIKE, R_FLAT, R_REDUCE };

typedef struct {
    const char *contract, *key, *name, *symbol;
    int compact;
    const char *args;
    enum Layout layout;
    npy_intp count;
    int source, scratch, reusable;
    const char **fields;
    double (*call)(void *, const Arg *, void *, size_t);
    int (*dtype)(const Arg *);
} Method;

/* CALL_SITES */
static const Method methods[] = {
/* METHODS */
};

typedef struct {
    const Method *op;
    void *handle, *fn;
    int32_t (*trap)(void);
    PyObject *error, *keys, *env, *initial, *environ;
} Binding;

static const char *env_value(PyObject *key) {
    const char *value = getenv(PyBytes_AS_STRING(key));
    return value ? value : "";
}

// Check the same dictionary that supplies the Python library override.
// An absent key is the usual case. Keep getenv for other environments.
static int override_changed(const Binding *b) {
    if (!b->environ)
        return strcmp(env_value(b->env), PyBytes_AS_STRING(b->initial)) != 0;
    PyObject *value = PyDict_GetItemWithError(b->environ, b->env);
    if (!value && PyErr_Occurred()) return -1;
    if (value == b->initial) return 0;
    if (!value || !b->initial) return 1;
    return PyObject_RichCompareBool(value, b->initial, Py_NE);
}

static void release(PyObject *capsule) {
    Binding *b = PyCapsule_GetPointer(capsule, "blood_bridge.method");
    if (b->handle) dlclose(b->handle);
    Py_XDECREF(b->error);
    Py_XDECREF(b->keys);
    Py_XDECREF(b->env);
    Py_XDECREF(b->initial);
    Py_XDECREF(b->environ);
    PyMem_Free(b);
}

// Noncanonical inputs take the existing Python conversion/validation path.
static int integer(PyObject *x, uint64_t limit, uint64_t *v) {
    if (!x || !PyLong_CheckExact(x)) return 0;
    *v = PyLong_AsUnsignedLongLong(x);
    if (PyErr_Occurred()) { PyErr_Clear(); return 0; }
    return *v < limit;
}

static int vector(PyObject *obj, char kind, int compact, Arg *a) {
    if (!PyArray_CheckExact(obj)) return 0;
    PyArrayObject *x = (PyArrayObject *)obj;
    int dims = PyArray_NDIM(x);
    if (PyArray_TYPE(x) != NPY_DOUBLE || !PyArray_ISCARRAY_RO(x) ||
        !PyArray_ISNOTSWAPPED(x) || dims > 2 || (kind == 'v' && dims != 1) ||
        (kind == 'r' && !dims)) return 0;
    a->data = PyArray_DATA(x);
    a->length = PyArray_SIZE(x);
    a->cols = dims ? PyArray_DIM(x, dims - 1) : 1;
    return a->length < (1 << 28) && (!compact || a->length > 0);
}

static int layout(PyObject *obj, npy_intp *capacity, npy_intp *count, npy_intp *stride) {
    uint64_t size, value;
    if (!PyDict_CheckExact(obj) || PyDict_GET_SIZE(obj) != 2 ||
        !integer(PyDict_GetItemString(obj, "capacity"), 1 << 28, &size) || !size) return 0;
    *capacity = (npy_intp)size;
    if (integer(PyDict_GetItemString(obj, "length"), size + 1, &value)) {
        *count = (npy_intp)value;
    } else if (integer(PyDict_GetItemString(obj, "row_width"), 1 << 28, &value) && value) {
        *stride = (npy_intp)value;
        *count = *capacity;
    } else return 0;
    return 1;
}

static PyObject *record(Binding *b, double *values) {
    PyObject *result = PyDict_New();
    if (!result) return NULL;
    for (npy_intp i = 0; i < b->op->count; ++i) {
        PyObject *value = PyFloat_FromDouble(values[i]);
        if (!value || PyDict_SetItem(result, PyTuple_GET_ITEM(b->keys, i), value) < 0) {
            Py_XDECREF(value);
            Py_DECREF(result);
            return NULL;
        }
        Py_DECREF(value);
    }
    return result;
}

static PyObject *scalar_result(int dtype, double scalar) {
    if (dtype == NPY_BOOL) {
        PyArrayScalar_RETURN_BOOL_FROM_LONG(scalar != 0);
    }
    if (dtype == NPY_INTP) {
        if (!(scalar >= 0 && scalar < (1 << 28)) || (double)(npy_intp)scalar != scalar)
            return PyErr_Format(PyExc_ValueError, "Invalid index result");
        npy_intp index = (npy_intp)scalar;
        PyArray_Descr *desc = PyArray_DescrFromType(NPY_INTP);
        if (!desc) return NULL;
        PyObject *result = PyArray_Scalar(&index, desc, NULL);
        Py_DECREF(desc);
        return result;
    }
    PyObject *value = PyArrayScalar_New(Double);
    if (value) PyArrayScalar_VAL(value, Double) = scalar;
    return value;
}

// Keep the mutable result separate from borrowed inputs, even for out=x.
// Copy only after the kernel and trap checks succeed. The Python wrapper
// provides the same semantics for larger arrays without unbounded stack use.
enum { SMALL_OUTPUT = 256 };

static PyObject *write_small(Binding *b, const Arg *args, PyArrayObject *source,
                             PyObject *target, npy_intp count) {
    if (!PyArray_CheckExact(target)) Py_RETURN_NOTIMPLEMENTED;
    PyArrayObject *dest = (PyArrayObject *)target;
    if (PyArray_TYPE(dest) != NPY_DOUBLE || !PyArray_ISCARRAY(dest) ||
        !PyArray_ISNOTSWAPPED(dest) || !PyArray_SAMESHAPE(dest, source))
        Py_RETURN_NOTIMPLEMENTED;
    double values[SMALL_OUTPUT];
    double status = b->op->call(b->fn, args, values, (size_t)count);
    int trap = b->trap();
    if (trap)
        return PyErr_Format(PyExc_RuntimeError, "%s: Blood trap %d", b->op->name, trap);
    if (status != 1)
        return PyObject_CallFunction(b->error, "si", b->op->name, (int)status);
    memcpy(PyArray_DATA(dest), values, (size_t)count * sizeof(double));
    return Py_NewRef(target);
}

static PyObject *invoke(PyObject *capsule, PyObject *const *args, Py_ssize_t nargs,
                        PyObject *names) {
    Binding *b = PyCapsule_GetPointer(capsule, "blood_bridge.method");
    const Method *op = b->op;
    enum Layout kind = op->layout;
    int argc = (int)strlen(op->args);
    PyObject *target = NULL;
    if (names && PyTuple_GET_SIZE(names)) {
        if (!op->reusable || nargs != argc || PyTuple_GET_SIZE(names) != 1 ||
            PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(names, 0), "out") != 0)
            Py_RETURN_NOTIMPLEMENTED;
        target = args[argc];
    } else if (op->reusable && nargs == argc + 1) {
        target = args[argc];
    } else if (nargs != argc + (kind == R_BUFFER)) Py_RETURN_NOTIMPLEMENTED;
    if (b->env) {
        int changed = override_changed(b);
        if (changed < 0) return NULL;
        if (changed) Py_RETURN_NOTIMPLEMENTED;
    }

    Arg a[32];
    npy_intp largest = 0;
    for (int i = 0; i < argc; ++i) {
        PyObject *obj = args[i];
        char type = op->args[i];
        uint64_t v;
        if (type == 'i' || type == 'l') {
            if (!integer(obj, UINT64_C(1) << (type == 'i' ? 32 : 53), &v)) Py_RETURN_NOTIMPLEMENTED;
            if (type == 'i') a[i].i = (uint32_t)v;
            else a[i].l = v;
        } else if (type == 'd') {
            if (PyFloat_CheckExact(obj)) a[i].d = PyFloat_AS_DOUBLE(obj);
            else if (PyLong_CheckExact(obj)) {
                a[i].d = PyLong_AsDouble(obj);
                if (PyErr_Occurred()) return NULL;
            } else Py_RETURN_NOTIMPLEMENTED;
        } else {
            if (!vector(obj, type, op->compact, &a[i])) Py_RETURN_NOTIMPLEMENTED;
            if (a[i].length > largest) largest = a[i].length;
        }
    }
    npy_intp count = op->count, capacity = 0, stride = 0;
    npy_intp dims[2], *shape = dims;
    int ndim = 1;
    if (op->compact) {
        PyArrayObject *x = (PyArrayObject *)args[op->source];
        for (int i = 0; i < argc; ++i) {
            if (op->args[i] == 's' && !PyArray_SAMESHAPE(x, (PyArrayObject *)args[i]))
                Py_RETURN_NOTIMPLEMENTED;
        }
        count = kind == R_REDUCE ? 1 : a[op->source].length;
        if (target && target != Py_None) {
            if (largest > SMALL_OUTPUT) Py_RETURN_NOTIMPLEMENTED;
            return write_small(b, a, x, target, count);
        }
        if (kind == R_LIKE || kind == R_MASK) { ndim = PyArray_NDIM(x); shape = PyArray_DIMS(x); }
    } else if (kind == R_BUFFER) {
        if (!layout(args[argc], &capacity, &count, &stride)) Py_RETURN_NOTIMPLEMENTED;
    } else if (kind == R_LENGTH || kind == R_MASK) count = a[0].length;
    else if (kind == R_SCALAR) count = 1;
    else if (kind == R_ROWS || kind == R_MATMUL) {
        npy_intp width = a[kind == R_ROWS ? 1 : 2].i;
        if (!width || !a[0].length || a[0].length % width) Py_RETURN_NOTIMPLEMENTED;
        count = a[0].length / width;
        if (kind == R_MATMUL) {
            if (!a[1].length || a[1].length % width) Py_RETURN_NOTIMPLEMENTED;
            npy_intp cols = a[1].length / width;
            if (count > ((1 << 28) - 1) / cols) Py_RETURN_NOTIMPLEMENTED;
            count *= cols;
        }
    }
    else if (kind == R_WINDOWS) {
        if (a[1].i < 2 || a[1].i > a[0].length) Py_RETURN_NOTIMPLEMENTED;
        dims[0] = a[0].length - a[1].i + 1;
        dims[1] = 2;
        ndim = 2;
        count = 2 * dims[0];
    }
    if (kind != R_BUFFER) capacity = count;
    if (op->scratch && a[0].length > capacity) capacity = a[0].length;
    if (kind != R_WINDOWS) dims[0] = capacity;

    double scalar = 0;
    void *out = &scalar;
    PyArrayObject *result = NULL;
    if (kind != R_F64 && kind != R_NONNEGATIVE && kind != R_REDUCE &&
        !(kind == R_SCALAR && capacity == 1)) {
        result = (PyArrayObject *)PyArray_SimpleNew(ndim, shape, kind == R_MASK ? NPY_BOOL : NPY_DOUBLE);
        if (!result) return NULL;
        out = PyArray_DATA(result);
        // The public buffer contract allows unwritten slots. Compact views
        // are opt-in for kernels that fully initialize every result.
        if (kind == R_BUFFER) memset(out, 0, count * sizeof(double));
    }

    PyThreadState *thread = largest >= 4096 || capacity >= 4096 ? PyEval_SaveThread() : NULL;
    double status = op->call(b->fn, a, out, (size_t)capacity);
    int trap = b->trap();
    if (thread) PyEval_RestoreThread(thread);
    if (trap) {
        Py_XDECREF(result);
        return PyErr_Format(PyExc_RuntimeError, "%s: Blood trap %d", op->name, trap);
    }
    if (kind == R_F64 || (kind == R_NONNEGATIVE && status >= 0))
        return PyFloat_FromDouble(status);
    if (kind == R_BUFFER) {
        if (status <= 0) count = 0;
        else if (stride) count = ((int64_t)status - 1) * stride;
        else if (status != 1) {
            Py_DECREF(result);
            return PyObject_CallFunction(b->error, "sis", op->name, (int)status, "expected a single fixed-length result");
        }
        if (count > capacity) {
            Py_DECREF(result);
            return PyObject_CallFunction(b->error, "sis", op->name, (int)status, "output exceeds declared capacity");
        }
    } else if (status != 1 || kind == R_NONNEGATIVE) {
        Py_XDECREF(result);
        if (kind == R_NONNEGATIVE) return PyObject_CallFunction(b->error, "sd", op->name, status);
        return PyObject_CallFunction(b->error, "si", op->name, (int)status);
    }
    if (kind == R_REDUCE)
        return scalar_result(op->dtype ? op->dtype(a) : NPY_DOUBLE, scalar);
    if (kind == R_RECORD || kind == R_SCALAR) {
        PyObject *value = kind == R_RECORD ? record(b, out) : PyFloat_FromDouble(*(double *)out);
        Py_XDECREF(result);
        return value;
    }
    if (capacity != count) {
        PyArrayObject *trim = (PyArrayObject *)PyArray_SimpleNew(1, &count, NPY_DOUBLE);
        if (trim && count) memcpy(PyArray_DATA(trim), out, count * sizeof(double));
        Py_DECREF(result);
        if (!trim) return NULL;
        result = trim;
    }
    if (kind == R_BUFFER)
        return Py_BuildValue("{s:i,s:N}", "status", (int)status, "values", (PyObject *)result);
    return ndim ? (PyObject *)result : PyArray_Return(result);
}

static PyMethodDef call_def = {"_invoke", (PyCFunction)(void (*)(void))invoke, METH_FASTCALL | METH_KEYWORDS, NULL};

// The checked ctypes binding has already opened this exact image. Keep an
// independent reference per callable so multiple library versions can coexist.
static PyObject *bind_one(const Method *op, const char *path, PyObject *error, const char *env, PyObject *environ) {
    Binding *b = PyMem_Calloc(1, sizeof(*b));
    if (!b) return PyErr_NoMemory();
    PyObject *capsule = PyCapsule_New(b, "blood_bridge.method", release);
    if (!capsule) { PyMem_Free(b); return NULL; }
    b->op = op;
    Py_INCREF(error);
    b->error = error;
    b->handle = dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
    if (!b->handle) { PyErr_SetString(PyExc_ImportError, dlerror()); goto fail; }
    b->fn = dlsym(b->handle, op->symbol);
    b->trap = (int32_t (*)(void))dlsym(b->handle, "blood_last_trap_code");
    if (!b->fn || !b->trap) { PyErr_SetString(PyExc_ImportError, "Missing Blood symbol"); goto fail; }
    if (env) {
        b->env = PyBytes_FromString(env);
        if (!b->env) goto fail;
        if (environ) {
            b->environ = Py_NewRef(environ);
            b->initial = PyDict_GetItemWithError(environ, b->env);
            if (!b->initial && PyErr_Occurred()) goto fail;
            Py_XINCREF(b->initial);
        } else {
            b->initial = PyBytes_FromString(env_value(b->env));
            if (!b->initial) goto fail;
        }
    }
    if (op->fields) {
        b->keys = PyTuple_New(op->count);
        if (!b->keys) goto fail;
        for (int i = 0; i < op->count; ++i) {
            PyObject *key = PyUnicode_FromString(op->fields[i]);
            if (!key) goto fail;
            PyTuple_SET_ITEM(b->keys, i, key);
        }
    }
    PyObject *fn = PyCFunction_New(&call_def, capsule);
    Py_DECREF(capsule);
    return fn;
fail:
    Py_DECREF(capsule);
    return NULL;
}

static PyObject *bind_all(PyObject *module, PyObject *args) {
    (void)module;
    const char *path, *token, *env;
    int compact;
    PyObject *error, *environ = NULL;
    if (!PyArg_ParseTuple(args, "yspOz|O!", &path, &token, &compact, &error,
                          &env, &PyDict_Type, &environ)) return NULL;
    PyObject *bound = PyDict_New();
    if (!bound) return NULL;
    for (size_t i = 0; i < sizeof(methods)/sizeof(methods[0]); ++i) {
        const Method *op = &methods[i];
        if (op->compact != compact || strcmp(op->contract, token)) continue;
        PyObject *fn = bind_one(op, path, error, env, environ);
        if (!fn || PyDict_SetItemString(bound, op->key, fn) < 0) {
            Py_XDECREF(fn);
            Py_DECREF(bound);
            return NULL;
        }
        Py_DECREF(fn);
    }
    return bound;
}

// Try the generated view before calling the Python API. Only positional
// inputs and a single optional out keyword can match a view.
static PyObject *dispatch_array(PyObject *module, PyObject *const *args,
                                Py_ssize_t nargs, PyObject *names) {
    (void)module;
    if (nargs < 2) return PyErr_Format(PyExc_TypeError, "Expected view and fallback");
    if (!names || !PyTuple_GET_SIZE(names) ||
        (PyTuple_GET_SIZE(names) == 1 &&
         PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(names, 0), "out") == 0)) {
        PyObject *value = PyObject_Vectorcall(args[0], args + 2, nargs - 2, names);
        if (value != Py_NotImplemented) return value;
        Py_DECREF(value);
    }
    return PyObject_Vectorcall(args[1], args + 2, nargs - 2, names);
}

static PyMethodDef api[] = {
    {"dispatch_array", (PyCFunction)(void (*)(void))dispatch_array,
     METH_FASTCALL | METH_KEYWORDS, NULL},
    {"bind", bind_all, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef definition = {
    PyModuleDef_HEAD_INIT, "_accelerated", NULL, -1, api, NULL, NULL, NULL, NULL
};
PyMODINIT_FUNC PyInit__accelerated(void) {
    import_array();
    return PyModule_Create(&definition);
}
