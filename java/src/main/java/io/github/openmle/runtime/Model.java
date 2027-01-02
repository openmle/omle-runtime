package io.github.openmle.runtime;

import com.sun.jna.Memory;
import com.sun.jna.NativeLong;
import com.sun.jna.Pointer;
import com.sun.jna.StringArray;
import com.sun.jna.ptr.IntByReference;
import com.sun.jna.ptr.PointerByReference;
import io.github.openmle.runtime.internal.Check;
import io.github.openmle.runtime.internal.Lib;
import io.github.openmle.runtime.internal.LibHolder;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * An immutable, thread-safe model handle.
 *
 * <p>Load via {@link #loadFile} or {@link #loadBytes}, then call
 * {@link #predict} directly (thread-safe, uses the model's thread pool) or
 * create a per-thread {@link Session} via {@link #createSession()}.
 *
 * <p>Must be closed when no longer needed:
 * <pre>{@code
 *   try (Model model = Model.loadFile("model.omle")) {
 *       float[] scores = model.predict(X);
 *   }
 * }</pre>
 */
public final class Model implements AutoCloseable {

    private final Lib lib = LibHolder.LIB;
    private Pointer ptr;

    private final int          numInputs;
    private final int          numOutputs;
    private final InputSpec[]  inputs;
    private final OutputSpec[] outputs;
    private final List<String> warnings;

    private Model(Pointer ptr) {
        this.ptr        = ptr;
        this.numInputs  = lib.omle_model_num_inputs(ptr);
        this.numOutputs = lib.omle_model_num_outputs(ptr);
        this.inputs     = readInputSpecs(ptr, numInputs);
        this.outputs    = readOutputSpecs(ptr, numOutputs);
        List<String> w = new ArrayList<>();
        for (int i = 0, n = lib.omle_model_num_warnings(ptr); i < n; i++)
            w.add(lib.omle_model_warning(ptr, i));
        this.warnings = Collections.unmodifiableList(w);
    }

    /**
     * The OMLE format version this runtime reads, "MAJOR.MINOR.PATCH". It comes
     * from the native library, which takes it from the header of omle.proto when
     * it is built; nothing in the Java binding states it.
     */
    public static String formatVersion() {
        return LibHolder.LIB.omle_format_version();
    }

    /**
     * Non-fatal advisories raised while loading, usually none. A model declaring
     * a format version this runtime does not read, with no verification cases to
     * show it still scores correctly, loads with a warning here rather than
     * being refused.
     */
    public List<String> warnings() { return warnings; }

    // ---------------------------------------------------------------------------
    // Factory methods
    // ---------------------------------------------------------------------------

    /**
     * Load a model from a protobuf binary file.
     *
     * @param path      file-system path to the .omle file
     * @param nThreads  worker threads for {@link #predict} (0 = auto, 1 = default)
     */
    public static Model loadFile(String path, int nThreads) {
        Lib lib = LibHolder.LIB;
        Lib.LoadOptions opts = new Lib.LoadOptions();
        opts.n_threads         = nThreads;
        opts.min_parallel_rows = 64;
        PointerByReference ref = new PointerByReference();
        Check.ok(lib.omle_model_load_file(path, opts, ref));
        return new Model(ref.getValue());
    }

    /** Load a model from a file, single-threaded. */
    public static Model loadFile(String path) {
        return loadFile(path, 1);
    }

    /**
     * Load a model from a byte array (e.g. fetched from a database).
     *
     * @param data     serialised protobuf bytes
     * @param nThreads worker threads for {@link #predict}
     */
    public static Model loadBytes(byte[] data, int nThreads) {
        if (data == null || data.length == 0)
            throw new IllegalArgumentException("data must be non-empty");
        Lib lib = LibHolder.LIB;
        Lib.LoadOptions opts = new Lib.LoadOptions();
        opts.n_threads         = nThreads;
        opts.min_parallel_rows = 64;
        PointerByReference ref = new PointerByReference();
        Check.ok(lib.omle_model_load_memory(data, new NativeLong(data.length), opts, ref));
        return new Model(ref.getValue());
    }

    /** Load a model from bytes, single-threaded. */
    public static Model loadBytes(byte[] data) {
        return loadBytes(data, 1);
    }

    // ---------------------------------------------------------------------------
    // Schema
    // ---------------------------------------------------------------------------

    public int numInputs()  { return inputs.length; }
    public int numOutputs() { return outputs.length; }

    public InputSpec  inputSpec(int idx)  { return inputs[idx]; }
    public OutputSpec outputSpec(int idx) { return outputs[idx]; }

    public InputSpec[]  inputs()  { return inputs.clone(); }
    public OutputSpec[] outputs() { return outputs.clone(); }

    // ---------------------------------------------------------------------------
    // Inference
    // ---------------------------------------------------------------------------

    /**
     * Run batch inference (thread-safe).
     *
     * <p>Sends the entire matrix as a single wide tensor; the runtime splits
     * columns into individual named input slots automatically.
     *
     * @param X     row-major matrix, shape [nSamples][nFeatures]
     * @return      flat row-major output, length = nSamples * numOutputs
     */
    public float[] predict(float[][] X) {
        int nRows = X.length;
        int nCols = X[0].length;
        return predict(Tensor.flatten(X, nRows, nCols), nRows, nCols);
    }

    /**
     * Run batch inference from a pre-flattened array (avoids an extra copy).
     *
     * @param X     flat row-major values, length = nRows * nCols
     * @param nRows number of samples
     * @param nCols number of features
     * @return      flat row-major output, length = nRows * numOutputs
     */
    public float[] predict(float[] X, int nRows, int nCols) {
        return firstOutput(predictOutputs(X, nRows, nCols));
    }

    /**
     * Run batch inference and return every output, in the model's declared
     * output order (the order of {@link #outputs()}).
     *
     * <p>Use this rather than {@link #predict(float[], int, int)} for a model
     * with several outputs — a classifier's prediction and probabilities, say —
     * and pick them by {@link OutputSpec#role()}.
     */
    public Output[] predictOutputs(float[] X, int nRows, int nCols) {
        try (Tensor input = Tensor.ofFlat(X, nRows, nCols)) {
            return runPredict(input);
        }
    }

    /**
     * Run batch inference from per-column arrays (supports STRING and float columns).
     *
     * @param colNames column names matching the model's declared input names
     * @param colTypes per-column type: {@link io.github.openmle.runtime.internal.Lib#COL_FLOAT32} or
     *                 {@link io.github.openmle.runtime.internal.Lib#COL_STRING}
     * @param cols     per-column data: {@code float[]} for float columns,
     *                 {@code String[]} for string columns (a null element is a
     *                 null, missing, string; "" is a value)
     * @param nRows    number of rows
     * @return flat row-major output, length = nRows * numOutputs
     */
    /**
     * Column type codes for {@link #predictColumns}.
     *
     * <p>These mirror the {@code OMLE_COL_*} constants in {@code c_api.h} and
     * are exposed here so callers need not reach into the internal package —
     * or, worse, hard-code the numbers. {@code COL_STRING} was 1 until FLOAT64
     * support was added, which took that value and moved STRING to 2. Nothing
     * validates a stale code: a string column sent as 1 has its {@code char*}
     * array read as {@code double*}, so every row decodes to category index 0
     * and the model predicts as though each row held the first category, with
     * no error raised.
     */
    public static final int COL_FLOAT32 = Lib.COL_FLOAT32;
    public static final int COL_FLOAT64 = Lib.COL_FLOAT64;
    public static final int COL_STRING  = Lib.COL_STRING;

    public float[] predictColumns(String[] colNames, int[] colTypes, Object[] cols, int nRows) {
        return firstOutput(predictColumnsOutputs(colNames, colTypes, cols, nRows));
    }

    /**
     * Per-column inference returning every output, in the model's declared
     * output order. See {@link #predictOutputs(float[], int, int)}.
     */
    public Output[] predictColumnsOutputs(String[] colNames, int[] colTypes, Object[] cols,
                                          int nRows) {
        Columns c = new Columns(colNames, colTypes, cols, nRows);
        IntByReference     nOut     = new IntByReference();
        PointerByReference outNames = new PointerByReference();
        PointerByReference outTens  = new PointerByReference();
        Check.ok(lib.omle_model_predict_columns(
            ptr, nRows, colNames.length, colNames, colTypes, c.data, 0, null, nOut, outNames,
            outTens));
        c.keepAlive();
        return collectOutputs(nOut.getValue(), outNames, outTens);
    }

    /**
     * {@link #predictColumnsOutputs}, but a row whose input the model refuses
     * (a row error) does not throw: every other row's results come back, an
     * output in error null for its row (NaN, or a null string), with the
     * errors in row order.
     */
    public RowError.Result predictColumnsRows(String[] colNames, int[] colTypes, Object[] cols,
                                              int nRows) {
        Columns c = new Columns(colNames, colTypes, cols, nRows);
        IntByReference     nOut     = new IntByReference();
        PointerByReference outNames = new PointerByReference();
        PointerByReference outTens  = new PointerByReference();
        IntByReference     nErr     = new IntByReference();
        PointerByReference errs     = new PointerByReference();
        Check.ok(lib.omle_model_predict_columns_rows(
            ptr, nRows, colNames.length, colNames, colTypes, c.data, 0, null, nOut, outNames,
            outTens, nErr, errs));
        c.keepAlive();
        return new RowError.Result(collectOutputs(nOut.getValue(), outNames, outTens),
                                   readRowErrors(nErr.getValue(), errs.getValue()));
    }

    /**
     * {@link #predictNamed}, but a row error does not throw: the outputs in
     * error are null for their rows, and the errors come back with them.
     */
    public RowError.Result predictNamedRows(String[] names, Tensor[] tensors) {
        if (names.length != tensors.length)
            throw new IllegalArgumentException(names.length + " names for " + tensors.length + " tensors");
        Pointer[] ptrs = new Pointer[tensors.length];
        for (int i = 0; i < tensors.length; i++) ptrs[i] = tensors[i].ptr();
        IntByReference     nOut     = new IntByReference();
        PointerByReference outNames = new PointerByReference();
        PointerByReference outTens  = new PointerByReference();
        IntByReference     nErr     = new IntByReference();
        PointerByReference errs     = new PointerByReference();
        Check.ok(lib.omle_model_predict_rows(
            ptr, names.length, names, ptrs, 0, null, nOut, outNames, outTens, nErr, errs));
        return new RowError.Result(collectOutputs(nOut.getValue(), outNames, outTens),
                                   readRowErrors(nErr.getValue(), errs.getValue()));
    }

    /** The C API's omle_row_error_t array, copied out and freed. */
    private RowError[] readRowErrors(int n, Pointer base) {
        RowError[] errors = new RowError[n];
        if (n == 0 || base == null) return new RowError[0];
        // omle_row_error_t: int64 row, then three char* (output, node, reason).
        int p = com.sun.jna.Native.POINTER_SIZE;
        long size = 8L + 3L * p;
        for (int k = 0; k < n; k++) {
            long off = k * size;
            errors[k] = new RowError(base.getLong(off),
                                     base.getPointer(off + 8).getString(0),
                                     base.getPointer(off + 8 + p).getString(0),
                                     base.getPointer(off + 8 + 2L * p).getString(0));
        }
        lib.omle_free_row_errors(base, n);
        return errors;
    }

    /** Column arrays as the native buffers the C API reads, kept alive for the call. */
    private static final class Columns {
        final Pointer[] data;
        private final Memory[] mems;
        private final StringArray[] sas;

        Columns(String[] colNames, int[] colTypes, Object[] cols, int nRows) {
            int n = colNames.length;
            data = new Pointer[n];
            mems = new Memory[n];
            sas  = new StringArray[n];
            for (int i = 0; i < n; i++) {
                if (colTypes[i] == Lib.COL_FLOAT32) {
                    float[] fa = (float[]) cols[i];
                    Memory m = new Memory((long) nRows * Float.BYTES);
                    m.write(0, fa, 0, nRows);
                    mems[i] = m;
                    data[i] = m;
                } else if (colTypes[i] == Lib.COL_FLOAT64) {
                    double[] da = (double[]) cols[i];
                    Memory m = new Memory((long) nRows * Double.BYTES);
                    m.write(0, da, 0, nRows);
                    mems[i] = m;
                    data[i] = m;
                } else if (colTypes[i] == Lib.COL_STRING) {
                    StringArray sa = new StringArray((String[]) cols[i]);
                    sas[i]  = sa;
                    data[i] = sa;
                } else {
                    // An unknown code says so instead of casting a double[] to
                    // String[] (anything else used to be taken for a string).
                    throw new IllegalArgumentException(
                        "unknown column type " + colTypes[i] + " for column '"
                        + colNames[i] + "'; expected COL_FLOAT32 ("
                        + Lib.COL_FLOAT32 + "), COL_FLOAT64 (" + Lib.COL_FLOAT64
                        + ") or COL_STRING (" + Lib.COL_STRING + ")");
                }
            }
        }

        /** Prevent GC of the native buffers before the call returns. */
        void keepAlive() {
            java.lang.ref.Reference.reachabilityFence(mems);
            java.lang.ref.Reference.reachabilityFence(sas);
        }
    }

    /**
     * Run inference on named input tensors -- one per declared input, any mix
     * of float64, float32 and string tensors -- and return every output in
     * declared order. A string-matrix tensor ({@link Tensor#ofStringRows}) is
     * how a per-row list of tokens or items goes in, which the column API
     * cannot carry.
     */
    public Output[] predictNamed(String[] names, Tensor[] tensors) {
        if (names.length != tensors.length)
            throw new IllegalArgumentException(names.length + " names for " + tensors.length + " tensors");
        Pointer[] ptrs = new Pointer[tensors.length];
        for (int i = 0; i < tensors.length; i++) ptrs[i] = tensors[i].ptr();
        return callPredict(names, ptrs);
    }

    /** Create a per-thread {@link Session} backed by this model. */
    public Session createSession() {
        PointerByReference ref = new PointerByReference();
        Check.ok(lib.omle_session_create(ptr, ref));
        return new Session(ref.getValue(), this);
    }

    // ---------------------------------------------------------------------------
    // AutoCloseable
    // ---------------------------------------------------------------------------

    @Override
    public void close() {
        if (ptr != null) {
            lib.omle_free_model(ptr);
            ptr = null;
        }
    }

    @Override
    public String toString() {
        return "Model{numInputs=" + numInputs + ", numOutputs=" + numOutputs + '}';
    }

    // ---------------------------------------------------------------------------
    // Internal helpers
    // ---------------------------------------------------------------------------

    /** Pointer exposed to Session — null-safe because we check ptr above. */
    Pointer ptr() { return ptr; }

    Output[] runPredict(Tensor input) {
        int n = inputs.length;
        if (n == 1) {
            // Single input: pass the tensor as-is under the declared name.
            return callPredict(new String[] { inputs[0].name() },
                               new Pointer[] { input.ptr() });
        }

        // Multiple inputs: split the flat tensor column-wise by declared input widths.
        int nRows  = input.nRows();
        int nTotal = input.nCols();
        float[] flat = input.toFlatArray();

        int[] widths = new int[n];
        for (int i = 0; i < n; i++) {
            long[] s = inputs[i].shape();
            widths[i] = (s.length == 1) ? 1 : (int) s[1];
        }

        String[]  names   = new String[n];
        Pointer[] ptrs    = new Pointer[n];
        Tensor[]  slices  = new Tensor[n];
        try {
            int offset = 0;
            for (int i = 0; i < n; i++) {
                names[i] = inputs[i].name();
                int w = widths[i];
                float[] slice = new float[nRows * w];
                for (int r = 0; r < nRows; r++)
                    System.arraycopy(flat, r * nTotal + offset, slice, r * w, w);
                slices[i] = Tensor.ofFlat(slice, nRows, w);
                ptrs[i]   = slices[i].ptr();
                offset   += w;
            }
            return callPredict(names, ptrs);
        } finally {
            for (Tensor t : slices) if (t != null) t.close();
        }
    }

    private Output[] callPredict(String[] names, Pointer[] tensors) {
        IntByReference     nOut      = new IntByReference();
        PointerByReference outNames  = new PointerByReference();
        PointerByReference outTens   = new PointerByReference();

        Check.ok(lib.omle_model_predict(
            ptr, names.length, names, tensors, 0, null, nOut, outNames, outTens));
        return collectOutputs(nOut.getValue(), outNames, outTens);
    }

    /**
     * Copy every returned tensor out of native memory, in declared output order.
     *
     * <p>The C API returns outputs in no particular order (they come from a hash
     * map), so this used to hand back whichever came first — for a classifier,
     * the prediction on one run of the JVM and the probabilities on another. It
     * also read every non-float64 tensor as float32, which reinterprets an
     * int64 class index rather than converting it.
     */
    private Output[] collectOutputs(int count, PointerByReference outNames,
                                    PointerByReference outTens) {
        try {
            String[]  names = outNames.getValue().getStringArray(0, count);
            Pointer[] tens  = outTens.getValue().getPointerArray(0, count);
            java.util.Map<String, Output> byName = new java.util.LinkedHashMap<>();
            for (int i = 0; i < count; i++) byName.put(names[i], readOutput(names[i], tens[i]));
            java.util.List<Output> ordered = new java.util.ArrayList<>(count);
            for (OutputSpec spec : outputs) {
                Output o = byName.remove(spec.name());
                if (o != null) ordered.add(o);
            }
            ordered.addAll(byName.values());   // anything undeclared, last
            return ordered.toArray(new Output[0]);
        } finally {
            lib.omle_free_strings(outNames.getValue(), count);
            lib.omle_free_tensors(outTens.getValue(),  count);
        }
    }

    /** One output tensor as an {@link Output}, in its own dtype (also used by Session). */
    static Output readOutput(String name, Pointer t) {
        Lib lib = LibHolder.LIB;
        int rows  = lib.omle_tensor_n_rows(t);
        int cols  = lib.omle_tensor_n_cols(t);
        int numel = rows * cols;
        DataType dt = DataType.fromCode(lib.omle_tensor_dtype(t));
        if (dt == DataType.STRING) {
            // A string tensor's storage is not a flat buffer: read each cell.
            String[] s = new String[numel];
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < cols; c++) {
                    Pointer p = lib.omle_tensor_string_at(t, r, c);
                    // NULL here is a null (missing) string: null, not "".
                    s[r * cols + c] = p == null ? null : p.getString(0, "UTF-8");
                }
            return new Output(name, rows, cols, dt, null, s);
        }
        double[] d;
        Pointer data = lib.omle_tensor_data(t);
        switch (dt) {
            case FLOAT64:
                d = data.getDoubleArray(0, numel);
                break;
            case INT64: {
                long[] l = data.getLongArray(0, numel);
                d = new double[numel];
                for (int i = 0; i < numel; i++) d[i] = l[i];
                break;
            }
            case INT32: {
                int[] v = data.getIntArray(0, numel);
                d = new double[numel];
                for (int i = 0; i < numel; i++) d[i] = v[i];
                break;
            }
            case FLOAT32: {
                float[] f = data.getFloatArray(0, numel);
                d = new double[numel];
                for (int i = 0; i < numel; i++) d[i] = f[i];
                break;
            }
            default: {
                // Any other dtype through the generic accessor.
                d = new double[numel];
                for (int r = 0; r < rows; r++)
                    for (int c = 0; c < cols; c++) d[r * cols + c] = lib.omle_tensor_get(t, r, c);
            }
        }
        return new Output(name, rows, cols, dt, d, null);
    }

    /** The first declared output's values: what predict() has always returned. */
    private static float[] firstOutput(Output[] outs) {
        return outs.length == 0 ? new float[0] : outs[0].data();
    }

    private InputSpec[] readInputSpecs(Pointer model, int n) {
        // The C library may over-report n for matrix inputs (it counts columns).
        // Stop at the first error, mirroring Python's behaviour.
        java.util.List<InputSpec> list = new java.util.ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            Lib.TensorSpec s = new Lib.TensorSpec();
            if (lib.omle_model_input_spec(model, i, s) != 0) break;
            String[] names = new String[lib.omle_model_input_num_feature_names(model, i)];
            for (int j = 0; j < names.length; j++) {
                String f = lib.omle_model_input_feature_name(model, i, j);
                names[j] = f == null ? "" : f;
            }
            list.add(new InputSpec(s.name.getString(0), DataType.fromCode(s.dtype), readShape(s),
                                   names));
        }
        return list.toArray(new InputSpec[0]);
    }

    private OutputSpec[] readOutputSpecs(Pointer model, int n) {
        java.util.List<OutputSpec> list = new java.util.ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            Lib.TensorSpec s = new Lib.TensorSpec();
            if (lib.omle_model_output_spec(model, i, s) != 0) break;
            list.add(new OutputSpec(s.name.getString(0), DataType.fromCode(s.dtype), readShape(s),
                                    OutputRole.fromCode(s.role)));
        }
        return list.toArray(new OutputSpec[0]);
    }

    private static long[] readShape(Lib.TensorSpec s) {
        long[] shape = new long[s.shape_rank];
        for (int i = 0; i < s.shape_rank; i++)
            shape[i] = s.shape.getLong((long) i * Long.BYTES);
        return shape;
    }
}
