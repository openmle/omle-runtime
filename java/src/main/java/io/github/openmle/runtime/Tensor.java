package io.github.openmle.runtime;

import com.sun.jna.Pointer;
import io.github.openmle.runtime.internal.LibHolder;
import io.github.openmle.runtime.OMLEException;

/**
 * A tensor backed by a native C handle: float32 ({@link #ofFlat(float[], int, int)}),
 * float64 ({@link #ofFlat(double[], int, int)}) or strings ({@link #ofStrings}).
 *
 * <p>Tensors obtained directly via {@link #of(float[][])} own their handle and
 * must be closed (or used in a try-with-resources block).  Tensors returned by
 * {@link Session#run} are <em>borrowed</em> — they are valid only until the
 * next {@link Session#run} call on the same session and must <strong>not</strong>
 * be closed by the caller.
 */
public final class Tensor implements AutoCloseable {

    // Non-null only for owned handles.
    private Pointer ptr;
    private final boolean owned;

    private final int nRows;
    private final int nCols;

    /** Create a Tensor from a native handle, optionally taking ownership. */
    Tensor(Pointer ptr, boolean owned) {
        this.ptr   = ptr;
        this.owned = owned;
        this.nRows = LibHolder.LIB.omle_tensor_n_rows(ptr);
        this.nCols = LibHolder.LIB.omle_tensor_n_cols(ptr);
    }

    /**
     * Create an owned Tensor from a 2-D float array.
     *
     * @param data row-major matrix, shape [nRows][nCols]
     */
    public static Tensor of(float[][] data) {
        if (data == null || data.length == 0)
            throw new IllegalArgumentException("data must be non-empty");
        int nRows = data.length;
        int nCols = data[0].length;
        float[] flat = flatten(data, nRows, nCols);
        return ofFlat(flat, nRows, nCols);
    }

    /**
     * Create an owned Tensor from a flat row-major float array.
     *
     * @param data  row-major values, length must equal nRows * nCols
     * @param nRows number of rows
     * @param nCols number of columns
     */
    public static Tensor ofFlat(float[] data, int nRows, int nCols) {
        Pointer p = LibHolder.LIB.omle_tensor_create_f32(nRows, nCols, data);
        if (p == null) {
            String msg = LibHolder.LIB.omle_last_error();
            throw new OMLEException(1, msg != null ? msg : "omle_tensor_create_f32 failed");
        }
        return new Tensor(p, true);
    }

    /**
     * Create an owned [n, 1] Tensor for a DATE input: each date as the days
     * from 1970-01-01, which the format stores; a null is missing.
     */
    public static Tensor ofDates(java.time.LocalDate[] dates) {
        double[] days = new double[dates.length];
        for (int i = 0; i < dates.length; i++)
            days[i] = dates[i] == null ? Double.NaN : (double) dates[i].toEpochDay();
        return ofFlat(days, dates.length, 1);
    }

    /**
     * Create an owned [n, 1] Tensor for a TIMESTAMP input: each instant as
     * the milliseconds from 1970-01-01T00:00:00Z, which the format stores, a
     * finer one rounded down; a null is missing.
     */
    public static Tensor ofTimestamps(java.time.Instant[] instants) {
        double[] ms = new double[instants.length];
        for (int i = 0; i < instants.length; i++)
            ms[i] = instants[i] == null ? Double.NaN : (double) instants[i].toEpochMilli();
        return ofFlat(ms, instants.length, 1);
    }

    /**
     * Create an owned float64 Tensor from a flat row-major array. A float64
     * model computes in float64 either way; this keeps the caller's values
     * from being rounded to float32 on the way in.
     */
    public static Tensor ofFlat(double[] data, int nRows, int nCols) {
        if (data.length != nRows * nCols)
            throw new IllegalArgumentException("data length " + data.length + " != " + nRows + " x " + nCols);
        Pointer p = LibHolder.LIB.omle_tensor_create_f64(nRows, nCols, data);
        if (p == null) {
            String msg = LibHolder.LIB.omle_last_error();
            throw new OMLEException(1, msg != null ? msg : "omle_tensor_create_f64 failed");
        }
        return new Tensor(p, true);
    }

    /**
     * Create an owned STRING Tensor from a flat row-major array. A null cell
     * is a null (missing) string, distinct from "". A string-matrix input --
     * one row's tokens or basket items, padded with "" -- is how a per-row
     * list of strings goes in.
     */
    public static Tensor ofStrings(String[] data, int nRows, int nCols) {
        if (data.length != nRows * nCols)
            throw new IllegalArgumentException("data length " + data.length + " != " + nRows + " x " + nCols);
        // A null element goes over as a NULL pointer: a null string.
        com.sun.jna.StringArray arr = new com.sun.jna.StringArray(data.clone(), "UTF-8");
        Pointer p = LibHolder.LIB.omle_tensor_create_strings(nRows, nCols, arr);
        java.lang.ref.Reference.reachabilityFence(arr);
        if (p == null) {
            String msg = LibHolder.LIB.omle_last_error();
            throw new OMLEException(1, msg != null ? msg : "omle_tensor_create_strings failed");
        }
        return new Tensor(p, true);
    }

    /**
     * Create an owned STRING Tensor from per-row lists of any length, padded
     * with "" to the longest (at least one column). A null row is empty.
     */
    public static Tensor ofStringRows(String[][] rows) {
        int width = 1;
        for (String[] r : rows) if (r != null) width = Math.max(width, r.length);
        String[] flat = new String[rows.length * width];
        java.util.Arrays.fill(flat, "");
        for (int i = 0; i < rows.length; i++)
            if (rows[i] != null)
                for (int j = 0; j < rows[i].length; j++)
                    flat[i * width + j] = rows[i][j] == null ? "" : rows[i][j];
        return ofStrings(flat, rows.length, width);
    }

    public int nRows() { return nRows; }
    public int nCols() { return nCols; }
    public int numel() { return nRows * nCols; }

    /**
     * Copy the tensor data into a new 2-D float array.
     */
    public float[][] toArray() {
        float[] flat = toFlatArray();
        float[][] result = new float[nRows][nCols];
        for (int r = 0; r < nRows; r++)
            System.arraycopy(flat, r * nCols, result[r], 0, nCols);
        return result;
    }

    /**
     * Copy the tensor data into a flat row-major float array.
     */
    public float[] toFlatArray() {
        ensureOpen();
        Pointer dataPtr = LibHolder.LIB.omle_tensor_data(ptr);
        if (dataPtr == null)
            throw new IllegalStateException("tensor has no dense data (sparse tensors not supported here)");
        if (DataType.fromCode(LibHolder.LIB.omle_tensor_dtype(ptr)) == DataType.FLOAT32)
            return dataPtr.getFloatArray(0, nRows * nCols);
        // Any other numeric dtype through the generic accessor, not as float32 bits.
        float[] out = new float[nRows * nCols];
        for (int r = 0; r < nRows; r++)
            for (int c = 0; c < nCols; c++) out[r * nCols + c] = (float) get(r, c);
        return out;
    }

    /** Get a single element by row/column (works for all tensor kinds). */
    public double get(int row, int col) {
        ensureOpen();
        return LibHolder.LIB.omle_tensor_get(ptr, row, col);
    }

    /** The raw native handle — for internal use only. */
    Pointer ptr() {
        ensureOpen();
        return ptr;
    }

    @Override
    public void close() {
        if (owned && ptr != null) {
            LibHolder.LIB.omle_free_tensor(ptr);
            ptr = null;
        }
    }

    @Override
    public String toString() {
        return "Tensor{rows=" + nRows + ", cols=" + nCols + '}';
    }

    // ------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------

    static float[] flatten(float[][] data, int nRows, int nCols) {
        float[] flat = new float[nRows * nCols];
        for (int r = 0; r < nRows; r++) {
            if (data[r].length != nCols)
                throw new IllegalArgumentException(
                    "row " + r + " has " + data[r].length + " columns, expected " + nCols);
            System.arraycopy(data[r], 0, flat, r * nCols, nCols);
        }
        return flat;
    }

    private void ensureOpen() {
        if (ptr == null) throw new IllegalStateException("Tensor has been closed");
    }
}
