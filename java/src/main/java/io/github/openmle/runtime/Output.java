package io.github.openmle.runtime;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * One named output of a prediction: {@code rows x cols} values, row-major, in
 * the output's own dtype.
 *
 * <p>Numeric outputs: {@link #getDouble} / {@link #doubleData} give the values
 * at full width (a FLOAT64 output is not rounded; int64 class indices are
 * exact up to 2^53). {@link #get} / {@link #data} give them as float32, as
 * this class always has. String outputs (a label from IndexToString, the items
 * an association-rules model recommends): {@link #getString} /
 * {@link #stringData}; their float accessors throw. These used to read a
 * string tensor's storage as float32 bits.
 */
public final class Output {

    private final String   name;
    private final int      rows;
    private final int      cols;
    private final DataType dtype;
    private final double[] values;    // numeric outputs
    private final String[] strings;   // STRING outputs

    Output(String name, int rows, int cols, DataType dtype, double[] values, String[] strings) {
        this.name    = name;
        this.rows    = rows;
        this.cols    = cols;
        this.dtype   = dtype;
        this.values  = values;
        this.strings = strings;
    }

    public String   name()  { return name; }
    public int      rows()  { return rows; }
    public int      cols()  { return cols; }
    /** The output's dtype as the runtime produced it. */
    public DataType dtype() { return dtype; }
    /** Whether the values are strings (read them with {@link #getString}). */
    public boolean  isString() { return strings != null; }

    /** Row-major values as float32, length {@code rows * cols}. Numeric outputs only. */
    public float[] data() {
        double[] d = numeric();
        float[] f = new float[d.length];
        for (int i = 0; i < d.length; i++) f[i] = (float) d[i];
        return f;
    }

    /** The value at {@code (row, col)} as float32. Numeric outputs only. */
    public float get(int row, int col) { return (float) numeric()[row * cols + col]; }

    /** Row-major values at full width, length {@code rows * cols}. Numeric outputs only. */
    public double[] doubleData() { return numeric().clone(); }

    /** The value at {@code (row, col)} at full width. Numeric outputs only. */
    public double getDouble(int row, int col) { return numeric()[row * cols + col]; }

    /** Row-major strings, length {@code rows * cols}. STRING outputs only. */
    public String[] stringData() { return text().clone(); }

    /** The string at {@code (row, col)}, or null for a null (missing) one. STRING outputs only. */
    public String getString(int row, int col) { return text()[row * cols + col]; }

    /**
     * The row's non-empty strings, in order: the items of a padded string
     * matrix (an association-rules model pads its recommendations with "").
     */
    public String[] rowStrings(int row) {
        String[] t = text();
        List<String> out = new ArrayList<>(cols);
        for (int c = 0; c < cols; c++) {
            String s = t[row * cols + c];
            if (s != null && !s.isEmpty()) out.add(s);
        }
        return out.toArray(new String[0]);
    }

    private double[] numeric() {
        if (values == null)
            throw new IllegalStateException(
                "output '" + name + "' holds strings; read it with getString / stringData");
        return values;
    }

    private String[] text() {
        if (strings == null)
            throw new IllegalStateException(
                "output '" + name + "' is " + dtype + ", not STRING; read it with getDouble / get");
        return strings;
    }

    @Override
    public String toString() {
        return "Output{name='" + name + "', rows=" + rows + ", cols=" + cols + ", dtype=" + dtype
            + (strings != null && strings.length <= 6 ? ", values=" + Arrays.toString(strings) : "")
            + '}';
    }
}
