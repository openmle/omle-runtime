package io.github.openmle.runtime;

import java.util.Arrays;

/** Describes one model input slot. */
public final class InputSpec {

    private final String   name;
    private final DataType dtype;
    private final long[]   shape;
    private final String[] featureNames;

    InputSpec(String name, DataType dtype, long[] shape) {
        this(name, dtype, shape, new String[0]);
    }

    InputSpec(String name, DataType dtype, long[] shape, String[] featureNames) {
        this.name  = name;
        this.dtype = dtype;
        this.shape = shape.clone();
        this.featureNames = featureNames.clone();
    }

    public String   name()  { return name; }
    public DataType dtype() { return dtype; }
    public long[]   shape() { return shape.clone(); }

    /**
     * A matrix input's column names, from its features (format 0.7): one
     * per column, "" for a column they do not name. Empty for an [N] input
     * and for one whose features name none of its columns.
     */
    public String[] featureNames() { return featureNames.clone(); }

    @Override
    public String toString() {
        return "InputSpec{name='" + name + "', dtype=" + dtype + ", shape=" + Arrays.toString(shape) + '}';
    }
}
