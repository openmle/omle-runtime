package io.github.openmle.runtime;

import java.util.Arrays;

/** Describes one model output slot. */
public final class OutputSpec {

    private final String     name;
    private final DataType   dtype;
    private final long[]     shape;
    private final OutputRole role;

    OutputSpec(String name, DataType dtype, long[] shape) {
        this(name, dtype, shape, OutputRole.UNSPECIFIED);
    }

    OutputSpec(String name, DataType dtype, long[] shape, OutputRole role) {
        this.name  = name;
        this.dtype = dtype;
        this.shape = shape.clone();
        this.role  = role;
    }

    public String     name()  { return name; }
    public DataType   dtype() { return dtype; }
    public long[]     shape() { return shape.clone(); }
    /** What the output means: prediction, probability, score, … */
    public OutputRole role()  { return role; }

    @Override
    public String toString() {
        return "OutputSpec{name='" + name + "', dtype=" + dtype + ", shape="
            + Arrays.toString(shape) + ", role=" + role + '}';
    }
}
