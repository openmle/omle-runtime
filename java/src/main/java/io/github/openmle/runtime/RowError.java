package io.github.openmle.runtime;

/**
 * A row error (the omle spec's README, Row Errors): a row whose input the model
 * refuses -- an encoder's {@code on_unknown} / {@code on_missing} "error", or
 * {@code error_if} -- as {@link Model#predictColumnsRows} reports it. The
 * default calls throw {@link OMLEException} instead, with
 * {@link OMLEException#isRowError()} true.
 */
public final class RowError {
    private final long row;
    private final String output;
    private final String node;
    private final String reason;

    public RowError(long row, String output, String node, String reason) {
        this.row = row;
        this.output = output;
        this.node = node;
        this.reason = reason;
    }

    /** The row, in the batch. */
    public long row() { return row; }
    /** The model output in error. */
    public String output() { return output; }
    /** The node that raised it. */
    public String node() { return node; }
    public String reason() { return reason; }

    @Override
    public String toString() {
        return "row " + row + ": node '" + node + "': " + reason + " (output '" + output + "')";
    }

    /** The outputs of a call, those in error null for their rows, and its row errors. */
    public static final class Result {
        private final Output[] outputs;
        private final RowError[] errors;

        Result(Output[] outputs, RowError[] errors) {
            this.outputs = outputs;
            this.errors = errors;
        }

        public Output[] outputs() { return outputs; }
        /** In row order; empty when no row is in error. */
        public RowError[] errors() { return errors; }
    }
}
