package io.github.openmle.runtime;

/** Thrown when the omle C library returns a non-zero status code. */
public class OMLEException extends RuntimeException {

    private final int statusCode;

    public OMLEException(int statusCode, String message) {
        super(message);
        this.statusCode = statusCode;
    }

    /** omle_status_t of a row error: a row's input the model refuses. */
    public static final int ROW_ERROR = 15;

    /** Raw omle_status_t value (0 = OK). */
    public int getStatusCode() {
        return statusCode;
    }

    /**
     * Whether this is a row error (the omle spec's row errors): the message
     * names the first row in error, the node and the reason.
     * {@link Model#predictColumnsRows} reports every one instead of throwing.
     */
    public boolean isRowError() {
        return statusCode == ROW_ERROR;
    }
}
