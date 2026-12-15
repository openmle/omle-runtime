package io.github.openmle.runtime;

/**
 * What a model output means. Mirrors {@code omle_output_role_t} in
 * {@code c_api.h}; read it from {@link OutputSpec#role()} to pick the
 * prediction or probability output by meaning rather than by position or
 * width.
 */
public enum OutputRole {
    UNSPECIFIED(0),
    PREDICTION(1),
    PROBABILITY(2),
    SCORE(3),
    CONFIDENCE(4),
    STANDARD_ERROR(5),
    STANDARD_DEV(6),
    RESIDUAL(7),
    TRANSFORMED_VALUE(8),
    ENTITY_ID(9),
    AFFINITY(10),
    CONTRIBUTION(11),
    INTERMEDIATE(12);

    private final int code;

    OutputRole(int code) { this.code = code; }

    public int code() { return code; }

    /** The role for a C code; an unknown code reads as UNSPECIFIED. */
    public static OutputRole fromCode(int code) {
        for (OutputRole r : values()) if (r.code == code) return r;
        return UNSPECIFIED;
    }
}
