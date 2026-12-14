package io.github.openmle.runtime;

import static org.junit.jupiter.api.Assertions.*;

import java.io.InputStream;
import org.junit.jupiter.api.Test;

/**
 * Multi-output models: roles on OutputSpec, predictOutputs in declared order,
 * and dtype-correct values.
 *
 * <p>test_model_clf_2f.omle is a binary logistic regression converted by
 * omle-convert: y_pred (INT64, PREDICTION) then y_prob (FLOAT64 [n, 2],
 * PROBABILITY). The C API returns outputs in hash-map order, and predict()
 * used to read whichever came first — and read an int64 y_pred as float32
 * bits.
 */
class OutputsTest extends TestBase {

    private static byte[] classifierBytes() {
        try (InputStream in = OutputsTest.class.getResourceAsStream("/test_model_clf_2f.omle")) {
            if (in == null) throw new IllegalStateException("test_model_clf_2f.omle not found");
            return in.readAllBytes();
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    // Expected values from scikit-learn on the same model.
    private static final float[] X = {0.1f, 0.2f, 0.9f, 0.8f};
    private static final float[] PRED = {0f, 1f};
    private static final float[][] PROB = {{0.596777f, 0.403223f}, {0.430992f, 0.569008f}};

    @Test
    void outputSpecsCarryRoles() {
        try (Model m = Model.loadBytes(classifierBytes())) {
            assertEquals(2, m.numOutputs());
            assertEquals("y_pred", m.outputSpec(0).name());
            assertEquals(OutputRole.PREDICTION, m.outputSpec(0).role());
            assertEquals("y_prob", m.outputSpec(1).name());
            assertEquals(OutputRole.PROBABILITY, m.outputSpec(1).role());
        }
    }

    @Test
    void predictOutputsReturnsEveryOutputInDeclaredOrder() {
        try (Model m = Model.loadBytes(classifierBytes())) {
            Output[] outs = m.predictOutputs(X, 2, 2);
            assertEquals(2, outs.length);
            assertEquals("y_pred", outs[0].name());
            assertEquals("y_prob", outs[1].name());
            assertEquals(1, outs[0].cols());
            assertEquals(2, outs[1].cols());
            for (int r = 0; r < 2; r++) {
                // int64 converted, not reinterpreted.
                assertEquals(PRED[r], outs[0].get(r, 0));
                for (int c = 0; c < 2; c++) assertClose(PROB[r][c], outs[1].get(r, c), 1e-4f);
            }
        }
    }

    @Test
    void predictReturnsTheFirstDeclaredOutput() {
        try (Model m = Model.loadBytes(classifierBytes())) {
            float[] out = m.predict(X, 2, 2);
            assertArrayEquals(PRED, out);
        }
    }

    @Test
    void singleOutputModelUnchanged() {
        try (Model m = Model.loadBytes(modelBytes2f())) {
            Output[] outs = m.predictOutputs(new float[] {0.1f, 0f}, 1, 2);
            assertEquals(1, outs.length);
            assertClose(2.0f, outs[0].get(0, 0), 1e-5f);
        }
    }
}
