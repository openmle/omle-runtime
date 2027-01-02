package io.github.openmle.runtime;

import static org.junit.jupiter.api.Assertions.*;

import io.github.openmle.runtime.internal.Lib;
import java.io.InputStream;
import org.junit.jupiter.api.Test;

/**
 * Row errors through the Java binding: the default call throws, and
 * predictColumnsRows reports each, its outputs null for the row.
 * test_model_row_errors.omle is python/tests/test_row_errors.py's model, with
 * on_unknown and on_missing "error" (inputs s STRING, x FLOAT64).
 */
class RowErrorsTest extends TestBase {

    private static byte[] model() throws Exception {
        try (InputStream in = RowErrorsTest.class.getResourceAsStream("/test_model_row_errors.omle")) {
            assertNotNull(in, "test_model_row_errors.omle not found in test resources");
            return in.readAllBytes();
        }
    }

    private static final String[] NAMES = { "s", "x" };
    private static final int[] TYPES = { Lib.COL_STRING, Lib.COL_FLOAT64 };
    private static final Object[] COLS = {
        new String[] { "a", "zzz", null, "b" }, new double[] { 1.0, -2.0, 150.0, Double.NaN } };

    private static Output byName(Output[] outs, String name) {
        for (Output o : outs) if (o.name().equals(name)) return o;
        fail("no output " + name);
        return null;
    }

    @Test
    void theDefaultCallThrowsTheFirstRow() throws Exception {
        try (Model m = Model.loadBytes(model(), 1)) {
            OMLEException e = assertThrows(OMLEException.class,
                () -> m.predictColumnsOutputs(NAMES, TYPES, COLS, 4));
            assertTrue(e.isRowError());
            assertTrue(e.getMessage().startsWith("omle: row 1: "), e.getMessage());
        }
    }

    @Test
    void predictColumnsRowsReportsEachRow() throws Exception {
        try (Model m = Model.loadBytes(model(), 1)) {
            RowError.Result r = m.predictColumnsRows(NAMES, TYPES, COLS, 4);
            Output code = byName(r.outputs(), "code");
            assertEquals(0.0, code.getDouble(0, 0));
            assertTrue(Double.isNaN(code.getDouble(1, 0)), "an unseen category is null");
            assertEquals(1.0, code.getDouble(3, 0));
            boolean unseen = false, checked = false;
            for (RowError e : r.errors()) {
                if (e.row() == 1 && e.output().equals("code")) {
                    unseen = e.node().equals("enc") && e.reason().contains("'zzz'");
                }
                if (e.row() == 1 && e.output().equals("checked")) checked = e.reason().equals("x is negative");
            }
            assertTrue(unseen && checked, java.util.Arrays.toString(r.errors()));
            assertNull(byName(r.outputs(), "sname").getString(3, 0), "a string output in error is null");
        }
    }

    @Test
    void predictNamedRowsReportsEachRow() throws Exception {
        try (Model m = Model.loadBytes(model(), 1);
             Tensor s = Tensor.ofStrings(new String[] { "a", "zzz" }, 2, 1);
             Tensor x = Tensor.ofFlat(new double[] { 1.0, 2.0 }, 2, 1)) {
            assertThrows(OMLEException.class, () -> m.predictNamed(NAMES, new Tensor[] { s, x }));
            RowError.Result r = m.predictNamedRows(NAMES, new Tensor[] { s, x });
            assertTrue(Double.isNaN(byName(r.outputs(), "code").getDouble(1, 0)));
            assertEquals(1, r.errors()[0].row());
        }
    }
}
