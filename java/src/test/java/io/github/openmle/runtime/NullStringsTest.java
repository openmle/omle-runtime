package io.github.openmle.runtime;

import static org.junit.jupiter.api.Assertions.*;

import java.io.InputStream;
import org.junit.jupiter.api.Test;

/**
 * A null String is a null (missing) string, distinct from "": it goes in as one,
 * matches a null category (how converters record a category learned from
 * missing values), and comes back out as null.
 */
class NullStringsTest extends TestBase {

    private static byte[] model() throws Exception {
        try (InputStream in = NullStringsTest.class.getResourceAsStream("/test_model_null_strings.omle")) {
            assertNotNull(in, "test_model_null_strings.omle not found in test resources");
            return in.readAllBytes();
        }
    }

    private static Output byName(Output[] outs, String name) {
        for (Output o : outs) if (o.name().equals(name)) return o;
        fail("no output " + name);
        return null;
    }

    @Test
    void nullGoesInAndComesBackOut() throws Exception {
        try (Model m = Model.loadBytes(model(), 1);
             Tensor s = Tensor.ofStrings(new String[] { "a", "", null }, 3, 1)) {
            Output[] outs = m.predictNamed(new String[] { "s" }, new Tensor[] { s });
            Output text = byName(outs, "s_out");
            assertEquals("a", text.getString(0, 0));
            assertEquals("", text.getString(1, 0), "\"\" is a value");
            assertNull(text.getString(2, 0), "a null string comes back as null");
            Output code = byName(outs, "code");
            assertEquals(0.0, code.getDouble(0, 0));
            assertEquals(9.0, code.getDouble(1, 0), "\"\" is not a category");
            assertEquals(1.0, code.getDouble(2, 0), "null matches the null category");
        }
    }

    @Test
    void aNullInAStringColumnIsNull() throws Exception {
        try (Model m = Model.loadBytes(model(), 1)) {
            Output[] outs = m.predictColumnsOutputs(new String[] { "s" }, new int[] { Model.COL_STRING },
                    new Object[] { new String[] { "", null } }, 2);
            Output code = byName(outs, "code");
            assertEquals(9.0, code.getDouble(0, 0));
            assertEquals(1.0, code.getDouble(1, 0));
        }
    }
}
