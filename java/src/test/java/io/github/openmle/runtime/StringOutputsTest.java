package io.github.openmle.runtime;

import static org.junit.jupiter.api.Assertions.*;

import java.io.InputStream;
import org.junit.jupiter.api.Test;

/**
 * Outputs in their own dtype. A STRING output (IndexToString's label, the
 * items an association-rules model recommends) used to be read as float32
 * bits, and a FLOAT64 output was rounded to float32.
 *
 * <p>Fixtures from omle-spark's scripts/gen_string_fixtures.py.
 */
class StringOutputsTest extends TestBase {

    private static byte[] fixture(String name) {
        try (InputStream in = StringOutputsTest.class.getResourceAsStream("/" + name)) {
            if (in == null) throw new IllegalStateException(name + " not found");
            return in.readAllBytes();
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    @Test
    void labelOutputIsReadAsStrings() {
        // MapValues {0: cat, 1: dog, 2: bird}; an index with no label maps to
        // null, a missing string (it was "").
        try (Model m = Model.loadBytes(fixture("test_model_label.omle"))) {
            Output[] outs = m.predictColumnsOutputs(
                new String[] {"idx"}, new int[] {Model.COL_FLOAT64},
                new Object[] {new double[] {2.0, 0.0, 7.0}}, 3);
            assertEquals(1, outs.length);
            Output label = outs[0];
            assertEquals(DataType.STRING, label.dtype());
            assertTrue(label.isString());
            assertArrayEquals(new String[] {"bird", "cat", null}, label.stringData());
            assertEquals("cat", label.getString(1, 0));
            assertThrows(IllegalStateException.class, label::data);
        }
    }

    @Test
    void paddedStringMatrixGivesEachRowsItems() {
        // Rules {milk} -> bread, {milk} -> butter, {bread} -> jam; one item per row.
        try (Model m = Model.loadBytes(fixture("test_model_rules.omle"))) {
            Output rec = m.predictColumnsOutputs(
                new String[] {"item"}, new int[] {Model.COL_STRING},
                new Object[] {new String[] {"milk", "bread", "tea"}}, 3)[0];
            assertEquals(3, rec.cols());
            assertArrayEquals(new String[] {"bread", "butter"}, rec.rowStrings(0));
            assertArrayEquals(new String[] {"jam"}, rec.rowStrings(1));
            assertArrayEquals(new String[] {}, rec.rowStrings(2));
            assertEquals("", rec.getString(1, 1));
        }
    }

    @Test
    void float64OutputKeepsItsWidth() {
        // y = x - 1e-9: 0.999999999, which float32 rounds back to 1.0.
        try (Model m = Model.loadBytes(fixture("test_model_f64.omle"))) {
            Output y = m.predictOutputs(new float[] {1.0f}, 1, 1)[0];
            assertEquals(DataType.FLOAT64, y.dtype());
            assertEquals(1.0 - 1e-9, y.getDouble(0, 0), 0.0);
            assertEquals(1.0f, y.get(0, 0), 0.0f);
            assertThrows(IllegalStateException.class, () -> y.getString(0, 0));
        }
    }

    @Test
    void stringMatrixInputGoesInAsNamedTensor() {
        // One basket per row, padded: ["milk", "bread"] gets butter (bread and
        // jam it has, or no rule gives); ragged rows pad themselves.
        try (Model m = Model.loadBytes(fixture("test_model_rules.omle"));
             Tensor items = Tensor.ofStringRows(new String[][] {
                 {"milk"}, {"milk", "bread"}, {"bread"}, null, {"t\u00e9"}})) {
            assertEquals(2, items.nCols());
            Output rec = m.predictNamed(new String[] {"item"}, new Tensor[] {items})[0];
            assertArrayEquals(new String[] {"bread", "butter"}, rec.rowStrings(0));
            assertArrayEquals(new String[] {"butter", "jam"}, rec.rowStrings(1));
            assertArrayEquals(new String[] {"jam"}, rec.rowStrings(2));
            assertArrayEquals(new String[] {}, rec.rowStrings(3));
            assertArrayEquals(new String[] {}, rec.rowStrings(4));
        }
    }

    @Test
    void float64TensorInputIsNotRounded() {
        // 1 + 1e-12 survives as a float64 tensor; float32 would make it 1.
        try (Model m = Model.loadBytes(fixture("test_model_f64.omle"));
             Tensor x = Tensor.ofFlat(new double[] {1.0 + 1e-12}, 1, 1)) {
            Output y = m.predictNamed(new String[] {"x"}, new Tensor[] {x})[0];
            assertEquals((1.0 + 1e-12) - 1e-9, y.getDouble(0, 0), 1e-16);
        }
    }
}
