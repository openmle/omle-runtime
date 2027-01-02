package io.github.openmle.runtime;

import static org.junit.jupiter.api.Assertions.*;

import java.io.InputStream;
import java.time.Instant;
import java.time.LocalDate;
import org.junit.jupiter.api.Test;

/**
 * DATE and TIMESTAMP inputs from Java's own values: Tensor.ofDates and
 * Tensor.ofTimestamps give the days and milliseconds the format stores, and the
 * date functions read them. test_model_dates.omle is python/tests/test_dates.py's
 * model (inputs d DATE, t TIMESTAMP, s STRING), written by its _model().
 */
class DatesTest extends TestBase {

    private static byte[] model() throws Exception {
        try (InputStream in = DatesTest.class.getResourceAsStream("/test_model_dates.omle")) {
            assertNotNull(in, "test_model_dates.omle not found in test resources");
            return in.readAllBytes();
        }
    }

    private static Output byName(Output[] outs, String name) {
        for (Output o : outs) if (o.name().equals(name)) return o;
        fail("no output " + name);
        return null;
    }

    @Test
    void datesAndInstantsGoIn() throws Exception {
        try (Model m = Model.loadBytes(model(), 1);
             Tensor d = Tensor.ofDates(new LocalDate[] {
                     LocalDate.of(2024, 1, 31), LocalDate.of(1969, 12, 31), null });
             Tensor t = Tensor.ofTimestamps(new Instant[] {
                     Instant.parse("2024-02-29T23:30:15.250Z"),
                     Instant.parse("1969-12-31T23:59:59.999900Z"), null });
             Tensor s = Tensor.ofStrings(new String[] { "29/02/2024", "31/02/2024", null }, 3, 1)) {
            Output[] outs = m.predictNamed(new String[] { "d", "t", "s" }, new Tensor[] { d, t, s });
            Output year = byName(outs, "year");
            assertEquals(2024.0, year.getDouble(0, 0));
            assertEquals(1969.0, year.getDouble(1, 0));
            assertTrue(Double.isNaN(year.getDouble(2, 0)), "a null date is missing");
            Output hour = byName(outs, "hour_ist");
            assertEquals(5.0, hour.getDouble(0, 0));
            Output day = byName(outs, "day_of_t");
            assertEquals(19782.0, day.getDouble(0, 0));
            assertEquals(-1.0, day.getDouble(1, 0), "a finer instant is rounded down");
            assertEquals(19782.0, byName(outs, "parsed").getDouble(0, 0));
            assertEquals(2.0, byName(outs, "month_after").getDouble(0, 0));
        }
    }
}
