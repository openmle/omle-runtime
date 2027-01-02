package io.github.openmle.runtime;

import static org.junit.jupiter.api.Assertions.*;

import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import org.junit.jupiter.api.Test;

/**
 * Models loaded and scored from many threads at once, as Spark's partitions
 * do. Every load used to re-register the built-in operators, rewriting the
 * runtime's global table while other threads wrote and read it, and a
 * concurrent load crashed the JVM in native code.
 */
class ConcurrentLoadTest extends TestBase {

    @Test
    void loadsAndScoresFromManyThreads() throws Exception {
        byte[] bytes;
        try (InputStream in = ConcurrentLoadTest.class.getResourceAsStream("/test_model_2f.omle")) {
            assertNotNull(in, "test_model_2f.omle not found in test resources");
            bytes = in.readAllBytes();
        }
        ExecutorService pool = Executors.newFixedThreadPool(8);
        try {
            List<Future<Float>> results = new ArrayList<>();
            for (int t = 0; t < 64; t++) {
                results.add(pool.submit(() -> {
                    try (Model m = Model.loadBytes(bytes, 1)) {
                        return m.predict(new float[] { 0.0f, 0.0f }, 1, 2)[0];
                    }
                }));
            }
            float first = results.get(0).get();
            for (Future<Float> f : results) assertEquals(first, f.get());
        } finally {
            pool.shutdownNow();
        }
    }
}
