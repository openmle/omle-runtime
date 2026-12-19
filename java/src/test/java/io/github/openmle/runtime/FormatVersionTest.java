package io.github.openmle.runtime;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

/**
 * The format version comes from the native library, and through it from the
 * header of omle.proto. Every version here is computed from it, so a format
 * bump needs no edit in this file.
 */
class FormatVersionTest extends TestBase {

    private static final Pattern SEMVER = Pattern.compile("(\\d+)\\.(\\d+)\\.(\\d+)");

    @Test
    void formatVersionIsSemver() {
        assertTrue(SEMVER.matcher(Model.formatVersion()).matches(), Model.formatVersion());
    }

    @Test
    void formatVersionIsTheOneOmleProtoStates() throws Exception {
        // Present when omle is checked out next to omle-runtime, as the build expects.
        Path proto = Path.of("..", "..", "omle", "protobuf", "omle.proto");
        Assumptions.assumeTrue(Files.exists(proto), "omle.proto not checked out alongside");
        Matcher m = Pattern.compile("(?m)^// Format version: (\\S+)$")
                .matcher(Files.readString(proto));
        assertTrue(m.find(), "omle.proto has no '// Format version:' line");
        assertEquals(m.group(1), Model.formatVersion());
    }

    /** The 2-feature stump, its declared format version replaced in place. */
    private static byte[] stumpDeclaring(String version) {
        byte[] data = modelBytes2f();
        // format_version is the first string field of the first message, so its
        // value is the first MAJOR.MINOR.PATCH in the file.
        String latin = new String(data, StandardCharsets.ISO_8859_1);
        Matcher m = SEMVER.matcher(latin);
        assertTrue(m.find(), "fixture declares no format version");
        Assumptions.assumeTrue(m.group().length() == version.length(),
                "in-place patch needs a version of the same length");
        byte[] v = version.getBytes(StandardCharsets.ISO_8859_1);
        System.arraycopy(v, 0, data, m.start(), v.length);
        return data;
    }

    @Test
    void currentVersionLoadsWithoutWarnings() {
        try (Model m = Model.loadBytes(stumpDeclaring(Model.formatVersion()), 1)) {
            assertEquals(java.util.List.of(), m.warnings());
        }
    }

    /** Before 1.0 another MINOR may number its fields differently: refused. */
    @Test
    void anotherMinorIsRefusedBeforeOne() {
        Matcher cur = SEMVER.matcher(Model.formatVersion());
        assertTrue(cur.matches());
        int major = Integer.parseInt(cur.group(1)), minor = Integer.parseInt(cur.group(2));
        Assumptions.assumeTrue(major == 0, "from 1.0 older minors load");
        java.util.List<String> others = new java.util.ArrayList<>();
        for (int m = 0; m < minor; m++) others.add(major + "." + m + ".0");
        others.add(major + "." + (minor + 1) + ".0");
        for (String v : others) {
            OMLEException e = org.junit.jupiter.api.Assertions.assertThrows(
                    OMLEException.class, () -> Model.loadBytes(stumpDeclaring(v), 1), v);
            assertTrue(e.getMessage().contains(v), e.getMessage());
            assertTrue(e.getMessage().contains(major + "." + minor + ".x only"), e.getMessage());
        }
    }
}
