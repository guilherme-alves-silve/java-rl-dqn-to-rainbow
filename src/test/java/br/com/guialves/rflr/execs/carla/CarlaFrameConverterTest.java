package br.com.guialves.rflr.execs.carla;

import ai.djl.Device;
import ai.djl.ndarray.NDManager;
import lombok.Cleanup;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import java.util.Arrays;
import java.util.Random;
import java.util.function.Consumer;

import static br.com.guialves.rflr.djlutils.DJLMemoryManagement.cappedParentMgr;
import static br.com.guialves.rflr.djlutils.DJLMemoryManagement.subMgr;
import static br.com.guialves.rflr.djlutils.DJLUtils.gpuCount;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

/**
 * Tests of the camera converter.
 *
 * <p>The converter turns the raw BGRA frame of the CARLA camera into the
 * {@code (3, height, width)} RGB tensor of the observation, normalized to
 * {@code [0, 1]} and laid out in the planar NCHW order the network
 * expects.</p>
 *
 * <p>The conversion runs in two stages: {@code cvtColor} turns BGRA into RGB
 * with the SIMD implementation of OpenCV, and {@code blobFromImage} scales
 * the pixels and writes them in the planar layout. Both stages are covered
 * here, because a swap of the channels would silently feed the network with
 * a mirrored color image.</p>
 */
class CarlaFrameConverterTest {

    private static final float TOLERANCE = 1e-5f;

    @ParameterizedTest(name = "{0}x{1}")
    @CsvSource({"16,16", "64,64", "128,128", "8,32"})
    @DisplayName("The camera converter produces the planned tensor")
    void shouldProduceThePlannedShape(int height, int width) {
        withManager(manager -> {
            var converter = new CarlaFrameConverter(height, width);

            var actual = converter.convert(manager, syntheticFrame(height, width), height, width);

            assertThat(actual.getShape().get(0)).isEqualTo(3);
            assertThat(actual.getShape().get(1)).isEqualTo(height);
            assertThat(actual.getShape().get(2)).isEqualTo(width);
        });
    }

    @Test
    @DisplayName("The converter turns BGRA into RGB")
    void shouldConvertBgraIntoRgb() {
        withManager(manager -> {
            var converter = new CarlaFrameConverter(1, 1);
            // a single pixel: blue=10, green=20, red=30, alpha=255
            var frame = new byte[]{10, 20, 30, (byte) 255};

            var actual = converter.convert(manager, frame, 1, 1).toFloatArray();

            // the planar layout puts the red plane first
            assertThat(actual[0]).isCloseTo(30f / 255f, within(TOLERANCE));
            assertThat(actual[1]).isCloseTo(20f / 255f, within(TOLERANCE));
            assertThat(actual[2]).isCloseTo(10f / 255f, within(TOLERANCE));
        });
    }

    @Test
    @DisplayName("The converter normalizes the pixels to the unit range")
    void shouldNormalizeThePixels() {
        withManager(manager -> {
            var converter = new CarlaFrameConverter(2, 2);

            var white = new byte[2 * 2 * 4];
            Arrays.fill(white, (byte) 255);
            var saturated = converter.convert(manager, white, 2, 2).toFloatArray();
            for (float value : saturated) {
                assertThat(value).isCloseTo(1f, within(TOLERANCE));
            }

            var black = converter.convert(manager, new byte[2 * 2 * 4], 2, 2).toFloatArray();
            for (float value : black) {
                assertThat(value).isCloseTo(0f, within(TOLERANCE));
            }
        });
    }

    @Test
    @DisplayName("The converter ignores the alpha channel")
    void shouldIgnoreTheAlphaChannel() {
        withManager(manager -> {
            var converter = new CarlaFrameConverter(1, 1);

            var opaque = converter.convert(manager, new byte[]{10, 20, 30, (byte) 255}, 1, 1).toFloatArray();
            var transparent = converter.convert(manager, new byte[]{10, 20, 30, 0}, 1, 1).toFloatArray();

            assertThat(opaque).containsExactly(transparent);
        });
    }

    @Test
    @DisplayName("The converter rejects a frame with another size")
    void shouldRejectAFrameWithAnotherSize() {
        withManager(manager -> {
            var converter = new CarlaFrameConverter(16, 16);

            assertThatThrownBy(() -> converter.convert(manager, syntheticFrame(8, 8), 8, 8))
                    .isInstanceOf(IllegalArgumentException.class)
                    .hasMessageContaining("8x8")
                    .hasMessageContaining("16x16");
        });
    }

    @Test
    @DisplayName("The converter is deterministic")
    void shouldBeDeterministic() {
        withManager(manager -> {
            var converter = new CarlaFrameConverter(16, 16);
            var frame = syntheticFrame(16, 16);

            var first = converter.convert(manager, frame, 16, 16).toFloatArray();
            var second = converter.convert(manager, frame, 16, 16).toFloatArray();

            assertThat(first).containsExactly(second);
        });
    }

    @Test
    @DisplayName("The converter does not overwrite the tensor of the previous frame")
    void shouldNotOverwriteThePreviousTensor() {
        withManager(manager -> {
            var converter = new CarlaFrameConverter(4, 4);
            var white = new byte[4 * 4 * 4];
            Arrays.fill(white, (byte) 255);

            var first = converter.convert(manager, white, 4, 4).toFloatArray();
            converter.convert(manager, new byte[4 * 4 * 4], 4, 4);

            // the converter reuses the same native blob for every frame, so the
            // tensor of the first frame must have been copied out of it.
            for (float value : first) {
                assertThat(value).isCloseTo(1f, within(TOLERANCE));
            }
        });
    }

    private static void withManager(Consumer<NDManager> action) {
        var device = gpuCount() > 0 ? Device.gpu() : Device.cpu();
        @Cleanup var parent = cappedParentMgr(device);
        try (var manager = subMgr(parent, "test")) {
            action.accept(manager);
        }
    }

    private static byte[] syntheticFrame(int height, int width) {
        var random = new Random(42);
        var pixels = new byte[height * width * 4];
        for (int i = 0; i < pixels.length; i += 4) {
            pixels[i] = (byte) random.nextInt(256);
            pixels[i + 1] = (byte) random.nextInt(256);
            pixels[i + 2] = (byte) random.nextInt(256);
            pixels[i + 3] = (byte) 255;
        }
        return pixels;
    }
}
