package br.com.guialves.rflr.execs.carla;

import ai.djl.Device;
import ai.djl.ndarray.NDManager;
import lombok.Cleanup;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import java.util.ArrayList;
import java.util.Random;
import java.util.function.Consumer;

import static br.com.guialves.rflr.djlutils.DJLMemoryManagement.cappedParentMgr;
import static br.com.guialves.rflr.djlutils.DJLMemoryManagement.subMgr;
import static br.com.guialves.rflr.djlutils.DJLUtils.gpuCount;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.within;

/**
 * Tests of the lidar rasterizer.
 *
 * <p>The rasterizer projects the point cloud of the lidar into a bird's-eye
 * view: the grid is centered on the ego vehicle and every cell keeps the
 * closest point that falls into it, encoded as {@code 1 - distance / range}.
 * An empty cell is therefore {@code 0} and a point at the ego tends to
 * {@code 1}.</p>
 *
 * <p>The height of the points is ignored, because the raster is a top view.
 * The points that fall outside of the grid are dropped, and not clamped.</p>
 */
class CarlaLidarRasterizerTest {

    private static final int CELLS = 64;
    private static final float RANGE = 20f;
    private static final float TOLERANCE = 1e-5f;

    @ParameterizedTest(name = "{0}x{0}")
    @CsvSource({"16", "48", "64", "128"})
    @DisplayName("The lidar rasterizer produces the planned tensor")
    void shouldProduceThePlannedShape(int cells) {
        withManager(manager -> {
            var rasterizer = new CarlaLidarRasterizer();
            var cloud = syntheticCloud(1000);

            var actual = rasterizer.rasterize(manager, cloud, 1000, cells, RANGE);

            assertThat(actual.getShape().get(0)).isEqualTo(1);
            assertThat(actual.getShape().get(1)).isEqualTo(cells);
            assertThat(actual.getShape().get(2)).isEqualTo(cells);
        });
    }

    @Test
    @DisplayName("The ego vehicle sits at the center of the raster")
    void shouldPlaceTheEgoAtTheCenter() {
        withManager(manager -> {
            var rasterizer = new CarlaLidarRasterizer();

            var raster = rasterizer.rasterize(manager, new float[]{0f, 0f, 0f, 0f}, 1, CELLS, RANGE)
                    .toFloatArray();

            var filled = filledCells(raster);
            assertThat(filled).hasSize(1);
            assertThat(filled[0]).isEqualTo(centerCell());
            assertThat(raster[filled[0]]).isCloseTo(1f, within(TOLERANCE));
        });
    }

    @Test
    @DisplayName("The raster encodes the distance of the closest point")
    void shouldEncodeTheDistance() {
        withManager(manager -> {
            var rasterizer = new CarlaLidarRasterizer();
            // ten meters away, with a range of twenty, is half of the range
            var cloud = new float[]{RANGE / 2f, 0f, 0f, 0f};

            var raster = rasterizer.rasterize(manager, cloud, 1, CELLS, RANGE).toFloatArray();

            var filled = filledCells(raster);
            assertThat(filled).hasSize(1);
            assertThat(raster[filled[0]]).isCloseTo(0.5f, within(TOLERANCE));
        });
    }

    @Test
    @DisplayName("The raster keeps the closest point of every cell")
    void shouldKeepTheClosestPointOfEveryCell() {
        withManager(manager -> {
            var rasterizer = new CarlaLidarRasterizer();
            // two points in the same cell, the second one is farther away
            var cloud = new float[]{10f, 0f, 0f, 0f, 10.3f, 0f, 0f, 0f};

            var raster = rasterizer.rasterize(manager, cloud, 2, CELLS, RANGE).toFloatArray();

            var filled = filledCells(raster);
            assertThat(filled).hasSize(1);
            // the closest point wins, so the cell keeps the value of 10 meters
            assertThat(raster[filled[0]]).isCloseTo(0.5f, within(TOLERANCE));
        });
    }

    @Test
    @DisplayName("The raster drops the points that fall outside of the grid")
    void shouldDropThePointsOutsideOfTheGrid() {
        withManager(manager -> {
            var rasterizer = new CarlaLidarRasterizer();
            // twice the range away, in the direction of the forward axis
            var cloud = new float[]{RANGE * 2f, 0f, 0f, 0f};

            var raster = rasterizer.rasterize(manager, cloud, 1, CELLS, RANGE).toFloatArray();

            assertThat(filledCells(raster)).isEmpty();
        });
    }

    @Test
    @DisplayName("The raster ignores the height of the points")
    void shouldIgnoreTheHeightOfThePoints() {
        withManager(manager -> {
            var rasterizer = new CarlaLidarRasterizer();
            var low = new float[]{4f, 2f, 0.5f, 0f};
            var high = new float[]{4f, 2f, 30f, 0f};

            var first = rasterizer.rasterize(manager, low, 1, CELLS, RANGE).toFloatArray();
            var second = rasterizer.rasterize(manager, high, 1, CELLS, RANGE).toFloatArray();

            assertThat(first).containsExactly(second);
        });
    }

    @Test
    @DisplayName("An empty cloud produces an empty raster")
    void shouldProduceAnEmptyRasterForAnEmptyCloud() {
        withManager(manager -> {
            var rasterizer = new CarlaLidarRasterizer();

            var raster = rasterizer.rasterize(manager, new float[0], 0, CELLS, RANGE).toFloatArray();

            assertThat(filledCells(raster)).isEmpty();
            for (float value : raster) {
                assertThat(value).isCloseTo(0f, within(TOLERANCE));
            }
        });
    }

    @Test
    @DisplayName("The rasterizer handles a cloud bigger than the previous one")
    void shouldHandleABiggerCloud() {
        withManager(manager -> {
            var rasterizer = new CarlaLidarRasterizer();
            var small = new float[]{0f, 0f, 0f, 0f};
            var big = syntheticCloud(5000);

            rasterizer.rasterize(manager, small, 1, CELLS, RANGE);
            var raster = rasterizer.rasterize(manager, big, 5000, CELLS, RANGE).toFloatArray();

            assertThat(filledCells(raster)).isNotEmpty();
        });
    }

    @Test
    @DisplayName("A smaller cloud does not inherit the cells of a bigger one")
    void shouldNotInheritTheCellsOfABiggerCloud() {
        withManager(manager -> {
            var rasterizer = new CarlaLidarRasterizer();
            var big = syntheticCloud(5000);
            var small = new float[]{0f, 0f, 0f, 0f};

            rasterizer.rasterize(manager, big, 5000, CELLS, RANGE);
            var raster = rasterizer.rasterize(manager, small, 1, CELLS, RANGE).toFloatArray();

            // the buffers are reused between the frames, so the cells of the
            // big cloud must not survive in the raster of the small one.
            var filled = filledCells(raster);
            assertThat(filled).hasSize(1);
            assertThat(filled[0]).isEqualTo(centerCell());
        });
    }

    @Test
    @DisplayName("The rasterizer is deterministic")
    void shouldBeDeterministic() {
        withManager(manager -> {
            var rasterizer = new CarlaLidarRasterizer();
            var cloud = syntheticCloud(1000);

            var first = rasterizer.rasterize(manager, cloud, 1000, CELLS, RANGE).toFloatArray();
            var second = rasterizer.rasterize(manager, cloud, 1000, CELLS, RANGE).toFloatArray();

            assertThat(first).containsExactly(second);
        });
    }

    /**
     * The index of the cell that holds the ego vehicle, in the bird's-eye view.
     */
    private static int centerCell() {
        int half = CELLS / 2;
        return half * CELLS + half;
    }

    /**
     * The indexes of the cells that hold a point.
     */
    private static int[] filledCells(float[] raster) {
        var filled = new ArrayList<Integer>();
        for (int i = 0; i < raster.length; i++) {
            if (raster[i] > 0f) {
                filled.add(i);
            }
        }
        return filled.stream()
                .mapToInt(Integer::intValue)
                .toArray();
    }

    private static void withManager(Consumer<NDManager> action) {
        var device = gpuCount() > 0 ? Device.gpu() : Device.cpu();
        @Cleanup var parent = cappedParentMgr(device);
        try (var manager = subMgr(parent, "test")) {
            action.accept(manager);
        }
    }

    private static float[] syntheticCloud(int points) {
        var random = new Random(7);
        var cloud = new float[points * 4];
        for (int i = 0; i < points; i++) {
            cloud[i * 4] = (random.nextFloat() - 0.5f) * 40f;
            cloud[i * 4 + 1] = (random.nextFloat() - 0.5f) * 40f;
            cloud[i * 4 + 2] = random.nextFloat() * 3f;
            cloud[i * 4 + 3] = random.nextFloat();
        }
        return cloud;
    }
}
