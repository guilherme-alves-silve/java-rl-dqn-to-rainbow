package br.com.guialves.rflr.execs.carla;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.opencv.global.opencv_core;

import javax.annotation.concurrent.NotThreadSafe;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;

import static br.com.guialves.rflr.djlutils.DJLMemoryManagement.namedAs;

/**
 * Rasterize the point cloud of the lidar into the depth raster of the
 * observation.
 *
 * <p>Every cell of the grid keeps the closest point that falls into it,
 * encoded as {@code 1 - distance / range}. There are two implementations of
 * the rasterization, one in plain Java and one backed by OpenCV, and both
 * produce the very same raster.</p>
 *
 * The OpenCV rasterization of a point cloud, backed by the JavaCPP presets.
 *
 * <p>The distance of every point is measured by {@code cv::hal::magnitude},
 * the SIMD implementation of OpenCV for the Euclidean norm of two vectors.
 * The coordinates are unpacked straight into the native memory, which is
 * allocated as direct buffers and reused by every frame, and the results are
 * read back through those same buffers. The whole rasterization therefore
 * costs a single native call, the norm, and no native call at all for the
 * points.</p>
 *
 * <p>The direct buffers are expensive to create, since they are page aligned
 * native allocations, so they are only created when the cloud grows bigger
 * than the current capacity.</p>
 *
 * <p>The scatter, which keeps the closest point of every cell, has no
 * OpenCV primitive and stays in Java. It reads the native memory through
 * the direct buffers, which costs no native call at all.</p>
 */
@NotThreadSafe
public class CarlaLidarRasterizer {

    private int capacity;
    private FloatPointer xs;
    private FloatPointer ys;
    private FloatPointer distances;
    private FloatBuffer xsView;
    private FloatBuffer ysView;
    private FloatBuffer distancesView;

    /**
     * Rasterize a point cloud into the depth raster.
     *
     * @param sub    the manager that owns the result
     * @param points     the raw points, four floats per point
     *                   ({@code x}, {@code y}, {@code z} and the intensity)
     * @param pointCount the number of points
     * @param cells      the side of the square grid
     * @param range      the range covered by the raster, in meters
     * @return the {@code (1, cells, cells)} raster
     */
    public NDArray rasterize(NDManager sub, float[] points, int pointCount, int cells, float range) {
        ensureCapacity(pointCount);

        // communication with native memory, exposed by the direct buffer
        for (int i = 0; i < pointCount; ++i) {
            int base = i * Float.BYTES;
            xsView.put(i, points[base]);
            ysView.put(i, points[base + 1]);
        }

        // The Euclidean norm of every point, compute by OpenCV
        opencv_core.magnitude(xs, ys, distances, pointCount);

        var grid = new float[cells * cells];
        float scale = cells / (2f * range);
        float offset = range * scale;
        for (int i = 0; i < pointCount; ++i) {
            int cellX = (int) (xsView.get(i) * scale + offset);
            int cellY = (int) (ysView.get(i) * scale + offset);
            if ((cellX < 0) ||
                (cellX >= cells) ||
                (cellY < 0) ||
                (cellY >= cells)) {
                continue;
            }

            float value = 1f - Math.min(distancesView.get(i) / range, 1f);
            int index = cellY * cells + cellX;
            if (value > grid[index]) {
                grid[index] = value;
            }
        }

        var array = sub.create(grid, new Shape(1, cells, cells));
        array.attach(sub);
        return namedAs(array, "c-ld-to-arr");
    }

    private void ensureCapacity(int pointCount) {
        if (capacity >= pointCount) {
            return;
        }

        this.capacity = Math.max(pointCount * 2, 1024);
        var xsBuffer = ByteBuffer.allocateDirect(capacity * Float.BYTES)
                .order(ByteOrder.nativeOrder());
        var ysBuffer = ByteBuffer.allocateDirect(capacity * Float.BYTES)
                .order(ByteOrder.nativeOrder());
        var distancesBuffer = ByteBuffer.allocateDirect(capacity * Float.BYTES)
                .order(ByteOrder.nativeOrder());
        this.xsView = xsBuffer.asFloatBuffer();
        this.ysView = ysBuffer.asFloatBuffer();
        this.distancesView = distancesBuffer.asFloatBuffer();
        this.xs = new FloatPointer(xsView);
        this.ys = new FloatPointer(ysView);
        this.distances = new FloatPointer(distancesView);
    }
}
