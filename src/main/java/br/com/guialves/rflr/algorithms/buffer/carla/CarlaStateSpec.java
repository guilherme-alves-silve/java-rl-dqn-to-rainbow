package br.com.guialves.rflr.algorithms.buffer.carla;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.index.NDIndex;

/**
 * Layout of a packed CARLA observation.
 *
 * <p>The reinforcement-learning pipeline of this project carries a <b>single</b>
 * {@code NDArray} per observation, from {@code IEnv.reset/step} down to
 * {@code IVecExperience.states()}. A CARLA agent, however, observes the world
 * through three different modalities (camera image, lidar and proprioception).
 * Instead of widening every contract of the pipeline, the three modalities are
 * <b>packed</b> into one flat vector and split again inside the network.</p>
 *
 * <p>The packed layout of a single sample is:</p>
 * <pre>
 *   | image (imageChannels * imageHeight * imageWidth) | lidar (lidarChannels * lidarHeight * lidarWidth) | sensor (sensorChannels) |
 * </pre>
 *
 * <p>For a batch the packed tensor has shape {@code (batch, totalSize())}.
 * The three blocks are contiguous, so each one can be recovered with a
 * column slice ({@link NDIndex}) and reshaped back to its natural rank.</p>
 *
 * <p>Proprioception is your body's subconscious ability to sense its own position, movement, and force in space without needing to look: But
 *  in this case is for cars: <a href="https://en.wikipedia.org/wiki/Proprioception">Proprioception (Wikipedia)</a></p>
 *
 * @param imageChannels channels of the camera branch (3 for RGB)
 * @param imageHeight   height of the camera branch, in pixels
 * @param imageWidth    width of the camera branch, in pixels
 * @param lidarChannels channels of the lidar branch (1 for a depth raster)
 * @param lidarHeight   height of the lidar branch, in cells
 * @param lidarWidth    width of the lidar branch, in cells
 * @param sensorChannels length of the proprioception vector
 */
public record CarlaStateSpec(int imageChannels,
                             int imageHeight,
                             int imageWidth,
                             int lidarChannels,
                             int lidarHeight,
                             int lidarWidth,
                             int sensorChannels) {

    public CarlaStateSpec {
        if (imageChannels <= 0 || imageHeight <= 0 || imageWidth <= 0) {
            throw new IllegalArgumentException("Image shape must be positive!");
        }
        if (lidarChannels <= 0 || lidarHeight <= 0 || lidarWidth <= 0) {
            throw new IllegalArgumentException("Lidar shape must be positive!");
        }
        if (sensorChannels <= 0) {
            throw new IllegalArgumentException("Sensor size must be positive!");
        }
    }

    /**
     * Number of floats of the camera block.
     */
    public int imageSize() {
        return imageChannels * imageHeight * imageWidth;
    }

    /**
     * Number of floats of the lidar block.
     */
    public int lidarSize() {
        return lidarChannels * lidarHeight * lidarWidth;
    }

    /**
     * Number of floats of the proprioception block.
     */
    public int sensorSize() {
        return sensorChannels;
    }

    /**
     * Total number of floats of a packed observation.
     */
    public int totalSize() {
        return imageSize() + lidarSize() + sensorSize();
    }

    /**
     * Offset of the lidar block inside the packed vector.
     */
    public int lidarOffset() {
        return imageSize();
    }

    /**
     * Offset of the proprioception block inside the packed vector.
     */
    public int sensorOffset() {
        return imageSize() + lidarSize();
    }

    /**
     * Extracts the camera block of a packed batch.
     *
     * @param packed the packed batch, shape {@code (batch, totalSize())}
     * @return the camera block, shape {@code (batch, imageSize())}
     */
    public NDArray imageSlice(NDArray packed) {
        return slice(packed, 0, imageSize());
    }

    /**
     * Extracts the lidar block of a packed batch.
     *
     * @param packed the packed batch, shape {@code (batch, totalSize())}
     * @return the lidar block, shape {@code (batch, lidarSize())}
     */
    public NDArray lidarSlice(NDArray packed) {
        return slice(packed, lidarOffset(), lidarOffset() + lidarSize());
    }

    /**
     * Extracts the proprioception block of a packed batch.
     *
     * @param packed the packed batch, shape {@code (batch, totalSize())}
     * @return the proprioception block, shape {@code (batch, sensorSize())}
     */
    public NDArray sensorSlice(NDArray packed) {
        return slice(packed, sensorOffset(), totalSize());
    }

    /**
     * Equivalent to {@code packed[:, from:to]} in NumPy, i.e. selects the
     * half-open column range {@code [from, to)} across all rows.
     *
     * <p>Example: if {@code packed.shape == (8, 53252)} and the call is
     * {@code slice(packed, 49152, 53248)}, the result has shape
     * {@code (8, 4096)} and contains columns {@code 49152..53247} of
     * {@code packed}.
     *
     * @param packed the 2D packed array to slice, with shape {@code (batch, size)}
     * @param from   inclusive start column index
     * @param to     exclusive end column index (must satisfy {@code from <= to <= size})
     * @return a view of {@code packed} containing columns {@code [from, to)} of every row
     */
    private static NDArray slice(NDArray packed, int from, int to) {
        return packed.get(new NDIndex().addAllDim().addSliceDim(from, to));
    }

    @Override
    public String toString() {
        return "CarlaStateSpec(image=%dx%dx%d, lidar=%dx%dx%d, sensor=%d, total=%d)".formatted(
                imageChannels, imageHeight, imageWidth,
                lidarChannels, lidarHeight, lidarWidth,
                sensorChannels, totalSize());
    }
}
