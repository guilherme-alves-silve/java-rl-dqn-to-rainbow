package br.com.guialves.rflr.algorithms.buffer.carla;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import lombok.Cleanup;

import static br.com.guialves.rflr.djlutils.DJLMemoryManagement.namedAs;
import static br.com.guialves.rflr.djlutils.DJLUtils.AXIS_0;

/**
 * Packs the three CARLA modalities into the single flat vector expected by the
 * reinforcement-learning pipeline.
 *
 * <p>The pipeline of this project carries one {@code NDArray} per observation
 * ({@code IEnv.reset/step} &rarr; {@code Experience} &rarr; {@code IReplayBuffer}
 * &rarr; {@code IVecExperience}), so the CARLA modalities have to travel as one
 * tensor. The packing is lossless: the network splits the vector again with
 * {@link CarlaStateSpec#imageSlice(NDArray)} and friends, and the
 * resulting blocks are bit-identical to the originals.</p>
 */
public class CarlaStatePacker {

    private CarlaStatePacker() {
        throw new IllegalStateException("No CarlaStatePacker!");
    }

    /**
     * Packs a {@link CarlaState} into a single flat vector.
     *
     * @param sub   the sub manager that owns the result
     * @param spec  the layout of the observation
     * @param state the three modalities
     * @return a vector of shape {@code (totalSize())}
     */
    public static NDArray pack(NDManager sub, CarlaStateSpec spec, CarlaState state) {
        return pack(sub, spec, state.image(), state.lidar(), state.sensor());
    }

    /**
     * Packs the three modalities into a single flat vector.
     *
     * <p>The three arrays are flattened and concatenated in the order
     * image, lidar, sensor, which is the layout described by
     * {@link CarlaStateSpec}.</p>
     *
     * <p>e.g.:
     * flatten((3, 128, 128)), flatten((1, 64, 64)), flatten((4)) ->
     * concat((49152), (4096), (4)) ->
     * (53252)
     * </p>
     *
     * @param sub    the manager that owns the result
     * @param spec   the layout of the observation
     * @param image  the camera block
     * @param lidar  the lidar block
     * @param sensor the proprioception block
     * @return a vector of shape {@code (totalSize())}
     */
    public static NDArray pack(NDManager sub,
                               CarlaStateSpec spec,
                               NDArray image,
                               NDArray lidar,
                               NDArray sensor) {
        @Cleanup var parts = new NDList(3);
        parts.add(flatten(image, spec.imageSize(), "pk-c-img"));
        parts.add(flatten(lidar, spec.lidarSize(), "pk-l-img"));
        parts.add(flatten(sensor, spec.sensorSize(), "pk-s-img"));
        var packed = NDArrays.concat(parts, AXIS_0);
        packed.attach(sub);
        return packed;
    }

    public static NDArray flatten(NDArray array,
                                  int expectedSize,
                                  String tagName) {
        if (array.getShape().dimension() == 0) {
            throw new IllegalArgumentException("The %s block must have at least one dimension!".formatted(tagName));
        }
        if ((int) array.getShape().size() != expectedSize) {
            throw new IllegalArgumentException(
                    ("The %s block has %d elements but it's expected to be %d!")
                            .formatted(tagName, array.getShape().size(), expectedSize));
        }

        var flat = array.toType(DataType.FLOAT32, false).flatten();
        return namedAs(flat, tagName);
    }
}
