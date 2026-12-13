package br.com.guialves.rflr.algorithms.buffer;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import lombok.Cleanup;

import java.util.function.Function;

import static br.com.guialves.rflr.djlutils.DJLUtils.AXIS_0;

public interface IReplayBuffer extends AutoCloseable {

    void store(Experience exp);

    boolean enough(int batchSize);

    /**
     * @param batchSize The number of samples used to generate the mini-batch.
     * @return VecExperience record respecting this order (s, a, r, s', done)
     */
    IVecExperience sample(int batchSize);

    /**
     * Immutable capacity, not the same as size
     * @return capacity
     */
    int capacity();

    int size();

    /**
     * Converts an array of Experiences into a batched NDArray using the provided mapper.
     *
     * <p>The mapper function must add a batch dimension using {@code expandDims(0)}
     * to preserve the batch structure. For example, if each Experience maps to
     * a {@code [3, 3]} NDArray, the mapper should return {@code [1, 3, 3]}.
     *
     * <p><b>Shape behavior:</b>
     * <ul>
     *   <li>With {@code expandDims(0)}: {@code [1, 3, 3]} → {@code [N, 3, 3]} ✓</li>
     *   <li>Without {@code expandDims(0)}: {@code [3, 3]} → {@code [N*3, 3]} ✗</li>
     * </ul>
     *
     * <p><b>Why the concatenation is not closed with {@code @Cleanup}:</b> {@code
     * toDevice(device, false)} is a <i>move</i>: when the device of the concatenation is
     * already the device of the manager, DJL returns <b>the very same array</b> (there is
     * nothing to move), and closing it would release the native resource of the batch that
     * is being returned. The next forward pass would then fail with
     * {@code Native resource has been released already}. It only happens when the batch
     * and the manager share the same device, which is the case of the CPU (the buffer
     * keeps the transitions on the CPU and the manager of the sample is on the CPU too):
     * on the GPU the devices differ, the move creates a new array, and the original one
     * can be released.</p>
     *
     * @param sub    the manager of the sample
     * @param batch  the array of experiences to batch
     * @param mapper maps each experience to its NDArray representation
     * @return concatenated NDArray along axis 0
     */
    default NDArray newAttachedList(final NDManager sub,
                                    final Experience[] batch,
                                    final Function<Experience, NDArray> mapper) {
        var arrays = new NDList(batch.length);
        for (var exp : batch) {
            var mapped = mapper.apply(exp);
            mapped.attach(sub);
            arrays.add(mapped.expandDims(AXIS_0));
        }
        var concat = NDArrays.concat(arrays, AXIS_0);
        var concatDevice = concat.toDevice(sub.getDevice(), false);
        if (concatDevice != concat) {
            // the move created another array: the original one can be released
            concat.close();
        }
        concatDevice.attach(sub);
        return concatDevice;
    }

    boolean isOpen();

    void close();
}
