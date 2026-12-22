package br.com.guialves.rflr.utils;

import ai.djl.Device;
import ai.djl.modality.cv.Image;
import ai.djl.modality.cv.util.NDImageUtils;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.util.Pair;
import br.com.guialves.rflr.gymnasium4j.EnvResetResult;
import br.com.guialves.rflr.gymnasium4j.EnvStepResult;
import br.com.guialves.rflr.gymnasium4j.IEnv;
import lombok.Cleanup;
import lombok.experimental.Delegate;
import org.jspecify.annotations.NonNull;

import javax.annotation.concurrent.NotThreadSafe;
import java.util.*;

import static br.com.guialves.rflr.djlutils.DJLMemoryManagement.namedAs;
import static br.com.guialves.rflr.djlutils.DJLMemoryManagement.subMgr;
import static br.com.guialves.rflr.djlutils.DJLUtils.*;
import static br.com.guialves.rflr.gymnasium4j.ActionSpaceType.ActionResult;
import static java.util.Objects.requireNonNull;

/**
 * A preprocessing wrapper for reinforcement learning environments that implements
 * frame skipping, grayscale conversion, resizing, and frame stacking.
 *
 * <p>This wrapper follows the preprocessing pipeline commonly used in Deep Q-Networks (DQN):
 * <ol>
 *   <li>Skip a specified number of frames (action repetition)</li>
 *   <li>Convert RGB frames to grayscale</li>
 *   <li>Resize frames to a fixed dimension</li>
 *   <li>Stack multiple frames to capture temporal information</li>
 * </ol>
 *
 * <p>The implementation is based on concepts from:
 * <a href="https://guilhermealvessilveira.substack.com/p/how-to-never-forget-deep-q-networks">
 * How to Never Forget Deep Q-Networks</a>
 *
 * <p><b>Memory Management:</b>
 * Unlike Python's reference counting, this implementation uses RAII
 * ({@link <a href="https://en.wikipedia.org/wiki/Resource_acquisition_is_initialization">
 *     Resource acquisition is initialization</a>})
 * pattern with try-with-resources blocks to ensure proper NDArray cleanup.
 * Arrays that need to survive beyond method scope are explicitly attached to the parent manager.
 *
 * <p><b>Image Processing Notes:</b>
 * The order of operations is important:
 * <ul>
 *   <li>Images are processed as HWC (Height, Width, Channels) format for resize operations</li>
 *   <li>After resizing, arrays are transposed to CHW (Channels, Height, Width) for neural network input</li>
 *   <li>Frame concatenation happens along the channel dimension (axis 0 after transpose)</li>
 * </ul>
 *
 * Reference:
 *  <a href="https://gymnasium.farama.org/v1.3.0/_modules/gymnasium/wrappers/atari_preprocessing/">
 *      Source code for gymnasium.wrappers.atari_preprocessing</a>
 */
@NotThreadSafe
public final class AtariPreProcessingWrapper implements IEnv {

    /** Marker for {@link #finishConcatenateFrames} indicating a reset call. */
    private static final boolean IS_RESET = true;
    /** Marker for {@link #finishConcatenateFrames} indicating a step call. */
    private static final boolean IS_STEP = false;

    @Delegate
    private final IEnv env;
    private final int skip;
    private final int resize;
    private final int concatenate;
    private final Image.Interpolation interpolation;
    private final Deque<NDArray> frames;
    private final NDManager framesManager;

    public AtariPreProcessingWrapper(IEnv env, int skip, int resize, int concatenate) {
        this(env, skip, resize, concatenate, Image.Interpolation.BILINEAR);
    }

    public AtariPreProcessingWrapper(IEnv env, int skip, int resize, int concatenate, Image.Interpolation interpolation) {
        if (skip < 1) throw new IllegalArgumentException("skip must be >= 1");
        if (resize <= 0) throw new IllegalArgumentException("resize must be > 0");
        if (concatenate < 1) throw new IllegalArgumentException("concatenate must be >= 1");
        this.env = env;
        this.skip = skip;
        this.concatenate = concatenate;
        this.resize = resize;
        this.interpolation = requireNonNull(interpolation, "interpolation cannot be null!");
        this.frames = new ArrayDeque<>(concatenate);
        this.framesManager = newSubManager();
    }

    private static @NonNull NDManager newSubManager() {
        return namedAs(NDManager.newBaseManager(Device.cpu()),
                "sub-appcw");
    }

    @Override
    public EnvStepResult step(ActionResult action, NDManager sub) {

        @Cleanup var imgSub = subMgr(sub, "apprc");

        var rewards = new double[Math.max(skip, concatenate)];
        var steps = skipFrames(action, imgSub, rewards);
        var penultimateStep = steps[0];
        var lastStep = steps[1];

        assert lastStep != null;

        var lastFrame = grayscaleAndResize(lastStep.state());
        if (skip > 1 && penultimateStep != null) {
            var penultiFrame = grayscaleAndResize(penultimateStep.state());
            addLikeLRUSolvedFlickeringFrame(lastFrame, penultiFrame);
        } else {
            addLikeLRU(lastFrame);
        }

        var result = finishConcatenateFrames(frames, rewards, IS_STEP);
        NDArray state = result.getKey();
        double totalReward = result.getValue();

        return new EnvStepResult(
            totalReward,
            lastStep.term(),
            lastStep.trunc(),
            lastStep.info(),
            imgSub.ret(state)
        );
    }

    /**
     * @param state expected in the format HWC (Height, Width, Channels)
     */
    private NDArray grayscaleAndResize(NDArray state) {
        var grayscale = grayscaleFrame(state);
        return resizeFrame(grayscale);
    }

    /**
     * Mitigates the Atari frame-flickering artifact by computing the pixel-wise
     * maximum of the two most recent observations and pushing the result into
     * the frame LRU buffer.
     *
     * <p>Atari games often do not render every sprite on every frame due to
     * hardware restrictions. Sprites (e.g., the knights in Joust) may be
     * rendered every other frame, or even every 3 frames (e.g., Wizard of Wor).
     * As recommended by the ALE documentation, the standard workaround is to
     * compute the pixel-wise maximum of the previous 2 observations:
     *
     * <blockquote>
     * "Frame flickering: Atari games often do not render every sprite every frame
     * due to hardware restrictions. Instead, sprites (such as the knights in Joust)
     * are sometimes rendered every other frame or even (in Wizard of Wor) every 3
     * frames. The standard way of handling this computing [sic] the pixel-wise maximum
     * of the previous 2 observations."
     * </blockquote>
     *
     * <p>This implementation applies {@code lastFrame.maximum(penultiFrame)} and
     * stores the result in the LRU buffer via {@link #addLikeLRU(NDArray)}.
     *
     * @param lastFrame     the most recent observation (must have the same shape
     *                      as {@code penultiFrame})
     * @param penultiFrame  the second most recent observation
     *
     * @see <a href="https://ale.farama.org/multi-agent-environments/">
     *      ALE — Multi-agent environments</a>
     * @see <a href="https://forums.atariage.com/topic/335228-quick-question-about-frame-blending/">
     *      AtariAge — Quick question about frame blending</a>
     */
    private void addLikeLRUSolvedFlickeringFrame(NDArray lastFrame, NDArray penultiFrame) {
        var flickeryFrameSolved = lastFrame.maximum(penultiFrame);
        addLikeLRU(flickeryFrameSolved);
        flickeryFrameSolved.attach(framesManager);
    }

    /**
     * Inserts {@code newFrame} into the LRU buffer, evicting and closing the
     * oldest frame if the buffer is already full.
     *
     * <p>Closing the evicted {@code NDArray} releases its native memory, which
     * is required to avoid leaks when frames are managed outside the JVM heap.
     *
     * @param newFrame the frame to insert; must not be {@code null}
     */
    private void addLikeLRU(NDArray newFrame) {
        var oldFrame = frames.poll();
        if (oldFrame != null) oldFrame.close();
        frames.addLast(newFrame);
    }

    EnvStepResult[] skipFrames(ActionResult action, NDManager sub, double[] rewards) {

        EnvStepResult penultimateStep = null;
        EnvStepResult lastStep = null;
        for (int i = 0; i < skip; i++) {
            penultimateStep = lastStep;
            lastStep = env.step(action, sub);
            if (i >= rewards.length) {
                System.out.println();
            }
            rewards[i] = lastStep.reward();
            if (lastStep.done()) break;
        }

        return new EnvStepResult[] {
                penultimateStep,
                lastStep
        };
    }

    /**
     * Converts an HWC RGB frame to a single-channel grayscale frame.
     *
     * @param state HWC frame (Height, Width, Channels)
     * @return HW grayscale frame as {@link DataType#UINT8}
     */
    NDArray grayscaleFrame(NDArray state) {
        return state.toType(DataType.FLOAT32, false)
                .mean(AXIS_2_ARR, KEEP_DIMS)
                .toType(DataType.UINT8, false);
    }

    /**
     * Resizes an HW (grayscale) frame to {@code resize x resize} and transposes
     * it from HW to CHW layout for neural-network input.
     *
     * @param state HW grayscale frame
     * @return CHW frame of shape {@code [1, resize, resize]}
     */
    NDArray resizeFrame(NDArray state) {
        return NDImageUtils.resize(state, resize, resize, interpolation)
                .transpose(AXIS_2, AXIS_0, AXIS_1);
    }

    /**
     * Pads the {@code frames} deque to {@code concatenate} entries by duplicating
     * the most recent frame, concatenates all frames along the channel axis
     * (axis 0), and computes the total reward from {@code rewards}.
     *
     * <p>When {@code isReset} is {@code true}, padding rewards are set to
     * {@code 0.0}; otherwise, they replicate the previous reward to preserve
     * the reward sum semantics of frame skipping.
     *
     * @param frames   the frame LRU deque; will be mutated (padded)
     * @param rewards  the per-step rewards; will be mutated during padding
     * @param isReset  {@code true} on reset, {@code false} on step
     * @return a pair of (concatenated state, total reward)
     */
    Pair<NDArray, Double> finishConcatenateFrames(Deque<NDArray> frames, double[] rewards, boolean isReset) {
        for (int i = 0; frames.size() < concatenate; ++i) {
            frames.add(frames.getLast().duplicate());
            if (isReset) rewards[i] = 0.0;
            else rewards[i] = rewards[i > 0? i - 1 : 0];
        }

        var state = namedAs(NDArrays.concat(new NDList(frames), AXIS_0), "s");
        frames.forEach(frame -> frame.attach(framesManager));

        double totalReward = getTotalReward(rewards);
        return new Pair<>(state, totalReward);
    }

    /**
     * Returns the sum of all rewards in the array.
     *
     * <p>Implemented this way to optimize the execution: lambda is sugar
     * syntax, but a for-each loop tends to execute faster, and in RL we
     * do many iterations.
     *
     * @param rewards the reward array
     * @return the sum of all elements
     */
    double getTotalReward(double[] rewards) {
        double totalReward = 0;
        for (var reward : rewards) {
            totalReward += reward;
        }

        return totalReward;
    }

    @Override
    public EnvResetResult reset(NDManager sub) {

        frames.forEach(NDArray::close);
        frames.clear();
        @Cleanup var imgSub = subMgr(sub, "pre-proces-r");

        var resetResult = env.reset(imgSub);
        var rawState = resetResult.state();
        var info = resetResult.info();

        var gray = grayscaleFrame(rawState);
        var resized = resizeFrame(gray);
        var rewards = new double[Math.max(skip, concatenate)];

        frames.add(resized.duplicate());
        var result = finishConcatenateFrames(frames, rewards, IS_RESET);
        var state = result.getKey();

        state.attach(sub);
        return new EnvResetResult(state, info);
    }

    @Override
    public void close() {
        env.close();
        framesManager.close();
    }
}
