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
 * ({@linktourl https://en.wikipedia.org/wiki/Resource_acquisition_is_initialization})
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
 */
@NotThreadSafe
public final class AtariPreProcessingWrapper implements IEnv {

    private static final boolean IS_RESET = true;
    private static final boolean IS_STEP = false;

    @Delegate
    private final IEnv env;
    private final int skip;
    private final int resize;
    private final int concatenate;
    private final Image.Interpolation interpolation;
    private final Deque<NDArray> frames;
    private final NDManager subManager;

    public AtariPreProcessingWrapper(IEnv env, int skip, int resize, int concatenate) {
        this(env, skip, resize, concatenate, Image.Interpolation.BILINEAR);
    }

    public AtariPreProcessingWrapper(IEnv env, int skip, int resize, int concatenate, Image.Interpolation interpolation) {
        if (concatenate < 1) throw new IllegalArgumentException("concatenate must be greater or equal to 1!");
        this.env = env;
        this.skip = skip;
        this.concatenate = concatenate;
        this.resize = resize;
        this.interpolation = interpolation;
        this.frames = new ArrayDeque<>(concatenate);
        this.subManager = newSubManager();
    }

    private static @NonNull NDManager newSubManager() {
        return namedAs(NDManager.newBaseManager(Device.cpu()),
                "sub-appcw");
    }

    @Override
    public EnvStepResult step(ActionResult action, NDManager sub) {

        @Cleanup var imgSub = subMgr(sub, "apprc");

        var rewards = new ArrayList<Double>();
        var steps = skipFrames(action, imgSub, rewards);
        var penultimateStep = steps[0];
        var lastStep = steps[1];

        assert lastStep != null;

        var lastFrame = grayscaleAndResize(lastStep.state());
        if (skip > 1 && penultimateStep != null) {
            var penultiFrame = grayscaleAndResize(penultimateStep.state());
            addFramesToSolveFlickeryFrame(lastFrame, penultiFrame);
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

    private NDArray grayscaleAndResize(NDArray state) {
        var grayscale = grayscaleFrame(state);
        return resizeFrame(grayscale);
    }

    private void addFramesToSolveFlickeryFrame(NDArray lastFrame, NDArray penultiFrame) {
        var flickeryFrameSolved = lastFrame.maximum(penultiFrame);
        addLikeLRU(flickeryFrameSolved);
        flickeryFrameSolved.attach(subManager);
    }

    private void addLikeLRU(NDArray newFrame) {
        var oldFrame = frames.poll();
        if (oldFrame != null) oldFrame.close();
        frames.addLast(newFrame);
    }

    EnvStepResult[] skipFrames(ActionResult action, NDManager sub, List<Double> rewards) {

        EnvStepResult penultimateStep = null;
        EnvStepResult lastStep = null;
        for (int i = 0; i < skip; i++) {
            penultimateStep = lastStep;
            lastStep = env.step(action, sub);
            rewards.add(lastStep.reward());
            if (lastStep.done()) break;
        }

        return new EnvStepResult[] {
                penultimateStep,
                lastStep
        };
    }

    NDArray grayscaleFrame(NDArray state) {
        return state.toType(DataType.FLOAT32, false)
                .mean(AXIS_2_ARR, KEEP_DIMS)
                .toType(DataType.UINT8, false);
    }

    NDArray resizeFrame(NDArray state) {
        return NDImageUtils.resize(state, resize, resize, interpolation)
                .transpose(AXIS_2, AXIS_0, AXIS_1);
    }

    Pair<NDArray, Double> finishConcatenateFrames(Deque<NDArray> frames, List<Double> rewards, boolean isReset) {
        while (frames.size() < concatenate) {
            frames.add(frames.getLast().duplicate());
            if (isReset) rewards.add(0.0);
            else rewards.add(rewards.getLast());
        }

        var state = namedAs(NDArrays.concat(new NDList(frames), AXIS_0), "s");
        frames.forEach(frame -> frame.attach(subManager));

        double totalReward = getTotalReward(rewards);
        return new Pair<>(state, totalReward);
    }

    /**
     * Implemented this way to optimize the execution,
     * lambda is sugar syntax but for each loop
     * tends to execute faster, and in RL we do
     * many iterations.
     */
    double getTotalReward(List<Double> rewards) {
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
        var rewards = new ArrayList<Double>();
        rewards.add(0.0);

        frames.add(resized.duplicate());
        var result = finishConcatenateFrames(frames, rewards, IS_RESET);
        var state = result.getKey();

        state.attach(sub);
        return new EnvResetResult(state, info);
    }

    @Override
    public void close() {
        env.close();
        subManager.close();
    }
}
