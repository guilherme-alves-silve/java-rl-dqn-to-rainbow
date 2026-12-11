package br.com.guialves.rflr.gymnasium4j;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import br.com.guialves.rflr.gymnasium4j.utils.ImageFromByteBuffer;
import lombok.Cleanup;
import lombok.Getter;
import lombok.NonNull;
import lombok.experimental.Accessors;
import lombok.extern.slf4j.Slf4j;
import org.bytedeco.cpython.PyObject;

import java.awt.image.BufferedImage;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;

import static br.com.guialves.rflr.djlutils.DJLMemoryManagement.namedAs;
import static br.com.guialves.rflr.gymnasium4j.ActionSpaceType.ActionResult;
import static br.com.guialves.rflr.gymnasium4j.ActionSpaceType.detectActionSpaceType;
import static br.com.guialves.rflr.python.PythonDataStructures.*;
import static br.com.guialves.rflr.python.PythonRuntime.*;
import static br.com.guialves.rflr.python.PythonTypeChecks.isSequence;
import static br.com.guialves.rflr.python.numpy.NumPyByteBuffer.fillFromNumpy;
import static br.com.guialves.rflr.python.numpy.NumPyByteBuffer.onHeapBufferNumpy;
import static org.bytedeco.cpython.global.python.PyGILState_Ensure;
import static org.bytedeco.cpython.global.python.PyGILState_Release;

@Slf4j
@Accessors(fluent = true)
public final class Env implements IEnv {

    private static final boolean DEBUG = true;
    @Getter
    private final String varEnvCode;
    @Getter
    private final String envName;
    private final PyObject pyEnv;
    private final PyObject pyActionSpace;
    private final PyObject pySingleActionSpace;
    private final PyObject pyObservationSpace;
    private final PyObject pyRender;
    private final PyObject pyStep;
    private final PyObject pyReset;
    private final ActionSpaceType actionSpaceType;
    private final boolean vectorized;

    @Getter
    private boolean closed;
    private EnvStateMetadata stateMetadata;
    private EnvRenderMetadata renderMetadata;

    private ByteBuffer stateBuffer;
    private ByteBuffer imageBuffer;
    private boolean scalarObservation;

    Env(@NonNull String varEnvCode,
        @NonNull String envName,
        @NonNull String generatedScript) {
        initPython();
        this.varEnvCode = varEnvCode;
        this.envName = envName;
        exec(generatedScript);

        this.pyEnv = eval("env_" + varEnvCode);
        this.pyActionSpace = attr(pyEnv, "action_space");
        this.vectorized = hasAttr(pyEnv, "single_action_space");
        this.actionSpaceType = detectActionSpaceType(pyActionSpace);
        if (vectorized) {
            this.pySingleActionSpace = attr(pyEnv, "single_action_space");
        } else {
            this.pySingleActionSpace = null;
        }
        this.pyObservationSpace = attr(pyEnv, "observation_space");
        this.pyRender = attr(pyEnv, "render");
        this.pyStep = attr(pyEnv, "step");
        this.pyReset = attr(pyEnv, "reset");
    }

    @Override
    public boolean vectorized() {
        return vectorized;
    }

    @Override
    public boolean scalarObservation() {
        return scalarObservation;
    }

    @Override
    public String actionSpaceStr() {
        checkClosed();
        return toStr(pyActionSpace);
    }

    @Override
    public String singleActionSpaceStr() {
        checkClosed();
        return vectorized ? toStr(pySingleActionSpace) : actionSpaceStr();
    }

    @Override
    public String observationSpaceStr() {
        checkClosed();
        return toStr(pyObservationSpace);
    }

    @Override
    public ActionSpaceType actionSpaceType() {
        return actionSpaceType;
    }

    @Override
    public ActionResult actionSpaceSample() {
        var pySample = callMethod(pyActionSpace, "sample");
        return actionSpaceType.convert(pySample);
    }

    @Override
    public EnvResetResult reset(NDManager sub) {
        this.stateMetadata = null;
        this.stateBuffer = null;

        @Cleanup var result = callFunction(pyReset);
        @Cleanup var pyState = getItem(result, 0);
        var infoMap = getItemMap(result, 1);

        if (!hasAttr(pyState, "shape")) {
            this.scalarObservation = true;
            long observationValue = toLong(pyState);
            var state = namedAs(sub.create(observationValue), "reset-s-state");
            log.debug("Discrete observation: {}", observationValue);
            return new EnvResetResult(state, infoMap);
        }

        this.scalarObservation = false;
        this.stateMetadata = EnvStateMetadata.fromNumpy(pyState);
        this.stateBuffer = onHeapBufferNumpy(stateMetadata.size());

        fillFromNumpy(pyState, stateBuffer);

        var state = namedAs(sub.create(
                stateBuffer,
                stateMetadata.djlShape,
                stateMetadata.djlType
        ), "reset-m-state");

        return new EnvResetResult(state, infoMap);
    }

    @Override
    public EnvStepResult step(ActionResult action, NDManager sub) {
        @Cleanup var result = callFunction(pyStep, action.pyObj);
        NDArray state;
        if (scalarObservation) {
            @Cleanup var pyState = getItem(result, 0);
            long observationValue = toLong(pyState);
            state = namedAs(sub.create(observationValue), "step-s-state");

            log.debug("Discrete observation after step: {}", observationValue);
        } else {
            if (stateBuffer == null) {
                throw new IllegalStateException("You should call reset() first!");
            }

            @Cleanup var item = getItem(result, 0);
            fillFromNumpy(item, stateBuffer);
            state = namedAs(sub.create(
                    stateBuffer,
                    stateMetadata.djlShape,
                    stateMetadata.djlType
            ), "step-m-state");
        }

        double reward = getItemDouble(result, 1);
        boolean terminated = getItemBool(result, 2);
        boolean truncated = getItemBool(result, 3);
        var infoMap = getItemMap(result, 4);

        return new EnvStepResult(reward, terminated, truncated, infoMap, state);
    }

    @Override
    public VecEnvStepResults stepVec(ActionResult actions, NDManager sub) {
        if (null == actions || actions.sizeIfMulti() <= 0L) {
            throw new IllegalArgumentException("actions must not be empty!");
        }

        @Cleanup var result = callFunction(pyStep, actions.pyObj);
        if (stateBuffer == null) {
            throw new IllegalStateException("You should call reset() first!");
        }

        @Cleanup var ndarray = getItem(result, 0);
        fillFromNumpy(ndarray, stateBuffer);
        var states = namedAs(sub.create(
                stateBuffer,
                stateMetadata.djlShape,
                stateMetadata.djlType
        ), "step-vec-states");

        double[] rewards = getItemDoubleArray(result, 1);
        boolean[] terminates = getItemBoolArray(result, 2);
        boolean[] truncates = getItemBoolArray(result, 3);
        var infoMap = getItemMap(result, 4);

        return new VecEnvStepResults(rewards, terminates, truncates, infoMap, states);
    }

    @Override
    public List<BufferedImage> renderVec() {
        @Cleanup var tupleNDArray = callFunction(pyRender);
        if (!isSequence(tupleNDArray)) {
            throw new IllegalArgumentException("The invoked environment is not vectorized!");
        }

        int size = (int) getSequenceSize(tupleNDArray);
        var bufferedImages = new ArrayList<BufferedImage>(size);
        for (int i = 0; i < size; ++i) {
            @Cleanup var ndarray = getItem(tupleNDArray, i);
            var bufferedImage = ndarrayToBufferedImage(ndarray);
            bufferedImages.add(bufferedImage);
        }

        return bufferedImages;
    }

    @Override
    public BufferedImage render() {
        @Cleanup var ndarray = callFunction(pyRender);
        return ndarrayToBufferedImage(ndarray);
    }

    private BufferedImage ndarrayToBufferedImage(PyObject ndarray) {
        if (renderMetadata == null) {
            renderMetadata = EnvRenderMetadata.fromNumpy(ndarray);
            imageBuffer = ByteBuffer
                    .allocateDirect(renderMetadata.size())
                    .order(ByteOrder.nativeOrder());
        }

        fillFromNumpy(ndarray, imageBuffer);

        return ImageFromByteBuffer.byteBufferToImage(
                imageBuffer,
                renderMetadata.width(),
                renderMetadata.height(),
                renderMetadata.channels() == 4
        );
    }

    private void checkClosed() {
        if (closed) throw new IllegalStateException("Already closed!");
    }

    @Override
    public void close() {
        if (closed) {
            log.warn("The env_{} was already closed!", varEnvCode);
            return;
        }
        this.closed = true;

        int state = PyGILState_Ensure();
        try {
            if (DEBUG) {
                log.info("Before close - pyEnv: {}, pyActionSpace: {}, pyObservationSpace: {}, pyRender: {}, pyStep: {}, pyReset: {}",
                        refCount(pyEnv), refCount(pyActionSpace), refCount(pyObservationSpace),
                        refCount(pyRender), refCount(pyStep), refCount(pyReset));
            }

            decRef(pyActionSpace);
            if (pySingleActionSpace != null) decRef(pySingleActionSpace);
            decRef(pyObservationSpace);
            decRef(pyRender);
            decRef(pyStep);
            decRef(pyReset);
            decRef(pyEnv);

            exec("if 'env_%s' in globals(): del env_%s".formatted(varEnvCode, varEnvCode));

            if (DEBUG) {
                log.info("After close - pyEnv: {}, pyActionSpace: {}, pyObservationSpace: {}, pyRender: {}, pyStep: {}, pyReset: {}",
                        refCount(pyEnv), refCount(pyActionSpace), refCount(pyObservationSpace),
                        refCount(pyRender), refCount(pyStep), refCount(pyReset));
            }

            this.stateBuffer = null;
            this.imageBuffer = null;
        } finally {
            PyGILState_Release(state);
        }

        log.info("Closed Env");
    }
}
