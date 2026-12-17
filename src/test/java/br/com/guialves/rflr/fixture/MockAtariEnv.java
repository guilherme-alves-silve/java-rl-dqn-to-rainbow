package br.com.guialves.rflr.fixture;

import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.index.NDIndex;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import br.com.guialves.rflr.gymnasium4j.ActionSpaceType;
import br.com.guialves.rflr.gymnasium4j.EnvResetResult;
import br.com.guialves.rflr.gymnasium4j.EnvStepResult;
import br.com.guialves.rflr.gymnasium4j.IEnv;
import lombok.Cleanup;

import java.awt.image.BufferedImage;
import java.util.Collections;

/**
 * Minimal {@link IEnv} that just keeps cycling for the duration of a single
 * {@code selectAction} call. The agent only ever invokes
 * {@code actionSpaceType()} on the env during selection, so this is enough to
 * satisfy the constructor.
 */
public final class MockAtariEnv implements IEnv {

    private static final int CHANNELS = 3;
    private final int obsDim;
    private final int nActions;
    private final ActionSpaceType type = ActionSpaceType.DISCRETE;
    private int lastState;

    public MockAtariEnv(int obsDim, int nActions) {
        this.obsDim = obsDim;
        this.nActions = nActions;
        this.lastState = 1;
    }

    @Override
    public String envName() {
        return MockAtariEnv.class.getName();
    }

    @Override
    public boolean closed() {
        return false;
    }

    @Override
    public boolean scalarObservation() {
        return true;
    }

    @Override
    public ActionSpaceType actionSpaceType() {
        return type;
    }

    @Override
    public String actionSpaceStr() {
        return "Discrete(" + nActions + ")";
    }

    @Override
    public String observationSpaceStr() {
        return "Box(%d, %d)".formatted(obsDim, obsDim);
    }

    @Override
    public ActionSpaceType.ActionResult actionSpaceSample() {
        return type.get(0);
    }

    @Override
    public EnvResetResult reset(NDManager manager) {
        this.lastState = 1;
        var state = manager.zeros(new Shape(obsDim, obsDim, CHANNELS), DataType.INT32);
        return new EnvResetResult(state,
                Collections.emptyMap());
    }

    @Override
    public EnvStepResult step(ActionSpaceType.ActionResult action, NDManager sub) {
        var next = sub.zeros(new Shape(1, obsDim, 1), DataType.INT32);
        next.set(new NDIndex().addAllDim(), lastState);
        ++lastState;
        return new EnvStepResult(0.0, false, false, Collections.emptyMap(), next);
    }

    @Override
    public BufferedImage render() {
        return null;
    }

    @Override
    public void close() {
        // Ignored
    }

    @Override
    public boolean vectorized() {
        return false;
    }
}
