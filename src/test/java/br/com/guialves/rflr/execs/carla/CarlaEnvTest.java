package br.com.guialves.rflr.execs.carla;

import ai.djl.engine.Engine;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import br.com.guialves.rflr.algorithms.networks.carla.CarlaRainbowQNetwork;
import br.com.guialves.rflr.algorithms.networks.layers.DuelingType;
import br.com.guialves.rflr.execs.carla.space.CarlaActionConverter;
import br.com.guialves.rflr.gymnasium4j.ActionSpaceType;
import lombok.Cleanup;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Tests of the native CARLA environment.
 *
 * <p>The tests need a running CARLA server. When there is none listening on
 * the configured port, they are skipped instead of failing, so the suite
 * stays green on a machine without the simulator.</p>
 *
 * <p>To run them, start the simulator first:</p>
 * <pre>{@code
 * /path/to/CarlaUE4 -carla-rpc-port=2000 -quality-level=Low -resx=1280 -resy=720
 * }</pre>
 */
class CarlaEnvTest {

    private static final double DELTA = 1e-6;

    private static boolean serverIsUp() {
        return CarlaServer.isUp();
    }

    @Test
    void shouldResetAndStep() {
        assumeTrue(serverIsUp(), "No CARLA server listening on " + CarlaServer.host() + ":" + CarlaServer.port());

        var config = CarlaEnvConfig.defaults();
        @Cleanup var manager = NDManager.newBaseManager(Engine.getInstance().defaultDevice());
        @Cleanup var env = new CarlaEnv(config);

        var reset = env.reset(manager);
        assertEquals(new Shape(config.stateSpec().totalSize()), reset.state().getShape());
        assertNotNull(reset.info());

        var action = env.actionSpaceSample();
        var step = env.step(action, manager);
        assertTrue(Double.isFinite(step.reward()));
        assertFalse(step.done() && !step.term() && !step.trunc(), "the flags must be consistent");
        assertEquals(new Shape(config.stateSpec().totalSize()), step.state().getShape());
    }

    @Test
    void shouldProduceDifferentObservations() {
        assumeTrue(serverIsUp(), "No CARLA server listening on " + CarlaServer.host() + ":" + CarlaServer.port());

        var config = CarlaEnvConfig.defaults();
        @Cleanup var manager = NDManager.newBaseManager(Engine.getInstance().defaultDevice());
        @Cleanup var env = new CarlaEnv(config);

        var first = env.reset(manager).state().duplicate();
        // A full throttle drives the car, so the next frame must differ.
        env.step(ActionSpaceType.ActionResult.nativeResult(ActionSpaceType.DISCRETE, 5L), manager);
        var second = env.step(env.actionSpaceSample(), manager).state();

        assertFalse(first.allClose(second, DELTA, DELTA, false),
                "the observation must change while the car moves");
    }

    @Test
    void shouldFeedTheNetworkWithThePackedObservation() {
        assumeTrue(serverIsUp(), "No CARLA server listening on " + CarlaServer.host() + ":" + CarlaServer.port());

        var config = CarlaEnvConfig.defaults();
        @Cleanup var manager = NDManager.newBaseManager(Engine.getInstance().defaultDevice());
        @Cleanup var env = new CarlaEnv(config);

        var reset = env.reset(manager);
        var spec = config.stateSpec();

        @Cleanup var net = new CarlaRainbowQNetwork(CarlaActionConverter.ACTION_COUNT, 51,
                -100f, 100f, spec, manager, DuelingType.MEAN);

        var qValues = net.forward(reset.state().expandDims(0));
        assertEquals(new Shape(1, CarlaActionConverter.ACTION_COUNT), qValues.getShape());
    }

    @Test
    void shouldReportTheCameraFrameDelta() {
        assumeTrue(serverIsUp(), "No CARLA server listening on " + CarlaServer.host() + ":" + CarlaServer.port());

        var config = CarlaEnvConfig.defaults();
        @Cleanup var manager = NDManager.newBaseManager(Engine.getInstance().defaultDevice());
        @Cleanup var env = new CarlaEnv(config);

        env.reset(manager);
        env.step(env.actionSpaceSample(), manager);

        // The camera captures the world at the beginning of the simulated
        // frame, so its frame is never ahead of the tick of the step, and it
        // is usually one frame behind.
        var delta = env.imageFrameDelta();
        assertTrue(delta <= 0, "the camera must never be ahead of the simulation: " + delta);
        assertTrue(delta >= -5, "the camera must not be too far behind: " + delta);
    }
}
