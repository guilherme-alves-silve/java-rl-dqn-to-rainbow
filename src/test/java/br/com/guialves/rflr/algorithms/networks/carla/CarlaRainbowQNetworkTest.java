package br.com.guialves.rflr.algorithms.networks.carla;

import ai.djl.engine.Engine;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Parameter;
import br.com.guialves.rflr.algorithms.buffer.carla.CarlaStatePacker;
import br.com.guialves.rflr.algorithms.buffer.carla.CarlaStateSpec;
import br.com.guialves.rflr.algorithms.networks.layers.DuelingType;
import lombok.Cleanup;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import java.util.ArrayList;

import static br.com.guialves.rflr.djlutils.DJLUtils.AXIS_0;
import static org.junit.jupiter.api.Assertions.*;

class CarlaRainbowQNetworkTest {

    private static final int IMAGE_CHANNELS = 3;
    private static final int IMAGE_SIZE = 128;
    private static final int LIDAR_CHANNELS = 1;
    private static final int LIDAR_SIZE = 64;
    private static final int SENSOR_SIZE = 4;
    private static final int ACTIONS = 9;
    private static final int ATOMS = 51;
    private static final float DELTA = 1e-6f;

    private static NDManager manager;
    private static CarlaStateSpec spec;

    @BeforeAll
    static void setUp() {
        manager = NDManager.newBaseManager(Engine.getInstance().defaultDevice());
        spec = new CarlaStateSpec(IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_SIZE,
                LIDAR_CHANNELS, LIDAR_SIZE, LIDAR_SIZE, SENSOR_SIZE);
    }

    @AfterAll
    static void cleanup() {
        manager.close();
    }

    private NDArray randomState(NDManager mgr, int batch) {
        @Cleanup var parts = new NDList(batch);
        for (int i = 0; i < batch; ++i) {
            var image = mgr.randomUniform(0f, 1f, new Shape(IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_SIZE));
            var lidar = mgr.randomUniform(0f, 1f, new Shape(LIDAR_CHANNELS, LIDAR_SIZE, LIDAR_SIZE));
            var sensor = mgr.randomUniform(0f, 1f, new Shape(SENSOR_SIZE));
            parts.add(CarlaStatePacker.pack(mgr, spec, image, lidar, sensor));
        }
        var stacked = NDArrays.stack(parts, AXIS_0);
        stacked.attach(mgr);
        // (batch, 53252)
        return stacked;
    }

    @Test
    void shouldComputeTotalSize() {
        assertEquals(IMAGE_CHANNELS * IMAGE_SIZE * IMAGE_SIZE
                + LIDAR_CHANNELS * LIDAR_SIZE * LIDAR_SIZE
                + SENSOR_SIZE, spec.totalSize());
    }

    @Test
    void shouldPackAndSliceBack() {
        var image = manager.randomUniform(0f, 1f, new Shape(IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_SIZE));
        var lidar = manager.randomUniform(0f, 1f, new Shape(LIDAR_CHANNELS, LIDAR_SIZE, LIDAR_SIZE));
        var sensor = manager.randomUniform(0f, 1f, new Shape(SENSOR_SIZE));

        var packed = CarlaStatePacker.pack(manager, spec, image, lidar, sensor);
        assertEquals(new Shape(spec.totalSize()), packed.getShape());

        var batch = packed.expandDims(0);
        var imageBack = spec.imageSlice(batch).reshape(1, IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_SIZE);
        var lidarBack = spec.lidarSlice(batch).reshape(1, LIDAR_CHANNELS, LIDAR_SIZE, LIDAR_SIZE);
        var sensorBack = spec.sensorSlice(batch).reshape(1, SENSOR_SIZE);

        assertTrue(image.expandDims(0).allClose(imageBack, DELTA, DELTA, false));
        assertTrue(lidar.expandDims(0).allClose(lidarBack, DELTA, DELTA, false));
        assertTrue(sensor.expandDims(0).allClose(sensorBack, DELTA, DELTA, false));
    }

    @ParameterizedTest
    @EnumSource(DuelingType.class)
    void shouldProduceQValuesForBatch(DuelingType duelingType) {
        @Cleanup var net = new CarlaRainbowQNetwork(ACTIONS, ATOMS, -10f, 10f, spec, manager, duelingType);
        var batch = randomState(manager, 8);
        var qValues = net.forward(batch);
        assertEquals(new Shape(8, ACTIONS), qValues.getShape());
    }

    @ParameterizedTest
    @EnumSource(DuelingType.class)
    void shouldProduceDistributionForBatch(DuelingType duelingType) {
        @Cleanup var net = new CarlaRainbowQNetwork(ACTIONS, ATOMS, -10f, 10f, spec, manager, duelingType);
        var batch = randomState(manager, 4);
        var dist = net.forwardDist(batch, java.util.function.UnaryOperator.identity());
        assertEquals(new Shape(4, ACTIONS, ATOMS), dist.getShape());
    }

    @ParameterizedTest
    @EnumSource(DuelingType.class)
    void shouldBackpropagateThroughTheThreeBranches(DuelingType duelingType) {
        @Cleanup var net = new CarlaRainbowQNetwork(ACTIONS, ATOMS, -10f, 10f, spec, manager, duelingType);
        net.train();
        var batch = randomState(manager, 4);

        var engine = Engine.getInstance();
        try (var gradCollector = engine.newGradientCollector()) {
            var qValues = net.forward(batch);
            var loss = qValues.mean();
            gradCollector.backward(loss);

            var block = net.getBlock();
            var gradients = new ArrayList<Parameter>();
            block.getParameters().forEach(pair -> gradients.add(pair.getValue()));

            assertFalse(gradients.isEmpty(), "the network must expose trainable parameters");
            var anyGradient = false;
            for (var parameter : gradients) {
                var gradient = parameter.getArray().getGradient();
                if (gradient != null && gradient.abs().sum().getFloat() > 0f) {
                    anyGradient = true;
                    break;
                }
            }
            assertTrue(anyGradient, "at least one parameter must receive a non-zero gradient");
        }
    }

    @ParameterizedTest
    @EnumSource(DuelingType.class)
    void shouldCloneNetwork(DuelingType duelingType) throws Exception {
        @Cleanup var net = new CarlaRainbowQNetwork(ACTIONS, ATOMS, -10f, 10f, spec, manager, duelingType);
        @Cleanup var cloned = net.clone();
        var batch = randomState(manager, 2);
        assertEquals(net.forward(batch).getShape(), cloned.forward(batch).getShape());
    }
}
