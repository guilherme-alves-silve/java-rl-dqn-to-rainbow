package br.com.guialves.rflr.algorithms.buffer;

import ai.djl.Device;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import br.com.guialves.rflr.fixture.ExperienceFixture;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static br.com.guialves.rflr.djlutils.DJLUtils.gpuCount;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The mini-batch is assembled by {@link IReplayBuffer#newAttachedList}, which moves the
 * concatenation to the device of the manager of the sample with
 * {@code toDevice(device, false)}. That call is a <b>move</b>: when the array is already
 * on the target device, the DJL returns <b>the very same array</b>, because there is
 * nothing to move.
 *
 * <p>The device of the manager of the sample is the <b>default device of the engine</b>
 * ({@code DJLMemoryManagement#subMgr}), and the buffer keeps the transitions on the CPU
 * ({@code DJLMemoryManagement#subMgrInCPU}). So:</p>
 *
 * <ul>
 *   <li>on a machine with a GPU the devices differ: the move creates a new array and the
 *       original one can be released;</li>
 *   <li>on a machine with only a CPU both are on the CPU: the array that is returned is
 *       the same one that was concatenated, and releasing it kills the batch. The next
 *       forward pass then fails with {@code Native resource has been released already}.</li>
 * </ul>
 *
 * <p>The first test forces the condition of a CPU-only machine (both on the CPU) on any
 * machine, GPU or not, so the regression is covered by the normal test run. The last one
 * covers the whole {@code sample()} path, which only happens on a CPU-only engine.</p>
 */
class ReplayBufferCpuDeviceTest {

    private static final int BUFFER_CAPACITY = 16;
    private static final int BATCH_SIZE = 4;
    private static final int N_EXPERIENCES = 8;

    @Test
    @DisplayName("The batch must stay alive when the buffer and the sample manager share the device")
    void shouldReturnAReadableBatchWhenTheSampleManagerIsOnTheCpu() {
        // The situation of a machine with only a CPU: the buffer keeps the transitions on
        // the CPU and the manager of the sample is on the CPU too, so the move
        // toDevice(cpu, false) has nothing to move and returns the very same array.
        try (var manager = NDManager.newBaseManager(Device.cpu())) {
            var buffer = new ExperienceReplayBuffer(BUFFER_CAPACITY, manager);
            var experiences = fill(buffer, manager);

            try (var sub = NDManager.newBaseManager(Device.cpu())) {
                var batch = buffer.newAttachedList(sub, experiences, exp -> exp.state().duplicate());

                assertEquals(Device.cpu(), batch.getDevice(), "the batch must be on the CPU");
                assertEquals(new Shape(N_EXPERIENCES, 3, 3), batch.getShape());
                assertDoesNotThrow(() -> {
                    var data = batch.toFloatArray();
                    assertEquals(N_EXPERIENCES * 3 * 3, data.length);
                }, "the batch must not be released: the forward pass reads it");
            }
            buffer.close();
        }
    }

    @Test
    @DisplayName("The batch must stay alive when the sample manager is on the GPU")
    void shouldReturnAReadableBatchWhenTheSampleManagerIsOnTheGpu() {
        assumeTrue(gpuCount() > 0, "GPU is not available");

        // The situation of a machine with a GPU: the devices differ, the move creates a
        // new array and the original one is released. The batch must be readable too.
        try (var manager = NDManager.newBaseManager(Device.cpu())) {
            var buffer = new ExperienceReplayBuffer(BUFFER_CAPACITY, manager);
            var experiences = fill(buffer, manager);

            try (var sub = NDManager.newBaseManager(Device.gpu())) {
                var batch = buffer.newAttachedList(sub, experiences, exp -> exp.state().duplicate());

                assertEquals(Device.gpu(), batch.getDevice(), "the batch must be on the GPU");
                assertEquals(new Shape(N_EXPERIENCES, 3, 3), batch.getShape());
                assertDoesNotThrow(() -> {
                    // the sum is computed on the device: it reads the native data
                    try (var sum = batch.sum()) {
                        assertEquals(1, sum.getShape().size());
                    }
                }, "the batch must not be released: the forward pass reads it");
            }
            buffer.close();
        }
    }

    @Test
    @DisplayName("The whole sample must be readable when the engine has no GPU")
    void shouldSampleAReadableBatchWhenTheEngineHasNoGpu() {
        assumeTrue(gpuCount() == 0, "GPU is available");

        // The whole path, with the manager of the sample created on the default device of
        // the engine: on a CPU-only engine that device is the CPU, which is the case that
        // used to break the training.
        try (var manager = NDManager.newBaseManager(Device.cpu())) {
            var buffer = new ExperienceReplayBuffer(BUFFER_CAPACITY, manager);
            fill(buffer, manager);

            try (var samples = buffer.sample(BATCH_SIZE)) {
                assertEquals(Device.cpu(), samples.states().getDevice());
                assertEquals(Device.cpu(), samples.nextStates().getDevice());
                assertDoesNotThrow(() -> {
                    var states = samples.states().toFloatArray();
                    assertEquals(BATCH_SIZE * 3 * 3, states.length);
                }, "the states must not be released: the forward pass reads them");
                assertDoesNotThrow(() -> {
                    var nextStates = samples.nextStates().toFloatArray();
                    assertEquals(BATCH_SIZE * 3 * 3, nextStates.length);
                }, "the next states must not be released: the forward pass reads them");
                assertDoesNotThrow(() -> {
                    var rewards = samples.rewards().toFloatArray();
                    assertEquals(BATCH_SIZE, rewards.length);
                }, "the rewards must not be released");
                assertDoesNotThrow(() -> {
                    var actions = samples.actions().toLongArray();
                    assertEquals(BATCH_SIZE, actions.length);
                }, "the actions must not be released");
            }
            buffer.close();
        }
    }

    private Experience[] fill(IReplayBuffer buffer, NDManager manager) {
        var experiences = new Experience[N_EXPERIENCES];
        for (int i = 0; i < N_EXPERIENCES; ++i) {
            experiences[i] = ExperienceFixture.createRandomExperience(manager, i);
            buffer.store(experiences[i]);
        }
        return experiences;
    }
}
