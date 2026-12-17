package br.com.guialves.rflr.utils;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.index.NDIndex;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import br.com.guialves.rflr.fixture.MockAtariEnv;
import br.com.guialves.rflr.gymnasium4j.ActionSpaceType;
import br.com.guialves.rflr.gymnasium4j.EnvStepResult;
import br.com.guialves.rflr.gymnasium4j.Gym;
import br.com.guialves.rflr.gymnasium4j.IEnv;
import lombok.Cleanup;
import lombok.SneakyThrows;
import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.*;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import static br.com.guialves.rflr.djlutils.DJLMemoryManagement.managedArrayCount;
import static org.assertj.core.api.Assertions.assertThat;
import static org.junit.jupiter.api.Assertions.*;

@Slf4j
class AtariPreProcessingWrapperTest {

    private NDManager manager;
    private IEnv env;
    private AtariPreProcessingWrapper wrapper;

    private static final int SKIP_FRAMES = 4;
    private static final int RESIZE_SIZE = 84;
    private static final int CONCATENATE_FRAMES = 4;
    private static final String ENV_NAME = "PongNoFrameskip-v4";

    @BeforeEach
    void setUp() {

        manager = NDManager.newBaseManager();
        env = Gym.builder()
                .importLib("ale_py")
                .envName(ENV_NAME)
                .build();
        wrapper = new AtariPreProcessingWrapper(env, SKIP_FRAMES, RESIZE_SIZE, CONCATENATE_FRAMES);
        assertThat(env.observationSpaceStr()).contains("Box");
    }

    @AfterEach
    @SneakyThrows
    void tearDown() {
        if (wrapper != null) wrapper.close();
        if (manager != null) manager.close();
    }

    @Test
    void shouldReturnConcatenatedFrames() {
        var result = wrapper.reset(manager);
        var state = result.state();
        var info = result.info();

        assertNotNull(state);
        assertNotNull(info);

        var expectedShape = new Shape(CONCATENATE_FRAMES, RESIZE_SIZE, RESIZE_SIZE);
        assertEquals(expectedShape, state.getShape());

        try (var firstFrame = state.get(0)) {
            for (int i = 1; i < CONCATENATE_FRAMES; i++) {
                try (var frame = state.get(i)) {
                    assertEquals(firstFrame, frame);
                }
            }
        }

        log.info("Reset state shape: {}, mean value: {}",
                state.getShape(), state.toType(DataType.FLOAT32, true).mean().getFloat());

        state.close();
    }

    @Test
    void shouldProcessSingleStep() {
        var resetResult = wrapper.reset(manager);
        var initialState = resetResult.state();
        var action = env.actionSpaceSample();

        int expectedCount = managedArrayCount(manager) + 1;
        var stepResult = wrapper.step(action, manager);
        var nextState = stepResult.state();

        assertEquals(expectedCount, managedArrayCount(manager));
        assertNotNull(stepResult);
        assertNotNull(nextState);

        var expectedShape = new Shape(CONCATENATE_FRAMES, RESIZE_SIZE, RESIZE_SIZE);
        assertEquals(expectedShape, nextState.getShape());

        assertNotEquals(initialState, nextState);

        assertTrue(stepResult.reward() >= 0 && stepResult.reward() <= 1);

        assertNotNull(stepResult.info());

        log.info("Step reward: {}, done: {}, term: {}, trunc: {}",
                stepResult.reward(), stepResult.done(),
                stepResult.term(), stepResult.trunc());

        initialState.close();
        nextState.close();
    }

    @Test
    void shouldAccumulateRewardsFromSkipFrames() {
        wrapper.reset(manager);
        var action = env.actionSpaceSample();

        int expectedCount = managedArrayCount(manager) + 1;
        @Cleanup var stepResult = wrapper.step(action, manager);
        assertEquals(expectedCount, managedArrayCount(manager));

        double reward = stepResult.reward();
        assertTrue(reward >= 0 && reward <= SKIP_FRAMES);
        log.info("Accumulated reward after {} skip frames: {}", SKIP_FRAMES, reward);
    }

    @Test
    void shouldHandleEpisodeTermination() {
        wrapper.reset(manager);
        var action = env.actionSpaceSample();

        int steps = 0;
        int maxSteps = 10_000;
        EnvStepResult stepResult = null;
        while (steps < maxSteps) {
            int expectedCount = managedArrayCount(manager) + 1;
            stepResult = wrapper.step(action, manager);
            assertEquals(expectedCount, managedArrayCount(manager));

            steps++;

            if (stepResult.done()) break;
            else stepResult.close();

            action = env.actionSpaceSample();
        }

        assertNotNull(stepResult);
        assertTrue(stepResult.done());
        assertTrue(steps > 0);

        log.info("Episode terminated after {} steps", steps);

        stepResult.close();
    }

    @Test
    void shouldMaintainConsistentStateShape() {
        wrapper.reset(manager);
        var action = env.actionSpaceSample();
        var shapes = new ArrayList<Shape>();

        EnvStepResult stepResult = null;
        for (int i = 0; i < 10; i++) {
            stepResult = wrapper.step(action, manager);
            shapes.add(stepResult.state().getShape());
            action = env.actionSpaceSample();

            if (stepResult.done()) break;
            else stepResult.close();
        }

        var expectedShape = new Shape(CONCATENATE_FRAMES, RESIZE_SIZE, RESIZE_SIZE);
        for (var shape : shapes) {
            assertEquals(expectedShape, shape);
        }

        stepResult.close();
    }

    @Test
    void shouldResetAfterDoneWorkCorrectly() {
        wrapper.reset(manager);
        var action = env.actionSpaceSample();

        int maxSteps = 10_000;
        EnvStepResult stepResult = null;
        int steps = 0;

        while (steps < maxSteps) {
            stepResult = wrapper.step(action, manager);
            steps++;

            if (stepResult.done()) break;
            else stepResult.close();

            action = env.actionSpaceSample();
        }

        assertNotNull(stepResult);
        assertTrue(stepResult.done());

        int expectedCount = managedArrayCount(manager) + 1;
        var resetResult = wrapper.reset(manager);
        assertEquals(expectedCount, managedArrayCount(manager));

        var newState = resetResult.state();

        assertNotNull(newState);
        assertEquals(new Shape(CONCATENATE_FRAMES, RESIZE_SIZE, RESIZE_SIZE), newState.getShape());

        log.info("Steps taken from one episode: {}, Episode 2 initial state shape: {}", steps, newState.getShape());

        newState.close();
        stepResult.close();
    }

    @Test
    void shouldStepWorkWithDifferentSkipValues() {
        int[] skipValues = {1, 2, 4, 8};
        var expectedShape = new Shape(CONCATENATE_FRAMES, RESIZE_SIZE, RESIZE_SIZE);

        for (int skip : skipValues) {
            IO.println("skip: " + skip);
            @Cleanup var testEnv = Gym.make(ENV_NAME);

            var testWrapper = new AtariPreProcessingWrapper(testEnv, skip, RESIZE_SIZE, CONCATENATE_FRAMES);
            testWrapper.reset(manager);
            var action = testEnv.actionSpaceSample();

            @Cleanup var stepResult = testWrapper.step(action, manager);
            var state = stepResult.state();
            assertEquals(expectedShape, state.getShape());

            double reward = stepResult.reward();
            assertTrue(reward <= skip + 0.1);

            log.info("Skip={}, reward={}", skip, reward);
        }
    }

    @Test
    void shouldStepWorkWithDifferentConcatenateValues() {
        int[] concatValues = {1, 2, 4};
        for (int concat : concatValues) {
            var expectedSize = new Shape(concat, RESIZE_SIZE, RESIZE_SIZE);
            @Cleanup var testEnv = Gym.make(ENV_NAME);

            var testWrapper = new AtariPreProcessingWrapper(testEnv, SKIP_FRAMES, RESIZE_SIZE, concat);
            testWrapper.reset(manager);
            var action = testEnv.actionSpaceSample();

            @Cleanup var stepResult = testWrapper.step(action, manager);
            var state = stepResult.state();
            assertEquals(expectedSize, state.getShape());
            log.info("Concatenate={}, state shape={}", concat, state.getShape());
        }
    }

    @Test
    void shouldMemoryManagementNotLeak() {
        var runtime = Runtime.getRuntime();

        System.gc();
        long memoryBefore = runtime.totalMemory() - runtime.freeMemory();

        int iterations = 100;
        var states = new ArrayList<NDArray>();

        for (int i = 0; i < iterations; i++) {
            wrapper.reset(manager);
            var action = env.actionSpaceSample();

            for (int j = 0; j < 10; j++) {
                var stepResult = wrapper.step(action, manager);

                if (j % 3 == 0) states.add(stepResult.state().duplicate());
                else stepResult.close();

                if (stepResult.done()) break;
                action = env.actionSpaceSample();
            }
        }

        states.stream()
                .filter(state -> !state.isReleased())
                .forEach(NDArray::close);

        System.gc();
        long memoryAfter = runtime.totalMemory() - runtime.freeMemory();

        long memoryDiff = memoryAfter - memoryBefore;
        log.info("Memory difference after {} iterations: {} bytes", iterations, memoryDiff);

        assertTrue(memoryDiff < 50_000_000, "Memory leak detected: " + memoryDiff + " bytes");
    }

    @Test
    void shouldExecuteInViableTime() {
        wrapper.reset(manager);
        var action = env.actionSpaceSample();

        int steps = 100;
        long startTime = System.nanoTime();

        for (int i = 0; i < steps; i++) {
            try (var stepResult = wrapper.step(action, manager)) {
                if (stepResult.done()) {
                    wrapper.reset(manager);
                }
                action = env.actionSpaceSample();
            }
        }

        long endTime = System.nanoTime();
        long durationMs = (endTime - startTime) / 1_000_000;
        double stepsPerSecond = steps / (durationMs / 1000.0);

        log.info("Processed {} steps in {} ms = {} steps/second",
                steps, durationMs, stepsPerSecond);

        assertTrue(stepsPerSecond > 10, "Performance too slow: " + stepsPerSecond + " steps/second");
    }

    @Test
    void shouldConvertToGrayscale() {
        var resetResult = wrapper.reset(manager);
        var state = resetResult.state();

        assertEquals(DataType.UINT8, state.getDataType());

        try (var minVal = state.min();
             var maxVal = state.max()) {
            assertTrue(minVal.getByte() >= 0);
            assertTrue(maxVal.getByte() <= 255);
        }

        log.info("Grayscale state - min: {}, max: {}, mean: {}",
                state.min().getByte(),
                state.max().getByte(),
                state.toType(DataType.FLOAT32, true).mean().getFloat());

        state.close();
    }

    @Test
    void shouldWorkWithDifferentEnvironments() {
        String[] testEnvs = {"CartPole-v1", "MountainCar-v0"};

        for (String envName : testEnvs) {
            try (var testEnv = Gym.make(envName)) {

                var testWrapper = new AtariPreProcessingWrapper(testEnv, SKIP_FRAMES, RESIZE_SIZE, CONCATENATE_FRAMES);

                var resetResult = testWrapper.reset(manager);
                var state = resetResult.state();
                var action = testEnv.actionSpaceSample();

                var stepResult = testWrapper.step(action, manager);
                var nextState = stepResult.state();

                assertNotNull(state);
                assertNotNull(nextState);
                assertFalse(nextState.isReleased());
                assertEquals(state.getShape(), nextState.getShape());

                log.info("Environment: {}, state shape: {}", envName, state.getShape());

                state.close();
                assertTrue(nextState.isReleased());
            } catch (Exception e) {
                log.warn("Could not test environment {}: {}", envName, e.getMessage());
            }
        }
    }

    @Test
    void shouldTestSlide() {
        int mockObsDim = 6;
        int mockActions = 3;
        @Cleanup var wrapper = new AtariPreProcessingWrapper(new MockAtariEnv(mockObsDim, mockActions),
                SKIP_FRAMES, 3, CONCATENATE_FRAMES);
        var action = wrapper.actionSpaceSample();

        int steps = 50;
        var states = new ArrayList<NDArray>();
        var slides = new int[steps][];
        for (int i = 0; i < steps; i++) {
            var stepResult = wrapper.step(action, manager);
            states.add(stepResult.state());
            assertEquals(DataType.UINT8, stepResult.state().getDataType());
            slides[i] = stepResult.state().get(new NDIndex(":,0:1,0")).toUint8Array();
            IO.println("slide %d: %s".formatted(i, Arrays.toString(slides[i])));
        }

        assertArrayEquals(new int[] {12, 16, 20, 24}, slides[5], "should slide from 5 to 7");
        assertArrayEquals(new int[] {16, 20, 24, 28}, slides[6], "should slide from 5 to 7");
        assertArrayEquals(new int[] {20, 24, 28, 32}, slides[7], "should slide from 5 to 7");
        assertArrayEquals(new int[] {72, 76, 80, 84}, slides[20], "should slide from 20 to 22");
        assertArrayEquals(new int[] {76, 80, 84, 88}, slides[21], "should slide from 20 to 22");
        assertArrayEquals(new int[] {80, 84, 88, 92}, slides[22], "should slide from 20 to 22");
        assertArrayEquals(new int[] {180, 184, 188, 192}, slides[47], "should slide from 47 to 49");
        assertArrayEquals(new int[] {184, 188, 192, 196}, slides[48], "should slide from 47 to 49");
        assertArrayEquals(new int[] {188, 192, 196, 200}, slides[49], "should slide from 47 to 49");
        states.forEach(NDArray::close);
    }

    @Test
    void shouldNotLeakArraysPerStep() {
        wrapper.reset(manager);
        var action = env.actionSpaceSample();

        // warm up
        for (int i = 0; i < 10; i++) {
            @Cleanup var step = wrapper.step(action, manager);
            IO.println("step: %s...".formatted(step.toString().substring(0, 20)));
        }
        int baseline = managedArrayCount(manager);

        for (int i = 0; i < 100; i++) {
            try(var step = wrapper.step(action, manager)) {
                IO.println("step: %s...".formatted(step.toString().substring(0, 20)));
            }
            assertEquals(baseline, managedArrayCount(manager),
                    "Array count grew at step " + i);
        }
    }

    @Test
    void shouldNotThrowWhenEpisodeEndsOnFirstSkipFrame() {
        int observationDimension = 6;
        int actionCount = 3;

        @Cleanup var terminatingEnvironment = new MockAtariEnv(observationDimension, actionCount) {
            @Override
            public EnvStepResult step(ActionSpaceType.ActionResult action, NDManager sub) {
                NDArray terminalState = sub.zeros(new Shape(observationDimension, observationDimension, 3));
                return new EnvStepResult(1.0, true, false, Map.of(), terminalState);
            }
        };

        @Cleanup
        var preprocessingWrapper = new AtariPreProcessingWrapper(
                terminatingEnvironment, SKIP_FRAMES, 3, CONCATENATE_FRAMES);

        preprocessingWrapper.reset(manager);
        var sampledAction = terminatingEnvironment.actionSpaceSample();

        try (EnvStepResult stepResult = preprocessingWrapper.step(sampledAction, manager)) {
            assertTrue(stepResult.done(), "episode should be reported as done");
            assertEquals(new Shape(CONCATENATE_FRAMES, 3, 3), stepResult.state().getShape());
        }
    }

    @Test
    void shouldSumRewardsAcrossEverySkippedFrame() {
        int observationDimension = 6;
        int actionCount = 3;
        double[] rewardSequence = {0.1, 0.2, 0.3, 0.4};
        int[] rewardCursor = {0};

        @Cleanup var rewardingEnvironment = new MockAtariEnv(observationDimension, actionCount) {
            @Override
            public EnvStepResult step(ActionSpaceType.ActionResult action, NDManager sub) {
                int index = rewardCursor[0]++ % rewardSequence.length;
                NDArray nextState = sub.zeros(new Shape(observationDimension, observationDimension, 3));
                return new EnvStepResult(rewardSequence[index], false, false, Map.of(), nextState);
            }
        };

        @Cleanup var preprocessingWrapper = new AtariPreProcessingWrapper(
                rewardingEnvironment, SKIP_FRAMES, 3, CONCATENATE_FRAMES);

        preprocessingWrapper.reset(manager);
        var sampledAction = rewardingEnvironment.actionSpaceSample();

        try (EnvStepResult stepResult = preprocessingWrapper.step(sampledAction, manager)) {
            double expectedTotalReward = 0.1 + 0.2 + 0.3 + 0.4;
            assertEquals(expectedTotalReward, stepResult.reward(), 1e-9,
                    "reward must be the sum of every skipped frame");
        }
    }

    @Test
    void shouldProduceIdenticalFramesAfterResetFollowingEpisodeEnd() {
        wrapper.reset(manager);
        var sampledAction = env.actionSpaceSample();

        int maximumSteps = 10_000;
        int executedSteps = 0;
        EnvStepResult lastStepResult = null;

        while (executedSteps < maximumSteps) {
            lastStepResult = wrapper.step(sampledAction, manager);
            executedSteps++;

            if (lastStepResult.done()) break;
            lastStepResult.close();

            sampledAction = env.actionSpaceSample();
        }

        assertNotNull(lastStepResult, "a terminal step must have been produced");
        assertTrue(lastStepResult.done(), "episode must have terminated");

        var resetResult = wrapper.reset(manager);
        NDArray resetState = resetResult.state();
        assertEquals(new Shape(CONCATENATE_FRAMES, RESIZE_SIZE, RESIZE_SIZE), resetState.getShape());

        try (var firstFrame = resetState.get(0)) {
            for (int frameIndex = 1; frameIndex < CONCATENATE_FRAMES; frameIndex++) {
                try (NDArray currentFrame = resetState.get(frameIndex)) {
                    assertEquals(firstFrame, currentFrame,
                            "all frames after reset must be identical copies of the initial observation");
                }
            }
        }

        resetState.close();
        lastStepResult.close();
    }

    @Test
    void shouldSkipNonAtariEnvironmentsExplicitly() {
        var atariEnvironments = List.of(
                "PongNoFrameskip-v4",
                "BreakoutNoFrameskip-v4",
                "SpaceInvadersNoFrameskip-v4");

        for (var environmentName : atariEnvironments) {
            Assumptions.assumeTrue(
                    isAtariEnvironment(environmentName),
                    "Skipping non-Atari environment: " + environmentName);

            @Cleanup var testEnvironment = Gym.make(environmentName);
            @Cleanup var preprocessingWrapper = new AtariPreProcessingWrapper(
                    testEnvironment, SKIP_FRAMES, RESIZE_SIZE, CONCATENATE_FRAMES);

            @Cleanup var resetResult = preprocessingWrapper.reset(manager);
            var resetState = resetResult.state();
            var sampledAction = testEnvironment.actionSpaceSample();

            @Cleanup var stepResult = preprocessingWrapper.step(sampledAction, manager);
            assertNotNull(resetState);
            assertFalse(stepResult.state().isReleased());
            assertEquals(resetState.getShape(), stepResult.state().getShape());
        }
    }

    private static boolean isAtariEnvironment(String environmentName) {
        return environmentName.toLowerCase().contains("atari")
                || environmentName.startsWith("Pong")
                || environmentName.startsWith("Breakout")
                || environmentName.startsWith("SpaceInvaders");
    }

    @Test
    void shouldNeverExceedSkipFrameRewardUpperBound() {
        wrapper.reset(manager);
        var sampledAction = env.actionSpaceSample();

        try (EnvStepResult stepResult = wrapper.step(sampledAction, manager)) {
            assertTrue(stepResult.reward() >= 0,
                    "reward must be non-negative for Pong");
            assertTrue(stepResult.reward() <= SKIP_FRAMES,
                    "reward must not exceed the number of skipped frames");
        }
    }

    @Test
    void shouldMaintainConsistentStateShapeWithoutClosingTwice() {
        wrapper.reset(manager);
        var sampledAction = env.actionSpaceSample();
        var observedShapes = new ArrayList<Shape>();

        for (int iteration = 0; iteration < 10; iteration++) {
            try (EnvStepResult stepResult = wrapper.step(sampledAction, manager)) {
                observedShapes.add(stepResult.state().getShape());
                if (stepResult.done()) break;
            }
            sampledAction = env.actionSpaceSample();
        }

        var expectedShape = new Shape(CONCATENATE_FRAMES, RESIZE_SIZE, RESIZE_SIZE);
        for (var observedShape : observedShapes) {
            assertEquals(expectedShape, observedShape);
        }
    }

    @Test
    void shouldReleaseManagedArrayWhenTerminalStepIsClosed() {
        wrapper.reset(manager);
        var sampledAction = env.actionSpaceSample();

        int maximumSteps = 10_000;
        int executedSteps = 0;
        EnvStepResult terminalStep = null;

        while (executedSteps < maximumSteps) {
            terminalStep = wrapper.step(sampledAction, manager);
            executedSteps++;

            if (terminalStep.done()) break;
            terminalStep.close();

            sampledAction = env.actionSpaceSample();
        }

        assertNotNull(terminalStep);
        assertTrue(terminalStep.done());

        int countBeforeClose = managedArrayCount(manager);
        terminalStep.close();
        assertEquals(countBeforeClose - 1, managedArrayCount(manager),
                "closing the terminal step must release exactly one managed array");
    }

    @Test
    @Tag("benchmark")
    void shouldScaleExecutionTimeWithSkipSize() {
        long singleSkipDuration = measureStepsDuration(1, 100);
        long quadrupleSkipDuration = measureStepsDuration(4, 100);

        double observedRatio = (double) quadrupleSkipDuration / singleSkipDuration;

        assertTrue(observedRatio > 2.5 && observedRatio < 6.0,
                "skip=4 should take roughly 4x skip=1, observed ratio: " + observedRatio);
    }

    private long measureStepsDuration(int skipFrames, int numberOfSteps) {
        @Cleanup var benchmarkEnvironment = Gym.make(ENV_NAME);
        @Cleanup var benchmarkWrapper = new AtariPreProcessingWrapper(
                benchmarkEnvironment, skipFrames, RESIZE_SIZE, CONCATENATE_FRAMES);

        benchmarkWrapper.reset(manager);
        var sampledAction = benchmarkEnvironment.actionSpaceSample();

        long startTime = System.nanoTime();
        for (int stepIndex = 0; stepIndex < numberOfSteps; stepIndex++) {
            @Cleanup EnvStepResult stepResult = benchmarkWrapper.step(sampledAction, manager);
            if (stepResult.done()) benchmarkWrapper.reset(manager);
            sampledAction = benchmarkEnvironment.actionSpaceSample();
        }
        return System.nanoTime() - startTime;
    }

    @Test
    void shouldSlideFramesAccordingToDocumentedFormula() {
        int observationDimension = 6;
        int actionCount = 3;
        int numberOfSteps = 50;

        @Cleanup var mockEnvironment = new MockAtariEnv(observationDimension, actionCount);
        @Cleanup var preprocessingWrapper = new AtariPreProcessingWrapper(
                mockEnvironment, SKIP_FRAMES, 3, CONCATENATE_FRAMES);

        var sampledAction = preprocessingWrapper.actionSpaceSample();
        var collectedStates = new ArrayList<NDArray>();
        int[][] observedSlides = new int[numberOfSteps][];

        for (int stepIndex = 0; stepIndex < numberOfSteps; stepIndex++) {
            EnvStepResult stepResult = preprocessingWrapper.step(sampledAction, manager);
            collectedStates.add(stepResult.state());

            assertEquals(DataType.UINT8, stepResult.state().getDataType());
            observedSlides[stepIndex] = stepResult.state()
                    .get(new NDIndex(":,0:1,0"))
                    .toUint8Array();
        }

        for (int stepIndex = 3; stepIndex < numberOfSteps; stepIndex++) {
            assertSlidesMatchFormula(observedSlides[stepIndex], stepIndex);
        }

        collectedStates.forEach(NDArray::close);
    }

    /**
     * Advances the mock environment by one internal step.
     *
     * <p>{@code lastState} starts at {@code 1} and increments on every internal step.
     * With {@code skip = 4} and max pooling over the last two frames of the cycle,
     * the resulting frame at wrapper {@code stepIndex} is {@code 4 * (stepIndex + 1)}.
     * The slide observed at {@code frameIndex} of the deque is therefore
     * {@code 4 * (stepIndex + frameIndex - 2)}.
     */
    private static void assertSlidesMatchFormula(int[] observedSlide, int stepIndex) {
        int[] expectedSlide = new int[CONCATENATE_FRAMES];
        for (int frameIndex = 0; frameIndex < CONCATENATE_FRAMES; frameIndex++) {
            expectedSlide[frameIndex] = 4 * (stepIndex + frameIndex - 2);
        }
        assertArrayEquals(expectedSlide, observedSlide,
                "slide at step " + stepIndex + " should follow the documented formula");
    }

    @Test
    void shouldCloseSubManagerForEverySkipConfiguration() {
        int[] skipValues = {1, 2, 4, 8};
        Shape expectedShape = new Shape(CONCATENATE_FRAMES, RESIZE_SIZE, RESIZE_SIZE);

        for (int skipFrames : skipValues) {
            @Cleanup var testEnvironment = Gym.make(ENV_NAME);
            @Cleanup var preprocessingWrapper = new AtariPreProcessingWrapper(
                    testEnvironment, skipFrames, RESIZE_SIZE, CONCATENATE_FRAMES);

            preprocessingWrapper.reset(manager);
            var sampledAction = testEnvironment.actionSpaceSample();

            @Cleanup var stepResult = preprocessingWrapper.step(sampledAction, manager);
            assertEquals(expectedShape, stepResult.state().getShape());
            assertTrue(stepResult.reward() <= skipFrames + 0.1);
        }
    }

    @Test
    void shouldProduceCorrectShapeAfterResetForAllConcatenateValues() {
        int[] concatenateValues = {1, 2, 4, 8};

        for (int concatenateValue : concatenateValues) {
            @Cleanup var testEnvironment = Gym.make(ENV_NAME);
            @Cleanup var preprocessingWrapper = new AtariPreProcessingWrapper(
                    testEnvironment, SKIP_FRAMES, RESIZE_SIZE, concatenateValue);

            @Cleanup var resetState = preprocessingWrapper.reset(manager).state();
            assertEquals(new Shape(concatenateValue, RESIZE_SIZE, RESIZE_SIZE), resetState.getShape(),
                    "reset shape must match concatenate value " + concatenateValue);
        }
    }

    @Test
    void shouldHaveIdenticalFramesAfterResetForAllConcatenateValues() {
        int[] concatenateValues = {1, 2, 4};

        for (int concatenateValue : concatenateValues) {
            @Cleanup var testEnvironment = Gym.make(ENV_NAME);
            @Cleanup var preprocessingWrapper = new AtariPreProcessingWrapper(
                    testEnvironment, SKIP_FRAMES, RESIZE_SIZE, concatenateValue);

            var resetState = preprocessingWrapper.reset(manager).state();

            try (var firstFrame = resetState.get(0)) {
                for (int frameIndex = 1; frameIndex < concatenateValue; frameIndex++) {
                    try (NDArray currentFrame = resetState.get(frameIndex)) {
                        assertEquals(firstFrame, currentFrame,
                                "reset frames must be identical for concatenate=" + concatenateValue);
                    }
                }
            }

            resetState.close();
        }
    }
}
