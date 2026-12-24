package br.com.guialves.rflr.algorithms;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Block;
import ai.djl.nn.ParameterList;
import ai.djl.training.loss.Loss;
import ai.djl.training.optimizer.Optimizer;
import br.com.guialves.rflr.algorithms.buffer.IReplayBuffer;
import br.com.guialves.rflr.algorithms.networks.IDeepQNetwork;
import br.com.guialves.rflr.algorithms.networks.INoisyNetwork;
import br.com.guialves.rflr.gymnasium4j.ActionSpaceType;
import br.com.guialves.rflr.gymnasium4j.IEnv;
import br.com.guialves.rflr.utils.dataviz.PlotTrackers;
import lombok.Cleanup;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;

import java.util.Arrays;
import java.util.Map;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.reset;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class AbstractAgentTest {

    private NDManager parent;
    private NDManager djl;
    private IEnv env;
    private ActionSpaceType actionSpaceType;
    private IDeepQNetwork onlineNet;
    private IDeepQNetwork targetNet;
    private Optimizer optimizer;
    private PlotTrackers plotTrackers;
    private Supplier<IDeepQNetwork> networkFactory;
    private TemporaryAgent agent;

    @BeforeEach
    void setUp() {
        parent = mock(NDManager.class);
        djl = NDManager.newBaseManager();
        env = mock(IEnv.class);
        actionSpaceType = mock(ActionSpaceType.class);
        onlineNet = mock(IDeepQNetwork.class);
        targetNet = mock(IDeepQNetwork.class);
        optimizer = mock(Optimizer.class);
        plotTrackers = mock(PlotTrackers.class);

        when(onlineNet.clone()).thenReturn(targetNet);
        when(env.actionSpaceType()).thenReturn(actionSpaceType);
        networkFactory = () -> onlineNet;
        // The constructor calls freeze(targetNet.getBlock()), and updateTargetNetworkAtN
        // calls copy(onlineNet.getBlock(), targetNet.getBlock()): both iterate over
        // Block.getParameters(). A plain mock returns null there, so give it an empty,
        // real ParameterList instead.
        var onlineBlock = mockBlock();
        var targetBlock = mockBlock();
        when(onlineNet.getBlock()).thenReturn(onlineBlock);
        when(targetNet.getBlock()).thenReturn(targetBlock);

        agent = newAgent(0.1f, 0.0f, 0.01f);
    }

    /** A Block mock whose parameter store is empty, so freeze/copy become no-ops. */
    private Block mockBlock() {
        var block = mock(Block.class);
        when(block.getParameters()).thenReturn(new ParameterList());
        return block;
    }

    @AfterEach
    void tearDown() {
        agent.close();
        djl.close();
    }

    private TemporaryAgent newAgent(float epsilon, float minEpsilon, float epsilonDecay) {
        return new TemporaryAgent(epsilon,
                5, // updateQTargetAtTimeN
                minEpsilon,
                epsilonDecay,
                0.99f, // gamma
                env, optimizer, parent, networkFactory, plotTrackers);
    }

    private static class TemporaryAgent extends AbstractAgent {
        TemporaryAgent(float epsilon,
                       int updateQTargetAtTimeN,
                       float minEpsilon,
                       float epsilonDecay,
                       float gamma,
                       IEnv env,
                       Optimizer optimizer,
                       NDManager parent,
                       Supplier<IDeepQNetwork> networkFactory,
                       PlotTrackers plotTrackers) {
            super(epsilon, updateQTargetAtTimeN, minEpsilon, epsilonDecay, gamma,
                    env, optimizer, parent, networkFactory, plotTrackers, false);
        }

        @Override
        protected float trainOnline(int batchSize, IReplayBuffer replayBuffer, Loss lossFunc, NDManager sub) {
            return 0f;
        }
    }

    @Test
    void constructorShouldInitializeDefaultsAndPrepareTargetNetwork() {
        assertFalse(agent.test(), "Agent should start outside evaluation mode");
        assertEquals(0, agent.episodes());
        verify(targetNet).eval();
        verify(parent).cap();
    }

    @Test
    void lastInfoShouldBeEmptyByDefault() {
        assertTrue(agent.lastInfo().isEmpty());
    }

    @Test
    void lastInfoShouldReturnTheLatestInfoWhenSet() {
        Map<Object, Object> info = Map.of("score", 42);
        agent.lastInfo = info; // protected field, same package
        assertSame(info, agent.lastInfo());
    }

    @Test
    void closeShouldCloseOnlineAndTargetNetworks() throws Exception {
        agent.close();
        verify(onlineNet).close();
        verify(targetNet).close();
    }

    @Test
    void reduceEpsilonShouldDecayAndClampAtMinEpsilon() {
        // Shared agent: minEpsilon = 0, epsilonDecay = 0.01.
        assertEquals(0.09f, agent.reduceEpsilon(0.1f), 1e-6f);
        assertEquals(0.0f, agent.reduceEpsilon(0.0f), 1e-6f);

        // This agent has minEpsilon = 0.01: it must clamp and never go below it.
        @Cleanup var clamping = newAgent(0.5f, 0.01f, 0.1f);
        assertEquals(0.01f, clamping.reduceEpsilon(0.05f), 1e-6f);
        assertEquals(0.01f, clamping.reduceEpsilon(0.0f), 1e-6f);
    }

    @Test
    void reduceEpsilonVectorizedShouldDecayPerStepAndClamp() {
        @Cleanup var vecAgent = newAgent(0.5f, 0.0f, 0.1f);
        assertEquals(0.2f, vecAgent.reduceEpsilon(0.5f, 3), 1e-6f);
        // 0.5 - 0.1 * 10 = -0.5 -> clamped to minEpsilon
        assertEquals(0.0f, vecAgent.reduceEpsilon(0.5f, 10), 1e-6f);
    }

    @Test
    void selectActionShouldReturnGreedyActionInTestMode() {
        agent.test = true; // protected field, same package
        NDArray state = djl.ones(new Shape(1, 4), DataType.FLOAT32);
        long greedyAction = 2L;

        ActionSpaceType.ActionResult expected = mock(ActionSpaceType.ActionResult.class);
        when(onlineNet.forwardLong(any(), any())).thenReturn(greedyAction);
        when(actionSpaceType.get(greedyAction)).thenReturn(expected);

        var action = agent.selectAction(state);

        assertSame(expected, action);
        verify(env, never()).actionSpaceSample();
    }

    @Test
    void selectActionShouldExploreWhenEpsilonIsOne() {
        @Cleanup var explorer = newAgent(1.0f, 0.0f, 0.0f);
        ActionSpaceType.ActionResult sampled = mock(ActionSpaceType.ActionResult.class);
        when(env.actionSpaceSample()).thenReturn(sampled);

        var action = explorer.selectAction(djl.ones(new Shape(1, 4), DataType.FLOAT32));

        assertSame(sampled, action);
        verify(onlineNet, never()).forwardLong(any(), any());
    }

    @Test
    void selectActionsShouldUseOneBatchedForwardPassInTestMode() {
        agent.test = true;
        var batch = djl.ones(new Shape(3, 4), DataType.FLOAT32);
        long[] greedyActions = {2L, 0L, 1L};

        var expected = mock(ActionSpaceType.ActionResult.class);
        when(onlineNet.forwardLongs(any(NDArray.class), any())).thenReturn(greedyActions);
        when(actionSpaceType.get(any(long[].class))).thenReturn(expected);

        var result = agent.selectActions(batch);

        assertSame(expected, result);
        verify(onlineNet).forwardLongs(any(NDArray.class), any());
    }

    @Test
    void selectActionsShouldMixRandomAndGreedyActionsWhenExploring() {
        // epsilon = 0.5 makes each environment independently random or greedy.
        // With many environments, neither extreme can happen by chance:
        // P(all greedy) = 0.5^64 and P(all random) = 0.5^64, both ~1e-19.
        @Cleanup var explorer = newAgent(0.5f, 0.0f, 0.0f);
        int nEnvs = 64;
        int nActions = 10_000;
        // All greedy actions are 0; a random draw equals 0 with probability
        // only 1/nActions, so "value == 0" identifies the greedy environments.
        var greedyActions = new long[nEnvs]; // all zeros
        when(onlineNet.forwardLongs(any(NDArray.class), any())).thenReturn(greedyActions);
        when(onlineNet.actions()).thenReturn(nActions);
        when(actionSpaceType.get(any(long[].class)))
                .thenReturn(mock(ActionSpaceType.ActionResult.class));

        explorer.selectActions(djl.ones(new Shape(nEnvs, 4), DataType.FLOAT32));

        var captor = ArgumentCaptor.forClass(long[].class);
        verify(actionSpaceType).get(captor.capture());
        var actions = captor.getValue();

        long greedyCount = Arrays.stream(actions).filter(a -> a == 0L).count();
        long randomCount = nEnvs - greedyCount;
        assertTrue(greedyCount > 0,
                "Expected at least one deterministic (greedy) environment, got %d of %d".formatted(greedyCount, nEnvs));
        assertTrue(randomCount > 0,
                "Expected at least one random environment, got %d of %d".formatted(randomCount, nEnvs));
    }

    @Test
    void selectActionsShouldResetNoiseOnNoisyNetwork() {
        var noisyNet = mock(INoisyNetwork.class);
        when(noisyNet.clone()).thenReturn(targetNet);
        @Cleanup var noisyAgent = new TemporaryAgent(0.1f, 5, 0.01f, 0.0f, 0.99f,
                env, optimizer, parent, () -> noisyNet, plotTrackers);
        noisyAgent.test = true;
        when(noisyNet.forwardLongs(any(NDArray.class), any())).thenReturn(new long[]{0L});
        when(actionSpaceType.get(any(long[].class)))
                .thenReturn(mock(ActionSpaceType.ActionResult.class));

        noisyAgent.selectActions(djl.ones(new Shape(2, 4), DataType.FLOAT32));

        verify(noisyNet).resetNoise();
    }

    @Test
    void updateTargetNetworkAtNShouldOnlyTouchBlocksEveryNFrames() {
        reset(onlineNet, targetNet);
        var onlineBlock = mockBlock();
        var targetBlock = mockBlock();
        when(onlineNet.getBlock()).thenReturn(onlineBlock);
        when(targetNet.getBlock()).thenReturn(targetBlock);

        agent.updateTargetNetworkAtN(1);
        agent.updateTargetNetworkAtN(4);
        verify(onlineNet, never()).getBlock();
        verify(targetNet, never()).getBlock();

        // copy() reads targetNet.getBlock() and freeze() reads it again: 2 calls per multiple.
        agent.updateTargetNetworkAtN(5);
        verify(onlineNet).getBlock();
        verify(targetNet, times(2)).getBlock();

        agent.updateTargetNetworkAtN(10);
        verify(onlineNet, times(2)).getBlock();
        verify(targetNet, times(4)).getBlock();
    }
}
