package br.com.guialves.rflr.algorithms.rainbowdqn;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.training.optimizer.Optimizer;
import br.com.guialves.rflr.algorithms.networks.IDeepQNetwork;
import br.com.guialves.rflr.algorithms.networks.INoisyNetwork;
import br.com.guialves.rflr.gymnasium4j.ActionSpaceType;
import br.com.guialves.rflr.gymnasium4j.IEnv;
import br.com.guialves.rflr.utils.dataviz.PlotTrackers;
import lombok.Cleanup;
import lombok.ToString;

import java.util.function.Supplier;

import static br.com.guialves.rflr.djlutils.DJLUtils.AXIS_1;

/**
 * A Rainbow DQN agent for native (Python-free) environments.
 *
 * <p>The agent behaves exactly like {@link AgentRainbowDQN}, but the greedy
 * action is returned as a <b>native</b> action result instead of one backed by
 * a CPython {@code PyObject}. That keeps the whole CARLA pipeline free of the
 * Python interpreter: the environment, the action encoding and the replay
 * buffer never touch Python.</p>
 *
 * <p>The exploration action still comes from
 * {@code IEnv#actionSpaceSample()}, so the environment stays in charge of the
 * action space.</p>
 */
@ToString(callSuper = true)
public class CarlaAgentRainbowDQN extends AgentRainbowDQN {

    public CarlaAgentRainbowDQN(float epsilon,
                                int updateQTargetAtTimeN,
                                float minEpsilon,
                                float epsilonDecay,
                                float gamma,
                                float beta,
                                IEnv env,
                                Optimizer optimizer,
                                NDManager parent,
                                Supplier<IDeepQNetwork> networkFactory,
                                PlotTrackers plotTrackers,
                                boolean debugMemoryLeak) {
        super(epsilon, updateQTargetAtTimeN, minEpsilon, epsilonDecay, gamma, beta, env, optimizer, parent, networkFactory, plotTrackers, debugMemoryLeak);
    }

    @Override
    public ActionSpaceType.ActionResult selectAction(NDArray state) {
        if (onlineNet instanceof INoisyNetwork noisyNetwork) {
            noisyNetwork.resetNoise();
        }

        @Cleanup var oneBatchState = state.expandDims(0);
        long action = onlineNet.forwardLong(oneBatchState,
                qValue -> qValue.stopGradient().argMax(AXIS_1));
        return ActionSpaceType.ActionResult.nativeResult(
                ActionSpaceType.DISCRETE,
                action
        );
    }
}
