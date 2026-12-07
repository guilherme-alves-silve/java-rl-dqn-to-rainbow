package br.com.guialves.rflr.execs.carla;

import ai.djl.ndarray.NDManager;
import ai.djl.training.loss.Loss;
import ai.djl.training.optimizer.Optimizer;
import br.com.guialves.rflr.algorithms.IAgent;
import br.com.guialves.rflr.algorithms.buffer.IReplayBuffer;
import br.com.guialves.rflr.algorithms.buffer.NStepPrioritizedReplayBuffer;
import br.com.guialves.rflr.algorithms.buffer.carla.CarlaStateSpec;
import br.com.guialves.rflr.algorithms.c51dqn.CategoricalNLLPERLoss;
import br.com.guialves.rflr.algorithms.networks.IDeepQNetwork;
import br.com.guialves.rflr.algorithms.networks.carla.CarlaRainbowQNetwork;
import br.com.guialves.rflr.algorithms.networks.distributional.CategoricalBellmanProjection;
import br.com.guialves.rflr.algorithms.networks.layers.DuelingType;
import br.com.guialves.rflr.algorithms.rainbowdqn.CarlaAgentRainbowDQN;
import br.com.guialves.rflr.djlutils.DJLMemoryManagement;
import br.com.guialves.rflr.execs.RLConfig;
import br.com.guialves.rflr.execs.RLRunOptions;
import br.com.guialves.rflr.execs.RLRunner;
import br.com.guialves.rflr.gymnasium4j.IEnv;
import br.com.guialves.rflr.utils.dataviz.PlotTrackers;
import lombok.Cleanup;

import java.util.List;
import java.util.function.Supplier;

import static br.com.guialves.rflr.execs.MainUtils.parseArgs;
import static br.com.guialves.rflr.utils.PropUtils.*;
import static java.lang.System.getProperty;

/**
 * Trains a Rainbow DQN agent on the CARLA driving task.
 *
 * <p>The agent observes the world through three modalities (camera, lidar and
 * proprioception) and acts with a discrete set of nine steering/throttle
 * commands, exactly as in the reference implementation of <i>Modern Computer
 * Vision with PyTorch</i>, chapter 14.</p>
 *
 * <p>The environment is native: it talks to the CARLA server through the
 * JavaCPP bindings and needs no Python interpreter.</p>
 *
 * <p>The run is configured through the system properties, for instance:</p>
 * <pre>{@code
 * mvn -o exec:java -Dexec.mainClass=br.com.guialves.rflr.execs.carla.CarlaRainbowDQNMain \
 *     -Dagent.framesLimit=20000 -Dagent.batchSize=64 -Dcarla.host=localhost -Dcarla.port=2000
 * }</pre>
 */
public class CarlaRainbowDQNMain {

    public static void main() {
        run();
    }

    public static void main(String[] args) {
        var opts = parseArgs(args, CarlaRainbowDQNMain.class.getSimpleName());
        run(opts);
    }

    /**
     * Runs the training with the default options.
     *
     * @return the memory manager nodes of the run
     */
    public static List<DJLMemoryManagement.ManagerNode> run() {
        return run(RLRunOptions.defaults());
    }

    /**
     * Runs the training.
     *
     * @param opts the options of the run, e.g. the model prefix to load
     * @return the memory manager nodes of the run
     */
    public static List<DJLMemoryManagement.ManagerNode> run(RLRunOptions opts) {
        var envConfig = buildEnvConfig();
        var spec = envConfig.stateSpec();

        var builder = RLConfig.builder()
                .envName("CarlaEnv")
                .runnerClass(CarlaRainbowDQNMain.class.getSimpleName())
                .algorithmName("carla_rainbow_dqn")
                .observations(spec.totalSize())
                .actions(CarlaActionConverter.ACTION_COUNT)
                .alpha(0.2f)
                .beta(0.6f)
                .learningRate(0.0005f)
                .maxEpsilon(1.0f)
                .minEpsilon(0.01f)
                .discountFactor(0.99f)
                .updateQTargetAtTimeN(1000)
                .batchSize(getIntProp("agent.batchSize", "64"))
                .nStep(3)
                .atoms(51)
                .vMin(-110.0f)
                .vMax(+110.0f)
                .duelingType(DuelingType.valueOf(getProperty("agent.duelingType", "MEAN")))
                // 2 million frames, similar to the Atari training
                .framesLimit(getIntProp("agent.framesLimit", "2000000"))
                .bufferCapacity(getIntProp("agent.bufferCapacity", "1000000"))
                .saveModel(getBoolProp("agent.saveModel", "true"))
                .debugMemoryLeak(getBoolProp("agent.debugMemoryLeak", "false"))
                .renderRun(getBoolProp("agent.renderRun", "false"))
                .runMaxTries(getIntProp("agent.maxTries", "1"));

        if (opts.loadModelPrefix() != null) {
            builder = builder.loadModelPrefix(opts.loadModelPrefix());
        }
        var config = builder.build();

        @Cleanup var env = new CarlaEnv(envConfig);
        return RLRunner.run(config, new RLRunner.AgentFactory() {
            @Override
            public IAgent create(IEnv env, Optimizer optimizer, PlotTrackers plotTrackers, NDManager parent) {
                return buildRainbowDQN(config, spec, env, optimizer, plotTrackers, parent);
            }

            @Override
            public Loss lossFunc() {
                return CategoricalNLLPERLoss.noneReduction();
            }

            @Override
            public IReplayBuffer replayBuffer(RLConfig config, NDManager manager) {
                return new NStepPrioritizedReplayBuffer(
                        config.bufferCapacity(),
                        config.nStep(),
                        config.discountFactor(),
                        config.alpha(),
                        manager
                );
            }
        }, env);
    }

    private static IAgent buildRainbowDQN(RLConfig config,
                                          CarlaStateSpec spec,
                                          IEnv env,
                                          Optimizer optimizer,
                                          PlotTrackers plotTrackers,
                                          NDManager parent) {
        boolean loadModel = config.loadModelPrefix() != null;

        Supplier<IDeepQNetwork> networkFactory = loadModel
                ? () -> new CarlaRainbowQNetwork(
                    config.actions(),
                    spec,
                    new CategoricalBellmanProjection(
                        config.atoms(), config.vMin(), config.vMax()),
                    config.path(),
                    config.loadModelPrefix(),
                    parent,
                    config.duelingType())
                : () -> new CarlaRainbowQNetwork(
                    config.actions(),
                    config.atoms(),
                    config.vMin(),
                    config.vMax(),
                    spec,
                    parent,
                    config.duelingType());
        return new CarlaAgentRainbowDQN(
                config.maxEpsilon(),
                config.updateQTargetAtTimeN(),
                config.minEpsilon(),
                config.epsilonDecay(),
                config.discountFactor(),
                config.beta(),
                env,
                optimizer,
                parent,
                networkFactory,
                plotTrackers,
                config.debugMemoryLeak()
        );
    }

    /**
     * Builds the configuration of the environment from the system properties.
     *
     * @return the configuration of the environment
     */
    static CarlaEnvConfig buildEnvConfig() {
        var config = CarlaEnvConfig.defaults();
        return new CarlaEnvConfig(
                getProperty("carla.host", config.host()),
                getIntProp("carla.port", String.valueOf(config.port())),
                getProperty("carla.map", config.mapName()),
                getProperty("carla.vehicle", config.vehicleBlueprint()),
                getIntProp("carla.imageWidth", String.valueOf(config.imageWidth())),
                getIntProp("carla.imageHeight", String.valueOf(config.imageHeight())),
                getFloatProp("carla.cameraFov", config.cameraFov()),
                getIntProp("carla.lidarCells", String.valueOf(config.lidarCells())),
                getFloatProp("carla.lidarRange", config.lidarRange()),
                getIntProp("carla.lidarPointsPerSecond", String.valueOf(config.lidarPointsPerSecond())),
                getIntProp("carla.maxSteps", String.valueOf(config.maxSteps())),
                getFloatProp("carla.deltaSeconds", config.deltaSeconds()),
                getFloatProp("carla.speedLimit", config.speedLimit()),
                getFloatProp("carla.speedPenalty", config.speedPenalty()),
                getFloatProp("carla.collisionPenalty", config.collisionPenalty()),
                getFloatProp("carla.offRoadPenalty", config.offRoadPenalty()),
                getFloatProp("carla.progressReward", config.progressReward()),
                getIntProp("carla.actorsVehicles", String.valueOf(config.actorsVehicles())),
                getIntProp("carla.actorsWalkers", String.valueOf(config.actorsWalkers())));
    }
}
