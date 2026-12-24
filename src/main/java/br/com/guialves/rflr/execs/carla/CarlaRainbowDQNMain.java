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
import br.com.guialves.rflr.execs.carla.space.CarlaActionSpace;
import br.com.guialves.rflr.gymnasium4j.IEnv;
import br.com.guialves.rflr.utils.dataviz.PlotTrackers;
import lombok.Cleanup;

import java.util.List;
import java.util.Locale;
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
 *
 * <h2>The replay buffer and the memory it takes</h2>
 *
 * <p>A transition keeps the observation and the next observation of the
 * step, and the observation is the concatenation of three blocks:</p>
 *
 * <pre>{@code
 * camera          3 x 128 x 128 = 49.152 values
 * lidar raster   1 x  64 x  64 =  4.096 values
 * proprioception                 =      4 values
 * total                          = 53.252 values
 * }</pre>
 *
 * <p>In {@code float32} that is 213.008 bytes per observation, and
 * 426.016 bytes (416.0 KiB) per transition, since the buffer keeps the
 * observation and the next observation of every transition:</p>
 *
 * <pre>{@code
 * capacity      float32           uint8
 *   10.000       4.26 GB          1.07 GB
 *   50.000      21.30 GB          5.33 GB
 *  100.000      42.60 GB         10.65 GB
 * 1.000.000     426.02 GB        106.50 GB
 * }</pre>
 *
 * <p>The {@code uint8} column is the size of the same buffer when the
 * observation is stored as bytes: the camera already delivers 8-bit
 * pixels, the lidar raster encodes a distance in eight bits and the
 * proprioception is a vector of four bounded components, so the whole
 * observation is four times smaller. The network decodes the bytes back
 * to {@code float32} before the convolutions, so the observation it sees
 * is the very same one, up to the quantization of the components that are
 * not bytes already.</p>
 *
 * <p>Those numbers are the size of the tensors alone. The buffer also
 * keeps the action, the reward, the termination flags and the priority of
 * every transition, which are a few hundred bytes each, and the process
 * has the fixed footprint of the JVM and of the deep learning engine,
 * roughly 500 MB with the CUDA context. Measured on ten thousand
 * transitions, the working set of the process goes from 4.71 GB in
 * {@code float32} to 1.63 GB in {@code uint8}.</p>
 *
 * <p>A million transitions still do not fit in a machine with 96 GB of
 * memory, in either dtype: the observation would have to be smaller. With
 * the current layout, 50.000 transitions (5.33 GB) is the practical
 * ceiling.</p>
 *
 * <h2>The maps</h2>
 *
 * <p>The map is chosen with the {@code carla.map} property, and the
 * population of the map with {@code carla.actorsWalkers} and
 * {@code carla.actorsVehicles}.</p>
 *
 * <p><b>The pedestrians stand on the navigation mesh of the map.</b> The
 * route of a pedestrian is computed by the client, from the position of the
 * pedestrian, and the search of a route that starts outside the navigation
 * mesh overflows the native stack of the CARLA client, which dies with the
 * exception code {@code 0xC00000FD}. The environment therefore takes the
 * position of the pedestrians from the navigation mesh itself, and draws
 * another candidate when the server refuses the spawn of one of them: the
 * client and the server do not always share the same navigation mesh, the
 * client uses the file it has in its cache and the server its own copy of the
 * map. It is not a problem of this project: it happens with the observation
 * in {@code float32} and in {@code uint8} alike.</p>
 *
 * <pre>{@code
 * map             pedestrians   result
 * Town03          10            works
 * Town01_Opt      10            works
 * Town10HD_Opt    10            works
 * }</pre>
 *
 * <p>The maps are not equally expensive. The cost below was measured on
 * the server, running in synchronous mode with a fixed delta of 50 ms:</p>
 *
 * <pre>{@code
 * map             loadWorld   tick       server RAM
 * Town01_Opt      1.79 s      1.63 ms    the lightest
 * Town03          2.24 s      2.36 ms    +305 MB
 * Town10HD_Opt    4.16 s      4.11 ms    +3.5 GB
 * }</pre>
 *
 * <p>{@code Town01_Opt} is the cheapest map, so it is the best default for a
 * training run. {@code Town10HD_Opt} is the richest map, at a much higher
 * memory and tick cost, and it is worth it only when the variety of the
 * scenario matters more than the throughput. The observation itself does not
 * depend on the map: the camera is 128x128 on every one of them, and the tick
 * of the server is far cheaper than the 50 ms of simulation it advances, so
 * the map does not slow the training loop down.</p>
 *
 * <h2>The simulator</h2>
 *
 * <p>The simulation can be watched: the graphical client of CARLA is the
 * spectator of the agent. It can also run off-screen, which is what a long
 * run wants:</p>
 *
 * <pre>{@code
 * /path/to/CarlaUE4 -carla-rpc-port=2000 -quality-level=Low -resx=1280 -resy=720 -RenderOffScreen
 * }</pre>
 *
 * <p>Whatever the mode, the world is delivered to the client on the
 * streaming port, and it is only delivered while the simulation is
 * running. A graphical server that is still on the map selection screen,
 * or whose window was closed, answers the RPC calls but never publishes
 * the world, so the environment blocks in {@code getWorld()} until the
 * client times out, with no error in the log at all. The same happens if
 * the simulation is paused in the graphical client while the agent is
 * running: the server stops advancing and the agent blocks on the tick,
 * again with no error in the log.</p>
 *
 * <p>When the environment connects, it puts the server in synchronous
 * mode, and the server then waits for the tick of the client. The
 * graphical client stops animating on its own and advances one frame per
 * step of the agent, which is the expected behavior: the agent is the
 * one ruling the simulation.</p>
 *
 * <p>Only one server may listen on the ports 2000 (RPC), 2001 (streaming)
 * and 2002. A second instance that takes the streaming port leaves the
 * client waiting for a world that never comes.</p>
 *
 * <p>The project renders the camera of the agent by itself, without the
 * graphical client of CARLA, with {@code -Dagent.renderRun=true}:</p>
 *
 * <pre>{@code
 * mvn -o exec:java -Dexec.mainClass=br.com.guialves.rflr.execs.carla.CarlaRainbowDQNMain \
 *     -Dagent.renderRun=true -Dcarla.map=Town01_Opt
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
        var actionSpace = CarlaActionSpace.of(getProperty("carla.actionSpace", CarlaActionSpace.BASIC.name()));
        return run(opts, actionSpace, CarlaRainbowDQNMain.class.getSimpleName());
    }

    /**
     * Runs the training with a given action set and a given fusion of the
     * modalities.
     *
     * @param opts        the options of the run, e.g. the model prefix to load
     * @param actionSpace the discrete action set of the environment
     * @param runnerClass the name of the runner, the one of the results file
     * @return the memory manager nodes of the run
     */
    static List<DJLMemoryManagement.ManagerNode> run(RLRunOptions opts,
                                                     CarlaActionSpace actionSpace,
                                                     String runnerClass) {
        var envConfig = buildEnvConfig(actionSpace);
        var spec = envConfig.stateSpec();

        var builder = RLConfig.builder()
                .envName("CarlaEnv")
                .runnerClass(runnerClass)
                .algorithmName(algorithmName(actionSpace))
                .observations(spec.totalSize())
                .actions(envConfig.actionSpace().actionCount())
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
                .bufferCapacity(getIntProp("agent.bufferCapacity", "50000"))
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
     * @param actionSpace the action set of the environment, the one of the
     *                    property when it is set
     * @return the configuration of the environment
     */
    static CarlaEnvConfig buildEnvConfig(CarlaActionSpace actionSpace) {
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
                getIntProp("carla.actorsWalkers", String.valueOf(config.actorsWalkers())),
                getBoolProp("carla.followEgoVehicle", String.valueOf(config.followEgoVehicle())),
                getFloatProp("carla.spectatorDistance", config.spectatorDistance()),
                getFloatProp("carla.spectatorHeight", config.spectatorHeight()),
                CarlaActionSpace.of(getProperty("carla.actionSpace", actionSpace.name())));
    }

    /**
     * The name of the algorithm of a run.
     *
     * <p>The name carries the variant of the agent, so the model of a variant
     * does not overwrite the model of the baseline: the baseline is
     * {@code carla_rainbow_dqn}, the variant with the fine-grained action set
     * and the early fusion is {@code carla_rainbow_dqn_smooth_early}.</p>
     *
     * @param actionSpace the discrete action set of the environment
     * @return the name of the algorithm
     */
    static String algorithmName(CarlaActionSpace actionSpace) {
        var name = new StringBuilder("carla_rainbow_dqn");
        if (actionSpace != CarlaActionSpace.BASIC) {
            name.append('_').append(actionSpace.name().toLowerCase(Locale.ROOT));
        }

        return name.toString();
    }
}
