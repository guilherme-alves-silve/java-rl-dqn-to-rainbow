package br.com.guialves.rflr.execs;

import ai.djl.Device;
import ai.djl.engine.Engine;
import ai.djl.ndarray.NDManager;
import ai.djl.training.loss.Loss;
import ai.djl.training.optimizer.AdamW;
import ai.djl.training.optimizer.Optimizer;
import ai.djl.training.tracker.Tracker;
import br.com.guialves.rflr.algorithms.IAgent;
import br.com.guialves.rflr.algorithms.buffer.ExperienceReplayBuffer;
import br.com.guialves.rflr.algorithms.buffer.IReplayBuffer;
import br.com.guialves.rflr.djlutils.DJLMemoryManagement.ManagerNode;
import br.com.guialves.rflr.gymnasium4j.*;
import br.com.guialves.rflr.gymnasium4j.wrappers.IWrapper;
import br.com.guialves.rflr.utils.dataviz.PlotTrackers;
import lombok.Cleanup;
import lombok.NonNull;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;
import java.util.Map;

import static br.com.guialves.rflr.djlutils.DJLMemoryManagement.cappedParentMgr;
import static br.com.guialves.rflr.djlutils.DJLUtils.gpuCount;
import static br.com.guialves.rflr.utils.PropUtils.getBoolProp;
import static java.util.Objects.requireNonNull;

public class RLRunner {
    @FunctionalInterface
    public interface AgentFactory {
        IAgent create(IEnv env, Optimizer optimizer, PlotTrackers plotTrackers, NDManager parent);

        default Loss lossFunc() {
            return Loss.l2Loss();
        }

        default IReplayBuffer replayBuffer(RLConfig config, NDManager manager) {
            return new ExperienceReplayBuffer(config.bufferCapacity(), manager);
        }
    }

    public static List<ManagerNode> run(RLConfig config,
                                        AgentFactory agentFactory) {
        return run(config, agentFactory, null);
    }

    public static List<ManagerNode> run(RLConfig config,
                                        AgentFactory agentFactory,
                                        IEnv builtEnv) {
        var path = config.path();
        var modelFileName = config.modelFileName();
        var device = gpuCount() > 0 ? Device.gpu() : Device.cpu();
        @Cleanup var parent = cappedParentMgr(device);
        @NonNull @Cleanup var env = null == builtEnv? buildEnv(config) : builtEnv;
        env.throwIfNotSupported(config.actions());

        var optimizer = AdamW.builder()
                .optLearningRateTracker(Tracker.fixed(config.learningRate()))
                .build();

        IO.println("Engine: " + Engine.getInstance().getEngineName());
        IO.println("GPU count: " + gpuCount());
        IO.println("Device: " + device);
        IO.println("Environment: " + env.envName());
        IO.println("Observation space: " + env.observationSpaceStr());
        IO.println("Action space: " + env.actionSpaceStr());

        var plotTrackers = new PlotTrackers(config.algorithmName());

        @Cleanup var agent = agentFactory.create(env, optimizer, plotTrackers, parent);

        @Cleanup var replayBuffer = agentFactory.replayBuffer(config, parent);
        var lossFunc = agentFactory.lossFunc();

        boolean loadOnly = config.loadModelPrefix() != null;

        if (!loadOnly) {
            agent.train(config.batchSize(), config.framesLimit(), config.framesSkip(), replayBuffer, lossFunc);

            if (config.saveModel()) {
                agent.save(path, modelFileName);
            }
        } else {
            IO.println("Load-only mode: skipping training. Loaded model prefix: "
                    + config.loadModelPrefix());
        }

        double totalReward = agent.run(config.runMaxTries(), config.renderRun()).getLast();
        var runOutput = Map.of(
                "Info", agent.lastInfo(),
                "Replay Buffer size", replayBuffer.size(),
                "Total episodes", agent.episodes(),
                "Total reward", totalReward
        );
        runOutput.forEach((desc, result) -> IO.println(desc + ": " + result));

        if (!loadOnly && config.saveModel()) {
            validateModelFile(path, modelFileName);
        }

        var managerNodes = agent.getManagerNodes();

        if (getBoolProp("agent.saveConfig", "true")) {
            config.saveConfig(managerNodes, runOutput);
        }

        return managerNodes;
    }

    private static Env buildEnv(RLConfig config) {
        Gym.EnvBuilder envBuilder;
        boolean async = config.vectorized().isAsync();
        if (config.stableRetro()) {
            envBuilder = StableRetroGym.builder()
                    .envName(config.envName())
                    .numberOfEnvs(config.numberOfEnvs())
                    .async(async);
        } else if (config.isVectorizedEnv()) {
            envBuilder = VectorGym.builder()
                    .envName(config.envName())
                    .numberOfEnvs(config.numberOfEnvs())
                    .async(async);
        } else {
            envBuilder = Gym.builder()
                    .envName(config.envName());
        }
        envBuilder.params(config.envParams())
                .add(config.wrappers().toArray(new IWrapper[0]));
        config.importLibsIn(envBuilder);

        if (getBoolProp("agent.records", "true")) {
            envBuilder.add(config.recordVideo())
                    .add(config.recordEpisodeStatistics());
        }

        return envBuilder.build();
    }

    private static void validateModelFile(Path path, String modelFileName) {
        var fullPath = Paths.get(path.toString(), modelFileName + "-0000.params")
                .normalize().toAbsolutePath();
        if (!Files.exists(fullPath)) {
            throw new IllegalStateException("The model was not generated: " + fullPath);
        }
    }
}
