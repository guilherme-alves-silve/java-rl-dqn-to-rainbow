package br.com.guialves.rflr.algorithms.networks;

import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Activation;
import ai.djl.nn.Block;
import ai.djl.nn.Blocks;
import ai.djl.nn.SequentialBlock;
import ai.djl.training.ParameterStore;
import br.com.guialves.rflr.utils.ModelPathResolver;
import lombok.Getter;
import lombok.SneakyThrows;
import lombok.ToString;
import lombok.experimental.Accessors;
import lombok.extern.slf4j.Slf4j;

import java.nio.file.Path;

import static br.com.guialves.rflr.djlutils.DJLLayers.conv2d;
import static br.com.guialves.rflr.djlutils.DJLLayers.linear;
import static br.com.guialves.rflr.djlutils.DJLMemoryManagement.*;
import static br.com.guialves.rflr.djlutils.DJLUtils.copy;
import static br.com.guialves.rflr.djlutils.DJLUtils.initGradients;

@Slf4j
@ToString
@Accessors(fluent = true)
public class DeepQNetworkCNN implements IDeepQNetwork {

    private boolean training;
    private final NDManager subManager;
    private final int channels;
    private final int observations;
    @Getter
    private final int actions;
    private final Path modelPath;
    private final String prefix;
    private final Model model;
    private final SequentialBlock net;
    private final ParameterStore parameterStore;

    public DeepQNetworkCNN(int channels,
                           int observations,
                           int actions,
                           NDManager parent) {
        this(channels, observations, actions, null, null, parent);
    }

    @SneakyThrows
    public DeepQNetworkCNN(int channels,
                           int observations,
                           int actions,
                           Path modelPath,
                           String prefix,
                           NDManager parent) {
        this.channels = channels;
        this.observations = observations;
        this.actions = actions;
        this.modelPath = modelPath;
        this.prefix = prefix;
        this.subManager = subMgr(parent, getClass());
        this.model = newModel(getClass(), subManager.getDevice());
        this.net = new SequentialBlock()
                .add(conv2d(32, 8, 4))
                .add(Activation::relu)
                .add(conv2d(64, 4, 2))
                .add(Activation::relu)
                .add(conv2d(64, 3, 1))
                .add(Activation::relu)
                .add(Blocks.batchFlattenBlock())
                .add(linear(512))
                .add(Activation::relu)
                .add(linear(actions));

        model.setBlock(net);

        this.parameterStore = new ParameterStore(subManager, false);

        if (modelPath != null) {
            log.info("Loading model: {}, {}", modelPath, prefix);
            ModelPathResolver.load(model, modelPath, prefix);
            this.training = false;
        } else {
            // Atari input: (batch, channels, height, width)
            net.initialize(subManager,
                    DataType.FLOAT32,
                    new Shape(1, channels, observations, observations));
            initGradients(model.getBlock());
            this.training = true;
        }
    }

    @Override
    public NDList forward(NDList input) {
        return safeForwardSingleFloat(subManager, net, parameterStore, input, training);
    }

    @Override
    public NDArray forward(NDArray input) {
        return forward(new NDList(input)).singletonOrThrow();
    }

    @Override
    public NDManager subManager() {
        return subManager;
    }

    @Override
    @SneakyThrows
    public void save(Path path, String prefix) {
        model.save(path, prefix);
    }

    @Override
    public Block getBlock() {
        return model.getBlock();
    }

    @Override
    public void eval() {
        this.training = false;
    }

    @Override
    public void train() {
        this.training = true;
    }

    @Override
    public IDeepQNetwork clone() {
        var cloned = new DeepQNetworkCNN(channels, observations, actions,
                                         modelPath, prefix, subManager.getParentManager());
        namedAs(cloned.subManager, "clone");
        copy(model.getBlock(), cloned.model.getBlock());
        return cloned;
    }

    @Override
    public void close() {
        subManager.close();
        model.close();
    }

    @Override
    public boolean isTraining() {
        return training;
    }
}
