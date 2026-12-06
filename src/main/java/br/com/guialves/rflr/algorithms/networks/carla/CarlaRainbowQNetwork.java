package br.com.guialves.rflr.algorithms.networks.carla;

import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Block;
import ai.djl.training.ParameterStore;
import br.com.guialves.rflr.algorithms.buffer.carla.CarlaStateSpec;
import br.com.guialves.rflr.algorithms.networks.IDeepQNetwork;
import br.com.guialves.rflr.algorithms.networks.IRainbowQNetwork;
import br.com.guialves.rflr.algorithms.networks.distributional.CategoricalBellmanProjection;
import br.com.guialves.rflr.algorithms.networks.layers.DuelingCategoricalLayer;
import br.com.guialves.rflr.algorithms.networks.layers.DuelingLayer;
import br.com.guialves.rflr.algorithms.networks.layers.DuelingType;
import br.com.guialves.rflr.algorithms.networks.layers.NoisyLayer;
import lombok.Cleanup;
import lombok.Getter;
import lombok.SneakyThrows;
import lombok.extern.slf4j.Slf4j;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.function.UnaryOperator;

import static br.com.guialves.rflr.algorithms.networks.distributional.CategoricalBellmanProjection.*;
import static br.com.guialves.rflr.algorithms.networks.layers.NoisyLayer.noisyLayer;
import static br.com.guialves.rflr.djlutils.DJLMemoryManagement.*;
import static br.com.guialves.rflr.djlutils.DJLUtils.*;

/**
 * Rainbow DQN network for the CARLA driving task.
 *
 * <p>The network is the standard Rainbow stack (dueling + noisy + categorical
 * C51) applied on top of the three-branch feature extractor of
 * {@link CarlaMultiBranchBlock}, which mirrors the reference implementation of
 * <i>Modern Computer Vision with PyTorch</i>, chapter 14.</p>
 *
 * <p>The observation is the <b>packed</b> vector produced by
 * {@link br.com.guialves.rflr.algorithms.buffer.carla.CarlaStatePacker},
 * with shape {@code (batch, totalSize())}. The branches are split back inside
 * the network, so the whole reinforcement-learning pipeline (replay buffer,
 * prioritized replay, n-step returns, C51 projection) is reused as-is.</p>
 */
@Slf4j
public class CarlaRainbowQNetwork implements IRainbowQNetwork {

    /**
     * The prefix of the name of the manager of the network.
     *
     * <p>The manager tree of a run is inspected by the memory leak tests, and
     * the network is found there by this prefix: the clone of the network is
     * prefixed with {@code clone-}.</p>
     */
    public static final String NAME_PREFIX = "CarlaRainbowQNetwork-";

    /**
     * The number of parameters (NDArrays) of the network.
     *
     * <p>They are the parameters of the three branches of the feature extractor
     * (24: 10 of the image branch, 10 of the lidar branch and 4 of the sensor
     * branch), the 4 parameters of each noisy head (the value head and the
     * advantage head) and the support of the atoms of the categorical
     * distribution.</p>
     */
    public static final int PARAMETERS = 33;

    private boolean training;
    private final NDManager subManager;
    private final int actions;
    private final int atoms;
    private final CarlaStateSpec spec;
    private final CategoricalBellmanProjection catProj;
    @Getter
    private final DuelingType duelingType;
    private final List<NoisyLayer> noisyLayers;
    private final Model model;
    private final DuelingLayer net;
    private final ParameterStore parameterStore;
    private final NDArray support;

    public CarlaRainbowQNetwork(int actions,
                                CarlaStateSpec spec,
                                NDManager parent,
                                DuelingType duelingType) {
        this(actions, N_ATOMS, V_MIN, V_MAX, spec, parent, duelingType);
    }

    public CarlaRainbowQNetwork(int actions,
                                int atoms,
                                float vMin,
                                float vMax,
                                CarlaStateSpec spec,
                                NDManager parent,
                                DuelingType duelingType) {
        var catProj = new CategoricalBellmanProjection(atoms, vMin, vMax);
        this(actions, spec, catProj, null, null, parent, duelingType);
    }

    private CarlaRainbowQNetwork(int actions,
                                 CarlaStateSpec spec,
                                 CategoricalBellmanProjection catProj,
                                 NDManager parent,
                                 DuelingType duelingType) {
        this(actions, spec, catProj, null, null, parent, duelingType);
    }

    @SneakyThrows
    public CarlaRainbowQNetwork(int actions,
                                CarlaStateSpec spec,
                                CategoricalBellmanProjection catProj,
                                Path modelPath,
                                String prefix,
                                NDManager parent,
                                DuelingType duelingType) {
        this.actions = actions;
        this.spec = spec;
        this.catProj = catProj;
        this.duelingType = duelingType;
        this.noisyLayers = new ArrayList<>();
        this.subManager = subMgr(parent, getClass());

        // Configure C51 Parameters
        this.atoms = catProj.atoms();
        this.support = catProj.support(subManager);
        this.model = newModel(getClass(), subManager.getDevice());

        this.net = new DuelingCategoricalLayer(
                actions,
                atoms,
                duelingType,
                featureBackbone ->
                        featureBackbone.add(new CarlaMultiBranchBlock(
                                CarlaMultiBranchBlock.DEFAULT_BRANCH_FEATURES,
                                spec
                        )),
                valueHead ->
                        valueHead.add(addAndGet(noisyLayers, noisyLayer(atoms))),
                advantageHead ->
                        advantageHead.add(addAndGet(noisyLayers, noisyLayer(actions * atoms)))
        );

        model.setBlock(net);

        this.parameterStore = new ParameterStore(subManager, false);
        if (modelPath != null) {
            log.info("Loading model: {}, {}", modelPath, prefix);
            model.load(modelPath, prefix);
            this.training = false;
        } else {
            net.initialize(subManager, DataType.FLOAT32, new Shape(1, spec.totalSize()));
            initGradients(model.getBlock());
            this.training = true;
        }
    }

    /**
     * Applies softmax transformation to action distributions over atom supports.
     *
     * <p>For each action, the distribution over atoms is converted to probabilities
     * using softmax.
     *
     * <p>The output shape is {@code (batch, actions, atoms)}, with softmax applied along the atoms
     * dimension (index 2).</p>
     *
     * <p>Reference:
     * <a href="https://d2l.djl.ai/chapter_linear-networks/softmax-regression-djl.html">
     * Softmax Regression — DJL</a></p>
     *
     * @param inputs the input logits for each action-atom pair
     * @return the softmax transformed probabilities in the specified shape
     */
    @Override
    public NDArray forwardDist(NDList inputs, final UnaryOperator<NDArray> block) {
        @Cleanup var logits = safeForwardSingle(subManager, net, parameterStore, inputs, training).singletonOrThrow();
        return scoped(it -> {
            var probDist = it.reshape(N_BATCH, actions, atoms)
                    .softmax(LAST_AXIS);
            var out = block.apply(probDist);
            out.tempAttach(it.getManager());
            return out;
        }, logits);
    }

    /**
     * Forward pass returning raw logits of shape {@code (batch, actions, atoms)}.
     *
     * @param input the network input tensor
     * @param block transformation applied after reshaping (e.g., {@code nd -> nd.logSoftmax(LAST_AXIS)})
     * @return logits tensor of shape {@code (batch, actions, atoms)}
     */
    @Override
    public NDArray forwardLogits(NDArray input, final UnaryOperator<NDArray> block) {
        @Cleanup var logits = safeForwardSingle(subManager, net, parameterStore, new NDList(input), training).singletonOrThrow();
        return scoped(it -> {
            var logitsDist = it.reshape(N_BATCH, actions, atoms);
            var out = block.apply(logitsDist);
            out.tempAttach(it.getManager());
            return out;
        }, logits);
    }

    /**
     * Computes the Q-value for each (batch, action) pair as the expectation of the
     * categorical return distribution over the atom support {@code z}:
     * {@code Q(s, a) = sum_i z_i * p_i(s, a)}. Works for both online ({@code p(s, a)})
     * and target-network ({@code p(s', a)}) distributions.
     *
     * @param distribution categorical distribution over atoms, shape {@code (batch, actions, atoms)}
     * @return Q-values, shape {@code (batch, actions)}
     * @throws IllegalStateException if {@code distribution} is not rank 3
     */
    @Override
    public NDArray qValuesFromDist(NDArray distribution) {
        if (distribution.getShape().dimension() != 3) {
            throw new IllegalStateException("Invalid shape, must be (batch, actions, atoms)!");
        }
        // (batch, actions, atoms) * (1, atoms) -> (batch, actions)
        return scoped(array -> {
            var dist = array[0];
            var sup = array[1];
            return dist.mul(sup).sum(LAST_AXIS_ARR);
        }, distribution, support);
    }

    @Override
    public NDArray projectBellman(final NDArray probNextDist,
                                  final NDArray rewards,
                                  final NDArray dones,
                                  final float gamma) {
        return catProj.project(probNextDist, rewards, dones, gamma);
    }

    @Override
    public int atoms() {
        return atoms;
    }

    @Override
    @SneakyThrows
    public void save(Path modelPath, String newModelName) {
        this.model.save(modelPath, newModelName);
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
    public void resetNoise() {
        noisyLayers.forEach(NoisyLayer::resetNoise);
    }

    @Override
    public boolean isTraining() {
        return training;
    }

    @Override
    public IDeepQNetwork clone() {
        var cloned = new CarlaRainbowQNetwork(actions, spec, catProj,
                subManager.getParentManager(), duelingType);
        namedAs(cloned.subManager, "clone");
        copy(model.getBlock(), cloned.model.getBlock());
        return cloned;
    }

    @Override
    public NDManager subManager() {
        return subManager;
    }

    @Override
    public void close() {
        resetNoise();
        subManager.close();
        model.close();
    }

    /**
     * Return an array of ones so we
     * broadcast the actions to transform from (batch, 1, 1)
     * to (batch, 1, atoms), e.g.: (32, 1, 1) -> (32, 1, 51)
     * @return NDArray of shape (1, 1, atoms), e.g.: (1, 1, 51)
     */
    @Override
    public NDArray newAtomsBroadcaster(NDManager external) {
        return external.ones(new Shape(1, 1, atoms))
                .stopGradient();
    }
}
