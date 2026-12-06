package br.com.guialves.rflr.algorithms.networks.carla;

import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.AbstractBlock;
import ai.djl.nn.Activation;
import ai.djl.nn.Blocks;
import ai.djl.nn.SequentialBlock;
import ai.djl.nn.pooling.Pool;
import ai.djl.training.ParameterStore;
import ai.djl.util.PairList;
import br.com.guialves.rflr.algorithms.buffer.carla.CarlaStateSpec;
import lombok.NonNull;

import static br.com.guialves.rflr.djlutils.DJLLayers.conv2d;
import static br.com.guialves.rflr.djlutils.DJLLayers.linear;

/**
 * The three-branch feature extractor of the CARLA agent.
 *
 * <p>The reference implementation (the {@code model.py} of <i>Modern Computer
 * Vision with PyTorch</i>, chapter 14) describes a network with one branch per
 * modality:</p>
 * <pre>{@code
 * image_branch  = Conv2d(3, 32, 8, stride=4) -> Conv2d(32, 64, 4, stride=2)
 *                 -> Conv2d(64, 128, 3) -> AvgPool2d(8) -> Flatten -> Linear(1152, 512)
 * lidar_branch  = the same stack, fed with the lidar raster
 * sensor_branch = Linear(4, 64) -> Linear(64, 9)
 * output        = image_branch(image) + lidar_branch(lidar) + sensor_branch(sensor)
 * }</pre>
 *
 * <p>The three branches are fused by addition, exactly as in the reference, and
 * the fused feature is the input of the dueling/categorical head.</p>
 *
 * <p>The block receives the <b>packed</b> observation (see
 * {@link CarlaStateSpec}) as a single tensor of shape
 * {@code (batch, totalSize())} and splits it back into the three modalities
 * with column slices. This keeps the whole reinforcement-learning pipeline
 * (buffer, prioritized replay, n-step, C51, dueling, noisy nets) untouched.</p>
 */
public class CarlaMultiBranchBlock extends AbstractBlock {

    public static final int DEFAULT_BRANCH_FEATURES = 32;
    private static final byte VERSION = 1;

    private final int branchFeatures;
    private final CarlaStateSpec spec;
    private final SequentialBlock imageBranch;
    private final SequentialBlock lidarBranch;
    private final SequentialBlock sensorBranch;

    /**
     * This block will process 3 different branches for the
     * CARLA environment, this class will work with the image,
     * lidar and sensor (collision).
     * @param branchFeatures The branch features that will be added together of the 3
     *                       branches, it's <b>not</b> the same as the number of actions,
     *                       the actions will be specified in the header, for example
     *                       9, 12, or more discrete actions.
     * @param spec The specification of the input. We need to maintain compatibility,
     *             the spec is used to transform the flattened tensor in a spatial tensor
     *             the CNN image branch can process in the expected shape,
     *             the same with LIDAR and sensor.
     */
    public CarlaMultiBranchBlock(int branchFeatures, @NonNull CarlaStateSpec spec) {
        super(VERSION);
        this.branchFeatures = branchFeatures;
        this.spec = spec;

        this.imageBranch = buildCnnBranch(branchFeatures, spec.imageHeight(), spec.imageWidth());
        this.lidarBranch = buildCnnBranch(branchFeatures, spec.lidarHeight(), spec.lidarWidth());
        this.sensorBranch = buildSensorBranch(branchFeatures);

        addChildBlock("imageBranch", imageBranch);
        addChildBlock("lidarBranch", lidarBranch);
        addChildBlock("sensorBranch", sensorBranch);
    }

    /**
     * Builds the convolutional branch of one modality.
     *
     * <p>The stack mirrors the reference implementation: three convolutions
     * with the same kernels and strides, an average pooling that reduces the
     * feature map to {@code 1x1} and a linear projection to
     * {@code branchFeatures}.</p>
     *
     * @return the branch
     */
    private SequentialBlock buildCnnBranch(int branchFeatures, int height, int width) {
        var convHeight = convOutput(convOutput(convOutput(height, 8, 4), 4, 2), 3, 1);
        var convWidth = convOutput(convOutput(convOutput(width, 8, 4), 4, 2), 3, 1);
        if (convHeight <= 0 || convWidth <= 0) {
            throw new IllegalArgumentException(
                    ("The modality %dx%d is too small for the convolutional stack!")
                            .formatted(height, width));
        }
        var pool = Math.min(convHeight, convWidth);

        return new SequentialBlock()
                .add(conv2d(32, 8, 4))
                .add(Activation::relu)
                .add(conv2d(64, 4, 2))
                .add(Activation::relu)
                .add(conv2d(128, 3, 1))
                .add(Activation::relu)
                .add(Pool.avgPool2dBlock(new Shape(pool, pool)))
                .add(Blocks.batchFlattenBlock())
                .add(linear(512))
                .add(Activation::relu)
                .add(linear(branchFeatures));
    }

    /**
     * Computes the size of the output of a convolution, using the usual
     * {@code floor((size - kernel) / stride) + 1} formula.
     *
     * @param size   the size of the input
     * @param kernel the kernel size
     * @param stride the stride
     * @return the size of the output
     */
    private static int convOutput(int size, int kernel, int stride) {
        return (size - kernel) / stride + 1;
    }

    private SequentialBlock buildSensorBranch(int branchFeatures) {
        return new SequentialBlock()
                .add(linear(64))
                .add(Activation::relu)
                .add(linear(branchFeatures));
    }

    @Override
    protected void initializeChildBlocks(NDManager manager, DataType dataType, Shape... inputShapes) {
        imageBranch.initialize(manager, dataType,
                new Shape(1, spec.imageChannels(), spec.imageHeight(), spec.imageWidth()));
        lidarBranch.initialize(manager, dataType,
                new Shape(1, spec.lidarChannels(), spec.lidarHeight(), spec.lidarWidth()));
        sensorBranch.initialize(manager, dataType,
                new Shape(1, spec.sensorChannels()));
    }

    @Override
    protected NDList forwardInternal(ParameterStore parameterStore,
                                     NDList inputs,
                                     boolean training,
                                     PairList<String, Object> params) {
        if (inputs.size() != 1) throw new IllegalArgumentException("The CARLA network just accepts one packed input!");
        var packed = inputs.singletonOrThrow();
        var batch = packed.getShape().get(0);
        var image = spec.imageSlice(packed)
                .reshape(batch, spec.imageChannels(), spec.imageHeight(), spec.imageWidth());
        var lidar = spec.lidarSlice(packed)
                .reshape(batch, spec.lidarChannels(), spec.lidarHeight(), spec.lidarWidth());
        var sensor = spec.sensorSlice(packed)
                .reshape(batch, spec.sensorChannels());

        var imageFeatures = imageBranch.forward(parameterStore, new NDList(image), training).singletonOrThrow();
        var lidarFeatures = lidarBranch.forward(parameterStore, new NDList(lidar), training).singletonOrThrow();
        var sensorFeatures = sensorBranch.forward(parameterStore, new NDList(sensor), training).singletonOrThrow();
        var featuresAddedPerAction = imageFeatures.addi(lidarFeatures).addi(sensorFeatures);
        return new NDList(featuresAddedPerAction);
    }

    @Override
    public Shape[] getOutputShapes(Shape[] inputShapes) {
        return new Shape[]{new Shape(inputShapes[0].get(0), branchFeatures)};
    }

    /**
     * The layout of the packed state/observation handled by this block.
     *
     * @return the observation layout
     */
    public CarlaStateSpec spec() {
        return spec;
    }

    @Override
    public String toString() {
        return "CarlaMultiBranchBlock{%s, features=%d}".formatted(spec, branchFeatures);
    }
}
