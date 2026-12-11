package br.com.guialves.rflr.execs.carla;

import br.com.guialves.rflr.djlutils.DJLMemoryManagement;
import br.com.guialves.rflr.execs.RLRunOptions;
import br.com.guialves.rflr.execs.carla.space.CarlaActionSpace;
import br.com.guialves.rflr.execs.carla.space.CarlaFinerActionConverter;

import java.util.List;

import static br.com.guialves.rflr.execs.MainUtils.parseArgs;
import static java.lang.System.getProperty;

/**
 * Trains the second variant of the Rainbow DQN agent on the CARLA driving
 * task.
 *
 * <p>The variant has two differences from the baseline of
 * {@link CarlaRainbowDQNMain}:</p>
 *
 * <ul>
 *   <li>the <b>action set</b> is the fine-grained one of
 *       {@link CarlaFinerActionConverter}, with forty-nine actions and a
 *       steering of a third of the full range, so the agent can hold a curve
 *       instead of switching between the two extremes;</li>
 *   <li>the <b>feature extractor</b> fuses the three modalities early, with
 *       the concatenation of the branches instead of their sum, so the heads
 *       of the network weigh the speed of the car against what the camera and
 *       the lidar see before they choose an action.</li>
 * </ul>
 *
 * <p>The baseline is kept untouched, because the model trained with it is the
 * one the article shows, and the two are compared side by side.</p>
 *
 * <p>The run is configured through the system properties, for instance:</p>
 * <pre>{@code
 * mvn -o exec:java -Dexec.mainClass=br.com.guialves.rflr.execs.carla.CarlaFinerRainbowDQNMain \
 *     -Dagent.framesLimit=2000000 -Dagent.batchSize=64 -Dcarla.map=Town01_Opt
 * }</pre>
 *
 * <p>The model of the variant is saved in its own folder, named after the
 * variant, and the results of the run are written to
 * {@code docs/training_results/carla_rainbow_dqn_finer_early}.</p>
 */
public class CarlaFinerRainbowDQNMain {

    public static void main() {
        run();
    }

    public static void main(String[] args) {
        var opts = parseArgs(args, CarlaFinerRainbowDQNMain.class.getSimpleName());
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
     * Runs the training of the variant.
     *
     * <p>The action set and the fusion are the ones of the variant, and the
     * properties {@code carla.actionSpace} and {@code carla.fusion} override
     * them, so the two variants can also be run from the same main.</p>
     *
     * @param opts the options of the run, e.g. the model prefix to load
     * @return the memory manager nodes of the run
     */
    public static List<DJLMemoryManagement.ManagerNode> run(RLRunOptions opts) {
        var actionSpace = CarlaActionSpace.of(getProperty("carla.actionSpace", CarlaActionSpace.FINER.name()));
        return CarlaRainbowDQNMain.run(opts, actionSpace, CarlaFinerRainbowDQNMain.class.getSimpleName());
    }
}
