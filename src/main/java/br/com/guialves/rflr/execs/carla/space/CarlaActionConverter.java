package br.com.guialves.rflr.execs.carla.space;

import org.carla.javacpp.api.VehicleControl;

/**
 * The discrete action set of the CARLA driving task.
 *
 * <p>The reference implementation of <i>Modern Computer Vision with PyTorch</i>,
 * chapter 14, samples its actions with {@code random.choice(np.arange(9))},
 * so the environment exposes a {@code Discrete(9)} space: the three steering
 * values crossed with the three throttle values. This implementation adds a
 * tenth action, the brake, so the space is a {@code Discrete(10)}.</p>
 *
 * <pre>
 *   index | steer | throttle | brake
 *   ------+-------+----------+------
 *     0   |  -1   |   0.0    |  0.0
 *     1   |  -1   |   0.5    |  0.0
 *     2   |  -1   |   1.0    |  0.0
 *     3   |   0   |   0.0    |  0.0
 *     4   |   0   |   0.5    |  0.0
 *     5   |   0   |   1.0    |  0.0
 *     6   |  +1   |   0.0    |  0.0
 *     7   |  +1   |   0.5    |  0.0
 *     8   |  +1   |   1.0    |  0.0
 *     9   |   0   |   0.0    |  0.5
 * </pre>
 *
 * <p>The brake is applied alone, without steering, so the agent has to choose
 * between braking and correcting the direction. The reference implementation
 * crosses the brake with the three steering values instead, which gives the
 * agent a way to brake while turning.</p>
 */
public final class CarlaActionConverter {

    /**
     * The number of discrete actions of the environment.
     */
    public static final int ACTION_COUNT = 10;

    /**
     * The index of the braking action.
     */
    public static final int BRAKE_ACTION = 9;

    private static final float[] STEERS = {-1f, -1f, -1f, 0f, 0f, 0f, 1f, 1f, 1f, 0f};
    private static final float[] THROTTLES = {0f, 0.5f, 1f, 0f, 0.5f, 1f, 0f, 0.5f, 1f, 0f};
    private static final float[] BRAKES = {0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0.5f};

    private CarlaActionConverter() {
        throw new IllegalArgumentException("No CarlaActionConverter!");
    }

    /**
     * Translates a discrete action into the vehicle control of CARLA.
     *
     * @param action the index of the action, in {@code [0, 10)}
     * @return the vehicle control to apply
     * @throws IllegalArgumentException if the action is out of range
     */
    public static VehicleControl control(int action) {
        if (action < 0 || action >= ACTION_COUNT) {
            throw new IllegalArgumentException(
                    "The action must be in [0, %d], but was %d!".formatted(ACTION_COUNT - 1, action));
        }

        return new VehicleControl()
                .throttle(THROTTLES[action])
                .steer(STEERS[action])
                .brake(BRAKES[action])
                .handBrake(false)
                .reverse(false);
    }

    /**
     * The steering value of an action.
     *
     * @param action the index of the action
     * @return the steering, in {@code [-1, 1]}
     */
    public static float steer(int action) {
        return STEERS[action];
    }

    /**
     * The throttle value of an action.
     *
     * @param action the index of the action
     * @return the throttle, in {@code [0, 1]}
     */
    public static float throttle(int action) {
        return THROTTLES[action];
    }

    /**
     * The brake value of an action.
     *
     * @param action the index of the action
     * @return the brake, in {@code [0, 1]}
     */
    public static float brake(int action) {
        return BRAKES[action];
    }
}
