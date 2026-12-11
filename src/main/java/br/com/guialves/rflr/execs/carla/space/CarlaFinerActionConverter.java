package br.com.guialves.rflr.execs.carla.space;

import org.carla.javacpp.api.VehicleControl;

import static br.com.guialves.rflr.djlutils.DJLFunctions.*;

/**
 * The fine-grained discrete action set of the CARLA driving task.
 *
 * <p>This action set has two dimensions: a steering grid and a signed
 * acceleration grid. The acceleration is a single signed quantity: positive
 * values are mapped to the throttle, negative values to the brake, and zero
 * to coasting. This removes the physically invalid combinations of the
 * three-dimensional action set (where the throttle and the brake could be
 * engaged at the same time) and halves the number of actions.</p>
 *
 * <pre>
 *   dimension    | levels | values
 *   -------------+--------+----------------------------------------------
 *   steer        |   7    | -1, -0.67, -0.33, 0, 0.33, 0.67, 1
 *   acceleration |   7    | -1, -0.67, -0.33, 0, 0.33, 0.67, 1
 * </pre>
 *
 * <p>The space is the product of the two grids, so it has
 * {@code 7 x 7 = 49} actions. The steering step is a third of the full
 * range, so the agent can hold a curve instead of switching between the two
 * extremes. The acceleration step is also a third of the full range, so the
 * throttle and the brake have intermediate values that make acceleration and
 * deceleration smooth.</p>
 *
 * <p>The index of an action is the product of the indices of its dimensions,
 * the steering being the slowest one:</p>
 *
 * <pre>{@code
 * index = steerIndex * ACCELERATION_LEVELS + accelerationIndex
 * }</pre>
 *
 * <p>The acceleration is converted to a {@link VehicleControl} as follows:</p>
 *
 * <pre>{@code
 * throttle = max(acceleration, 0)
 * brake    = max(-acceleration, 0)
 * }</pre>
 *
 * <p>Because the throttle and the brake are derived from a single signed
 * value, they are mutually exclusive by construction: the agent can brake
 * while it turns, but it can never throttle and brake at the same time.</p>
 *
 * @see CarlaActionConverter
 * @see CarlaActionSpace
 */
public final class CarlaFinerActionConverter {

    /**
     * The number of steering values of the action set.
     */
    public static final int STEER_LEVELS = 7;

    /**
     * The number of acceleration values of the action set.
     *
     * <p>The acceleration is a signed quantity in {@code [-1, 1]}: positive
     * values map to the throttle, negative values to the brake, and zero to
     * coasting.</p>
     */
    public static final int ACCELERATION_LEVELS = 7;

    /**
     * The number of discrete actions of the environment.
     */
    public static final int ACTION_COUNT = STEER_LEVELS * ACCELERATION_LEVELS;

    private static final float[] STEERS = linspace(-1f, 1f, STEER_LEVELS);
    private static final float[] ACCELERATIONS = linspace(-1f, 1f, ACCELERATION_LEVELS);

    private CarlaFinerActionConverter() {
        throw new IllegalArgumentException("No CarlaSmoothActionConverter!");
    }

    /**
     * Translates a discrete action into the vehicle control of CARLA.
     *
     * @param action the index of the action, in {@code [0, 49)}
     * @return the vehicle control to apply
     * @throws IllegalArgumentException if the action is out of range
     */
    public static VehicleControl control(int action) {
        if (action < 0 || action >= ACTION_COUNT) {
            throw new IllegalArgumentException(
                    "The action must be in [0, %d], but was %d!".formatted(ACTION_COUNT - 1, action));
        }

        float steer = STEERS[action / ACCELERATION_LEVELS];
        float accel = ACCELERATIONS[action % ACCELERATION_LEVELS];
        float throttle = Math.max(accel, 0);
        float brake = Math.max(-accel, 0);

        return new VehicleControl()
                .steer(steer)
                .throttle(throttle)
                .brake(brake)
                .handBrake(false)
                .reverse(false);
    }
}
