package br.com.guialves.rflr.execs.carla.space;

import org.carla.javacpp.api.VehicleControl;

import java.util.Locale;

/**
 * The discrete action sets the CARLA environment can expose.
 *
 * <p>The environment does not fix the action set: the reference action set of
 * {@link CarlaActionConverter} has ten actions and coarse steering, and
 * {@link CarlaFinerActionConverter} has forty-nine actions and a steering
 * three times finer, which lets the agent hold a curve.</p>
 *
 * <p>The two sets are kept side by side, because the model trained with the
 * first one is the baseline of the article, and the second one is the
 * variant that is trained with it.</p>
 */
public enum CarlaActionSpace {

    /**
     * The action set of the reference implementation: ten actions, with a
     * steering of {@code -1}, {@code 0} and {@code +1}.
     */
    BASIC {
        @Override
        public int actionCount() {
            return CarlaActionConverter.ACTION_COUNT;
        }

        @Override
        public VehicleControl control(int action) {
            return CarlaActionConverter.control(action);
        }
    },

    /**
     * The fine-grained action set: forty-nine actions, with a steering of a
     * third of the full range.
     */
    FINER {
        @Override
        public int actionCount() {
            return CarlaFinerActionConverter.ACTION_COUNT;
        }

        @Override
        public VehicleControl control(int action) {
            return CarlaFinerActionConverter.control(action);
        }
    };

    /**
     * The number of discrete actions of the action set.
     *
     * @return the size of the action space
     */
    public abstract int actionCount();

    /**
     * Translates a discrete action into the vehicle control of CARLA.
     *
     * @param action the index of the action
     * @return the vehicle control to apply
     */
    public abstract VehicleControl control(int action);

    /**
     * The action set of a name, the one of a system property.
     *
     * @param name the name of the action set, {@code basic} or {@code smooth}
     * @return the action set, the basic one when the name is unknown
     */
    public static CarlaActionSpace of(String name) {
        if (null == name || name.isBlank()) {
            return BASIC;
        }

        try {
            return valueOf(name.trim().toUpperCase(Locale.ROOT));
        } catch (IllegalArgumentException ex) {
            return BASIC;
        }
    }
}
